"""Read the metrics and rule checks for the pipeline canvas from run artifacts."""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import operator
import re
from collections import Counter, defaultdict
from functools import lru_cache, partial
from math import fsum, isfinite
from os.path import dirname
from pathlib import Path
from statistics import fmean
from sys import float_info
from time import monotonic
from typing import Any, Callable, Iterator, Literal, NotRequired, TypedDict

from tagdrive.coc.review import MATCH_US, labels_of, load_review
from tagdrive.data.loaders.image_folder import clip_date, clip_vehicle
from tagdrive.prep.split import SPLITS
from tagdrive.train.constants import PHASE1_LOSS_TOKENS
from tagdrive.train.export import read_samples, resolve

from .exports import SAMPLE_STEPS, completed_packs, export_history, manifest_stamp, path_mtimes, preview_export_pack
from .graph import DATA_NODES, _QUALITY_PARAMS
from .run import Run
from .sample_validation import SAMPLE_ERROR_LIMIT, VALIDATION_FILE, SampleError
from .steps import BY_ID, REUSE, RUN

log = logging.getLogger(__name__)

Unit = Literal["", "s", "m", "usd", "count", "ratio", "mb"]
Op = Literal["==", "<=", ">="]


class Metric(TypedDict):
    key: str
    value: float | int | str
    unit: Unit


class Check(TypedDict):
    key: str
    passed: bool
    value: float | int
    unit: Unit
    op: Op
    threshold: float | int
    params: dict


class StepReport(TypedDict):
    available: bool
    metrics: list[Metric]
    checks: list[Check]
    error: NotRequired[str]
    sample_errors: NotRequired[list[SampleError]]
    usage_incomplete: NotRequired[bool]


_OPERATORS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge}
_LONG = "ego.long."
_LAT = "ego.lat."
_US_PER_S = 1_000_000
_NS_PER_S = 1_000_000_000
_TOKEN_FIELDS = ("total_tokens", "image_tokens", "loss_tokens")
_TOKEN_HEADER = re.compile(r"(\d+) token, (\d+) vị trí tính loss")
_IMAGE_TOKEN_ROW = re.compile(r"^\s*\d+\s*-\s*\d+\s+(\d+)\s+image(?:\s|$)")


def _report(metrics: list[Metric], checks: list[Check] | None = None) -> StepReport:
    return {"available": True, "metrics": metrics, "checks": checks if checks is not None else []}


def _unavailable() -> StepReport:
    return {"available": False, "metrics": [], "checks": []}


def _metric(key: str, value: int | float | str, unit: Unit = "count") -> Metric:
    return {"key": key, "value": value, "unit": unit}


def _check(key: str, value: int | float, unit: Unit, op: Op = "==", threshold: int | float = 0,
           params: dict | None = None) -> Check:
    return {"key": key, "passed": _OPERATORS[op](value, threshold), "value": value, "unit": unit,
            "op": op, "threshold": threshold, "params": params if params is not None else {}}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _raw_clip_details(run: Run, clip: str) -> tuple[dt.date | None, str | None]:
    try:
        day = clip_date(Path(clip))
    except ValueError:
        day = None

    try:
        meta = _read_json(run.step_dir("T1", clip) / "meta.json")
    except (OSError, ValueError, RecursionError):
        meta = None  # A damaged T1 artifact still leaves the raw folder name available.

    vehicle = None
    if isinstance(meta, dict):
        origin = meta.get("t_origin_epoch_ns")
        if day is None and type(origin) is int:
            try:
                day = dt.date.fromtimestamp(origin // _NS_PER_S)
            except (OverflowError, OSError, ValueError):
                pass
        name = meta.get("vehicle")
        if isinstance(name, str) and name.strip():
            vehicle = name.strip()

    return day, vehicle or clip_vehicle(clip)


def _report_raw(run: Run, clips: list[str]) -> StepReport:
    dates, vehicles = set(), set()
    for clip in clips:
        day, vehicle = _raw_clip_details(run, clip)
        if day is not None:
            dates.add(day.isoformat())
        if vehicle is not None:
            vehicles.add(vehicle)
    return _report([_metric("clips", len(clips)), _metric("dates", ", ".join(sorted(dates)), ""),
                    _metric("vehicles", ", ".join(sorted(vehicles)), "")])


def _report_t1(run: Run, clips: list[str]) -> StepReport:
    if not clips:
        return _unavailable()

    duration_us = valid_t0 = 0
    intervals = Counter()
    check_params = None
    for clip in clips:
        out = run.step_dir("T1", clip)
        duration_us += _read_json(out / "meta.json")["duration_us"]
        valid_t0 += _read_json(out / "checks/checks.json")["valid_t0"]["all_cameras"]
        quality = _read_json(out / "quality.json")
        intervals.update(row["kind"] for row in quality["intervals"])
        thresholds = quality["thresholds"]
        params = {kind: {key: thresholds[key] for key in keys} for kind, keys in _QUALITY_PARAMS.items()}
        if check_params is None:
            # T1 uses a single prep configuration for all clips in a run.
            check_params = params

    return _report([
        _metric("clips", len(clips)), _metric("valid_t0", valid_t0),
        _metric("poor_intervals", intervals.total()), _metric("duration_s", duration_us / _US_PER_S, "s"),
    ], [
        _check(kind, intervals[kind], "count", params=params) for kind, params in check_params.items()
    ])


def _covered_us(intervals: list[tuple[int, int]]) -> int:
    """Length of the union of clip-relative intervals clipped to the clip bounds."""
    covered = last_end = 0
    for start, end in sorted(intervals):
        uncovered_start = max(start, last_end)
        if end > uncovered_start:
            covered += end - uncovered_start
            last_end = end
    return covered


def _report_t2(run: Run, clips: list[str]) -> StepReport:
    if not clips:
        return _unavailable()

    counts = Counter()
    tag_time_us = Counter()
    total_us = gap_us = 0
    for clip in clips:
        duration_us = _read_json(run.step_dir("T1", clip) / "meta.json")["duration_us"]
        total_us += duration_us
        by_tag = defaultdict(list)
        by_axis = {_LONG: [], _LAT: []}
        for row in _jsonl_rows(run.step_dir("T2", clip) / "tags.jsonl"):
            tag = row["tag"]
            axis = tag.rpartition(".")[0] + "."
            if axis not in by_axis:
                continue
            interval = (max(0, round(row["start_s"] * _US_PER_S)),
                        min(duration_us, round(row["end_s"] * _US_PER_S)))
            counts[axis] += 1
            by_tag[tag].append(interval)
            by_axis[axis].append(interval)
        for tag, intervals in by_tag.items():
            tag_time_us[tag] += _covered_us(intervals)

        long, lat = by_axis[_LONG], by_axis[_LAT]
        # Inclusion-exclusion gives the duration covered by both axes.
        both_us = _covered_us(long) + _covered_us(lat) - _covered_us(long + lat)
        gap_us += duration_us - both_us

    metrics = [_metric("long_segments", counts[_LONG]), _metric("lat_segments", counts[_LAT])]
    if total_us:
        metrics.extend(_metric(f"share.{tag}", time_us / total_us, "ratio")
                       for tag, time_us in sorted(tag_time_us.items()))
    return _report(metrics, [_check("coverage", gap_us / _US_PER_S, "s")])


def _report_t3(run: Run, clips: list[str]) -> StepReport:
    if not clips:
        return _unavailable()

    tags = tracks = 0
    duration_s = 0.0
    for clip in clips:
        out = run.step_dir("T3", clip)
        for row in _jsonl_rows(out / "tags.jsonl"):
            if row["tag"] == "cut_in":
                tags += 1
                duration_s += row["end_s"] - row["start_s"]
        with (out / "tracks.csv").open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            if "id" not in (rows.fieldnames or []):
                raise ValueError("tracks.csv is missing the 'id' column")
            tracks += len({row["id"] for row in rows if row["id"]})
    return _report([_metric("cut_in_tags", tags), _metric("tracks", tracks),
                    _metric("cut_in_duration_s", duration_s, "s")])


def _report_t3e(run: Run) -> StepReport:
    results = _read_json(run.step_dir("T3e") / "results.json")
    total = results["total"]
    fields: tuple[tuple[str, Unit], ...] = (
        ("tp", "count"), ("fp", "count"), ("fn", "count"), ("precision", "ratio"), ("recall", "ratio"),
    )
    metrics = [_metric(key, value, unit) for key, unit in fields
               if type(value := total.get(key)) in (int, float)]
    match_fields: tuple[tuple[str, str, Unit], ...] = (
        ("tiou", "tiou_mean", "ratio"), ("d_start", "d_start_s", "s"), ("d_end", "d_end_s", "s"),
    )
    for field, key, unit in match_fields:
        values = [value for match in total.get("matches", []) if type(value := match.get(field)) in (int, float)]
        if values:
            metrics.append(_metric(key, fmean(values), unit))
    if isinstance(unlabeled := results.get("unlabeled"), list):
        metrics.append(_metric("unlabeled_clips", len(unlabeled)))
    return _report(metrics)


def _report_t4(run: Run) -> StepReport:
    if not run.in_mode("T4"):
        return _unavailable()

    assignments = _read_json(run.step_dir("T4") / "split.json")["clips"]
    # Report zero samples until P1.1 writes its actual per-clip counts after filtering.
    try:
        sampled_clips = _read_json(run.step_dir("P1.1") / "dataset.json")["clips"]
    except FileNotFoundError:
        sampled_clips = {}

    clips = Counter()
    samples = Counter()
    for clip, assignment in assignments.items():
        split = assignment["split"]
        clips[split] += 1
        samples[split] += sampled_clips.get(clip, {}).get("num_samples", 0)

    metrics = []
    for split in SPLITS:
        metrics.extend([_metric(f"{split}.clips", clips[split]), _metric(f"{split}.samples", samples[split])])
    return _report(metrics, [_check("no_empty_split", min(clips[s] for s in SPLITS), "count", ">=", 1)])


def _sample_metrics(out: Path) -> list[Metric]:
    checks = _read_json(out / "checks.json")
    skipped = Counter(row["reason"] for row in checks.get("skipped", []))
    metrics = [_metric("samples", checks["num_samples"])]
    metrics.extend(_metric(f"skipped.{reason}", count) for reason, count in sorted(skipped.items()))
    error = checks["future_xy_err_max_m"]
    if error is not None:
        metrics.extend([_metric("decode_err_median_m", error["median"], "m"),
                        _metric("decode_err_max_m", error["max"], "m")])
    return metrics


def _report_p1_1(run: Run) -> StepReport:
    return _report(_sample_metrics(run.step_dir("P1.1")))


def _legacy_token_summary(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as stream:
        header = _TOKEN_HEADER.search(stream.readline())
        if header is None:
            raise ValueError(f"{path.name} is missing the token counts in its header")
        total, loss = map(int, header.groups())
        image = sum(int(match[1]) for line in stream if (match := _IMAGE_TOKEN_ROW.match(line)))
    return {"total_tokens": total, "image_tokens": image, "loss_tokens": loss}


def _report_p1_2(run: Run) -> StepReport:
    out = run.step_dir("P1.2")
    metrics, checks = [], []
    validation_path = out / VALIDATION_FILE
    validation = _read_json(validation_path) if validation_path.is_file() else None
    sample_errors = []
    if validation is not None:
        checked, invalid = validation["samples_checked"], validation["samples_invalid"]
        if type(checked) is not int or type(invalid) is not int or not 0 <= invalid <= checked:
            raise ValueError("Invalid sample validation counts")
        metrics.append(_metric("samples_checked", checked))
        checks.append(_check("all_samples_valid", invalid, "count"))
        sample_errors = validation.get("sample_errors", [])[:min(invalid, SAMPLE_ERROR_LIMIT)]
    # Overwrite can leave outputs for earlier sample names in the step directory.
    paths = list(out.glob("*_summary.json")) or list(out.glob("*_tokens.txt"))
    if validation is not None and "example_summary" in validation:
        paths = [path for path in paths if path.name == validation["example_summary"]]
    elif validation is not None and invalid == checked:
        validation_time = validation_path.stat().st_mtime_ns
        paths = [path for path in paths if path.stat().st_mtime_ns >= validation_time]
    if paths:
        path = max(paths, key=lambda path: (path.stat().st_mtime_ns, path.name))
        summary = _read_json(path) if path.suffix == ".json" else _legacy_token_summary(path)
        counts = [summary[key] for key in _TOKEN_FIELDS]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Token counts must be non-negative integers")
        metrics.extend(_metric(key, count) for key, count in zip(_TOKEN_FIELDS, counts))
        checks.insert(0, _check("loss_tokens", summary["loss_tokens"], "count", threshold=PHASE1_LOSS_TOKENS))
    result = _report(metrics, checks) if metrics else _unavailable()
    if sample_errors:
        result["sample_errors"] = sample_errors
    return result


_EXPORT_CACHE_BUCKET_S = 30


@lru_cache(maxsize=128)
def _export_inputs(out: Path, manifest: tuple[int | None, ...]) -> tuple[dict, list[dict], tuple[Path, ...]]:
    try:
        meta, records = read_samples(out)
    except FileNotFoundError:
        return {}, [], ()

    # Derive the actual parent directories once per manifest, including legacy image layouts.
    folders = defaultdict(set)
    for record in records:
        folders[record["clip_id"]].update(dirname(image) for images in record["images"].values() for image in images)

    paths = set()
    for clip_id, directories in folders.items():
        clip = meta["clips"][clip_id]
        source = resolve(out, clip["source_dir"])
        paths.update(source / directory for directory in directories)
        paths.add(resolve(out, clip["prepared_dir"]) / "calibration.json")
    return meta, records, tuple(sorted(paths))


@lru_cache(maxsize=128)
def _export_readiness(out: Path, base: Path, phase: int, manifest: tuple[int | None, ...],
                      input_mtimes: tuple[int | None, ...], bucket: int) -> tuple[int, int, float | str]:
    meta, records, _ = _export_inputs(out, manifest)
    if not records:
        return 0, 0, 0
    try:
        size = preview_export_pack(out, base, phase, meta, records)["est_size_mb"]
    except FileNotFoundError:
        # Keep the export action available so the dialog can diagnose the missing source files.
        size = ""
    return len(records), len({record["clip_id"] for record in records}), size


def _report_exports(run: Run, phase: int) -> StepReport:
    out = run.step_dir(SAMPLE_STEPS[phase])
    base = run.data_root / "exports" / run.run_id
    exports = len(export_history(run, phase))
    manifest = manifest_stamp(out, "dataset.json", "samples.jsonl")
    _, _, paths = _export_inputs(out, manifest)
    bucket = int(monotonic() // _EXPORT_CACHE_BUCKET_S)
    samples, clips, size = _export_readiness(out, base, phase, manifest, path_mtimes(paths), bucket)
    try:
        skipped = len(_read_json(out / "checks.json").get("skipped", []))
    except FileNotFoundError:
        skipped = 0

    return {
        "available": bool(samples),
        "metrics": [
            _metric("samples_ready", samples),
            _metric("clips", clips),
            _metric("skipped", skipped),
            _metric("est_size_mb", size, "mb"),
            _metric("exports", exports),
        ],
        "checks": [],
    }


def _report_p2_1(run: Run, clips: list[str]) -> StepReport:
    if not clips:
        return _unavailable()

    statuses = Counter()
    for clip in clips:
        rows = _read_json(run.step_dir("P2.1", clip) / "keyframes.json")
        if not isinstance(rows, list):
            raise ValueError("keyframes.json must contain a list")
        statuses.update(row["status"].split(":", 1)[0] for row in rows)
    metrics = [_metric("keyframes", statuses.pop("ok", 0))]
    metrics.extend(_metric(f"dropped.{status}", count) for status, count in sorted(statuses.items()))
    return _report(metrics)


def _report_p2_2(run: Run) -> StepReport:
    out = run.step_dir("P2.2")
    traces = sum(path.is_file() for path in out.glob("*/cot_*.yaml"))
    input_tokens = output_tokens = 0
    costs = []
    try:
        for row in _jsonl_rows(out / "usage.jsonl"):
            if row["step"] != "coc" or (usage := row.get("usage")) is None:
                continue
            input_tokens += usage["prompt_tokens"]
            output_tokens += usage["response_tokens"]
            if (cost := usage.get("cost_usd")) is not None:
                costs.append(cost)
    except FileNotFoundError:
        if not traces:
            return _unavailable()
    metrics = [_metric("traces", traces), _metric("input_tokens", input_tokens),
               _metric("output_tokens", output_tokens), _metric("cost_usd", fsum(costs), "usd")]
    if costs:
        validation = step_report(run, "P2.3")
        validation_cost = next((metric["value"] for metric in validation["metrics"]
                                if metric["key"] == "cost_usd"), None)
        if validation_cost is not None and not validation.get("usage_incomplete"):
            metrics.append(_metric("phase2_cost_usd", fsum([*costs, validation_cost]), "usd"))
    return _report(metrics)


def _validation_usage(usage: object) -> tuple[int, int, float | None] | None:
    if not isinstance(usage, dict):
        return None
    prompt, response, cost = (usage.get(key) for key in ("prompt_tokens", "response_tokens", "cost_usd"))
    if type(prompt) is not int or prompt < 0 or type(response) is not int or response < 0:
        return None
    if cost is not None and (type(cost) not in (int, float) or not 0 <= cost <= float_info.max):
        return None
    return prompt, response, cost


def _report_p2_3(run: Run) -> StepReport:
    out = run.step_dir("P2.3")
    found = False
    metrics = []
    usage = []
    usage_incomplete = False
    for stage in range(1, 4):
        scores = defaultdict(list)
        for path in sorted(out.glob(f"coc_eval_stage{stage}_*.json")):
            found = True
            rows = _read_json(path)
            if not isinstance(rows, list):
                raise ValueError(f"{path.name} must contain a list")
            for row in rows:
                if not isinstance(row, dict):
                    usage_incomplete = True
                    continue
                if (raw_usage := row.get("usage")) is not None:
                    if (entry := _validation_usage(raw_usage)) is not None:
                        usage.append(entry)
                        usage_incomplete |= entry[2] is None
                    else:
                        usage_incomplete = True
                # Current outputs nest scores under evaluation. Failed evaluations have no scores.
                evaluation = row.get("evaluation", row)
                if evaluation is None:
                    continue
                for field, value in evaluation.items():
                    if field.endswith("_score") and type(value) in (int, float) and isfinite(value):
                        scores[field].append(value)
        metrics.extend(_metric(f"stage{stage}.{field}", fmean(values), "ratio")
                       for field, values in sorted(scores.items()))
    if usage:
        metrics.extend([
            _metric("input_tokens", sum(prompt for prompt, _, _ in usage)),
            _metric("output_tokens", sum(response for _, response, _ in usage)),
        ])
        costs = [cost for _, _, cost in usage if cost is not None]
        if costs:
            metrics.append(_metric("cost_usd", fsum(costs), "usd"))
    result = _report(metrics) if found else _unavailable()
    if usage_incomplete:
        result["usage_incomplete"] = True
    return result


def _report_p2_4(run: Run) -> StepReport:
    path = run.step_dir("P2.4") / "review.yaml"
    labels = labels_of(run.step_dir("P2.2"))
    if not labels and not path.is_file():
        return _unavailable()

    times_by_clip = defaultdict(list)
    for clip_id, t_us, *_ in labels:
        times_by_clip[clip_id].append(t_us)

    verdicts = Counter()
    corrected = 0
    for entry in load_review(path)["labels"]:
        times = times_by_clip.get(entry.get("clip_id"))
        if not times:
            continue
        t_us = round(float(entry["t_s"]) * _US_PER_S)
        if any(abs(t_us - label_time) < MATCH_US for label_time in times):
            verdicts[entry.get("verdict")] += 1
            corrected += bool(entry.get("corrected_coc"))
    return _report([
        _metric("reviewed", verdicts.total() - verdicts[None]), _metric("total", len(labels)),
        _metric("ok", verdicts["ok"]), _metric("wrong", verdicts["wrong"]), _metric("unsure", verdicts["unsure"]),
        _metric("corrected", corrected),
    ])


def _report_p2_5(run: Run) -> StepReport:
    out = run.step_dir("P2.5")
    metrics = _sample_metrics(out)
    used = _read_json(out / "dataset.json")["used"]
    sources = Counter(row["cot_source"] for row in used)
    metrics.extend(_metric(f"source.{source}", count) for source, count in sorted(sources.items()))
    return _report(metrics)


_CLIP_REPORTERS: dict[str, Callable[[Run, list[str]], StepReport]] = {
    "raw": _report_raw, "T1": _report_t1, "T2": _report_t2, "T3": _report_t3, "P2.1": _report_p2_1,
}
_REPORTERS: dict[str, Callable[[Run], StepReport]] = {
    "T3e": _report_t3e, "T4": _report_t4,
    "P1.1": _report_p1_1, "P1.2": _report_p1_2, "E1": partial(_report_exports, phase=1),
    "P2.2": _report_p2_2, "P2.3": _report_p2_3, "P2.4": _report_p2_4, "P2.5": _report_p2_5,
    "E2": partial(_report_exports, phase=2),
}


def step_report(run: Run, node_id: str, *, clips: list[str] | None = None) -> StepReport:
    """Report metrics and checks, or return an error summary for unreadable artifacts."""
    try:
        if clip_report := _CLIP_REPORTERS.get(node_id):
            result = clip_report(run, run.clips if clips is None else clips)
        elif report := _REPORTERS.get(node_id):
            result = report(run)
        else:
            return _unavailable()
        # Validate finite numbers and UTF-8 before combining reports in the HTTP response.
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return result
    except FileNotFoundError:
        return _unavailable()
    except Exception as exc:  # One unreadable artifact must not prevent reports for other nodes.
        lines = str(exc).splitlines()
        detail = lines[0][:200] if lines else "Invalid artifact"
        error = f"{type(exc).__name__}: {detail}".encode("utf-8", errors="backslashreplace").decode("utf-8")
        log.warning("Cannot report %s: %s", node_id, error)
        return {**_unavailable(), "error": error}


def _recorded_after_job(entry: object, job: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    recorded_at = str(entry.get("recorded_at") or "")
    started = str(job.get("started") or "")
    if min(len(recorded_at), len(started)) <= 10:  # A date alone cannot order two events on the same day.
        return False
    try:
        return dt.datetime.fromisoformat(recorded_at) > dt.datetime.fromisoformat(started)
    except (TypeError, ValueError):
        return False


def node_status(run: Run, node_id: str, jobs: list[dict], steps: object, *,
                clips: list[str] | None = None, report: StepReport | None = None) -> str:
    """Resolve a data node's status from parsed steps, clips and job states."""
    if node_id not in DATA_NODES or (node_id in BY_ID and not run.in_mode(node_id)):
        return "n_a"

    node_key = node_id.lower()
    matching_jobs = [job for job in jobs if isinstance(job.get("steps"), list) and any(
        isinstance(step_id, str) and step_id.lower() == node_key for step_id in job["steps"]
    )]
    if any(job.get("status") == "running" for job in matching_jobs):
        return "running"
    # list_jobs puts the latest state write first when timestamps tie.
    latest = max(matching_jobs, key=lambda job: (str(job.get("started") or ""), str(job.get("ended") or "")),
                 default={})
    entry = steps.get(node_id) if isinstance(steps, dict) else None
    if latest.get("status") == "failed" and not _recorded_after_job(entry, latest):
        return "failed"

    if node_id == "raw":
        return RUN if clips else "not_run"
    if node_id in ("E1", "E2"):
        report = step_report(run, node_id) if report is None else report
        if any(metric["key"] == "exports" and metric["value"] for metric in report["metrics"]):
            return RUN
        # Keep the completion marker authoritative for older packs whose contents were later damaged.
        try:
            if next(completed_packs(run, int(node_id[1])), None) is not None:
                return RUN
        except OSError:
            pass
        return "not_run"

    if node_id in ("P2.4", "T3e"):
        report = step_report(run, node_id) if report is None else report
        metrics = {metric["key"]: metric["value"] for metric in report["metrics"]}
        if node_id == "P2.4" and metrics.get("reviewed", 0) < metrics.get("total", 0):
            return "waiting_human"
        if node_id == "T3e" and metrics.get("unlabeled_clips", 0) > 0:
            return "waiting_human"

    how = entry.get("how") if isinstance(entry, dict) else None
    return how if how in (RUN, REUSE) else "not_run"
