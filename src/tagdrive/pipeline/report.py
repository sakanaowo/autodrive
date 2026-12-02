"""Read the metrics and rule checks for the pipeline canvas from run artifacts."""

from __future__ import annotations

import csv
import json
import logging
import operator
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Callable, Iterator, Literal, NotRequired, TypedDict

import yaml

from tagdrive.prep.split import SPLITS

from .run import Run

log = logging.getLogger(__name__)

Unit = Literal["", "s", "m", "usd", "count", "ratio"]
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


_OPERATORS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge}
_QUALITY_PARAMS = {
    "nav_poor": ("pos_std_max_m", "heading_std_max_deg"),
    "speed_mismatch": ("speed_diff_max_mps", "speed_mismatch_min_s"),
    "camera_gap": ("camera_gap_factor",),
}
_LONG = "ego.long."
_LAT = "ego.lat."
_US_PER_S = 1_000_000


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


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tag_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _report_raw(run: Run) -> StepReport:
    return _report([_metric("clips", len(run.clips))])


def _report_t1(run: Run) -> StepReport:
    clips = run.clips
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


def _report_t2(run: Run) -> StepReport:
    clips = run.clips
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
        for row in _tag_rows(run.step_dir("T2", clip) / "tags.jsonl"):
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


def _report_t3(run: Run) -> StepReport:
    clips = run.clips
    if not clips:
        return _unavailable()

    tags = tracks = 0
    duration_s = 0.0
    for clip in clips:
        out = run.step_dir("T3", clip)
        for row in _tag_rows(out / "tags.jsonl"):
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


_REPORTERS: dict[str, Callable[[Run], StepReport]] = {
    "raw": _report_raw, "T1": _report_t1, "T2": _report_t2, "T3": _report_t3, "T3e": _report_t3e, "T4": _report_t4,
}


def step_report(run: Run, node_id: str) -> StepReport:
    """Report metrics and checks, or return an error summary for unreadable artifacts."""
    report = _REPORTERS.get(node_id)
    if report is None:
        return _unavailable()
    try:
        return report(run)
    except FileNotFoundError:
        return _unavailable()
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError, csv.Error, yaml.YAMLError) as exc:
        lines = str(exc).splitlines()
        detail = lines[0][:200] if lines else "Invalid artifact"
        error = f"{type(exc).__name__}: {detail}"
        log.warning("Cannot report %s: %s", node_id, error)
        return {**_unavailable(), "error": error}
