import json
import logging

import pytest

from tagdrive.pipeline import Run
from tagdrive.pipeline.graph import PREP_CONFIG, pipeline_graph
from tagdrive.pipeline.report import step_report
from tagdrive.prep.config import PrepConfig


CLIPS = ("clip_a", "clip_b", "clip_c")
THRESHOLDS = {
    "pos_std_max_m": 0.12,
    "heading_std_max_deg": 0.6,
    "speed_diff_max_mps": 0.7,
    "speed_mismatch_min_s": 1.2,
    "camera_gap_factor": 1.6,
}
UNAVAILABLE = {"available": False, "metrics": [], "checks": []}


@pytest.fixture
def run(tmp_path):
    # Reports read artifacts only. Raw directories are enough to open a synthetic run.
    for clip in CLIPS:
        (tmp_path / "raw" / clip).mkdir(parents=True)
    return Run.open(tmp_path, "2026-12-02_full", list(CLIPS))


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _tags(out, *tags):
    out.mkdir(parents=True, exist_ok=True)
    (out / "tags.jsonl").write_text("".join(json.dumps(tag) + "\n" for tag in tags), encoding="utf-8")


def _metrics(report):
    assert report["available"] is True
    return {m["key"]: (m["value"], m["unit"]) for m in report["metrics"]}


def _check(key, passed, value, unit, op="==", threshold=0, params=None):
    return dict(key=key, passed=passed, value=value, unit=unit, op=op, threshold=threshold, params=params or {})


def test_raw_metrics(run):
    report = step_report(run, "raw")
    assert _metrics(report) == {"clips": (3, "count"), "dates": ("", ""), "vehicles": ("", "")}
    assert report["checks"] == []


def test_t1_checks_pass_and_fail(run):
    for i, clip in enumerate(CLIPS, 1):
        out = run.step_dir("T1", clip)
        _write(out / "meta.json", {"duration_us": i * 1_250_000})
        _write(out / "checks/checks.json", {"valid_t0": {"all_cameras": i * 2, "CAM_P_F": i * 4}})
        _write(out / "quality.json", {"thresholds": THRESHOLDS, "intervals": []})

    report = step_report(run, "T1")
    assert _metrics(report) == {
        "clips": (3, "count"), "valid_t0": (12, "count"), "poor_intervals": (0, "count"), "duration_s": (7.5, "s"),
    }
    nav = _check("nav_poor", True, 0, "count", params={"pos_std_max_m": 0.12, "heading_std_max_deg": 0.6})
    speed = _check("speed_mismatch", True, 0, "count", params={"speed_diff_max_mps": 0.7, "speed_mismatch_min_s": 1.2})
    camera = _check("camera_gap", True, 0, "count", params={"camera_gap_factor": 1.6})
    assert report["checks"] == [nav, speed, camera]

    interval = {"kind": "speed_mismatch", "start_us": 100_000, "end_us": 1_300_000}
    _write(run.step_dir("T1", CLIPS[1]) / "quality.json", {"thresholds": THRESHOLDS, "intervals": [interval]})
    report = step_report(run, "T1")
    assert report["checks"] == [nav, {**speed, "passed": False, "value": 1}, camera]
    assert _metrics(report)["poor_intervals"] == (1, "count")

    intervals = [
        interval, {"kind": "nav_poor", "start_us": 200_000, "end_us": 700_000},
        {"kind": "camera_gap", "start_us": 300_000, "end_us": 600_000, "camera": "CAM_P_F"},
    ]
    _write(run.step_dir("T1", CLIPS[2]) / "quality.json", {"thresholds": THRESHOLDS, "intervals": intervals})
    report = step_report(run, "T1")
    assert report["checks"] == [{**c, "passed": False, "value": n} for c, n in ((nav, 1), (speed, 2), (camera, 1))]
    assert _metrics(report)["poor_intervals"] == (4, "count")


def _t2_tags(run, clip, long, lat, *, duration=2):
    _write(run.step_dir("T1", clip) / "meta.json", {"duration_us": duration * 1_000_000})
    _tags(run.step_dir("T2", clip), *(
        {"clip_id": clip, "tag": f"ego.{axis}.{name}", "start_s": start, "end_s": end}
        for axis, segments in (("long", long), ("lat", lat))
        for name, start, end in segments
    ))


def test_t2_coverage(run):
    for clip in CLIPS:
        _t2_tags(run, clip, [("accelerate", 1, 2), ("steady", 0, 1)], [("straight", 0, 2)])
    report = step_report(run, "T2")
    assert _metrics(report) == {
        "long_segments": (6, "count"), "lat_segments": (3, "count"),
        "share.ego.long.accelerate": (0.5, "ratio"), "share.ego.long.steady": (0.5, "ratio"),
        "share.ego.lat.straight": (1.0, "ratio"),
    }
    assert report["checks"] == [_check("coverage", True, 0, "s")]

    # The concurrent gaps in both axes count once. A tag past the clip end is clipped.
    _t2_tags(run, CLIPS[0], [("steady", 0, 1.5)], [("straight", 0, 1.5), ("straight", 2, 2.1)])
    report = step_report(run, "T2")
    assert report["checks"] == [_check("coverage", False, 0.5, "s")]
    assert _metrics(report)["share.ego.lat.straight"] == (pytest.approx(5.5 / 6), "ratio")

    # Gaps on different axes and clips add up, even with overlapping tags elsewhere.
    _t2_tags(run, CLIPS[1], [("steady", 0, 1.75), ("accelerate", 0.5, 1.5)], [("straight", 0.25, 2)])
    _t2_tags(run, CLIPS[2], [], [])
    assert step_report(run, "T2")["checks"] == [_check("coverage", False, 3, "s")]


def test_graph_checks_match_step_reports(run):
    thresholds = PrepConfig.from_yaml(PREP_CONFIG).thresholds()
    for clip in CLIPS:
        _t2_tags(run, clip, [("maintain_speed", 0, 2)], [("go_straight", 0, 2)])
        out = run.step_dir("T1", clip)
        _write(out / "checks/checks.json", {"valid_t0": {"all_cameras": 10}})
        _write(out / "quality.json", {"thresholds": thresholds, "intervals": []})
    _write(run.step_dir("T4") / "split.json", {
        "clips": {clip: {"split": split} for clip, split in zip(CLIPS, ("train", "val", "test"))},
    })
    _write(run.step_dir("P1.2") / "sample_summary.json",
           {"total_tokens": 200, "image_tokens": 50, "loss_tokens": 130})

    nodes = {node["id"]: node for node in pipeline_graph()["nodes"]}
    for node_id in ("raw", "T1", "T2", "T4", "P1.2"):
        result = step_report(run, node_id)
        assert result["available"], node_id
        assert nodes[node_id]["checks"] == [
            {field: value for field, value in check.items() if field not in ("value", "passed")}
            for check in result["checks"]
        ], node_id
        assert {metric["key"] for metric in result["metrics"]} <= set(nodes[node_id]["metrics"])


def test_t3_metrics(run):
    for i, clip in enumerate(CLIPS):
        out = run.step_dir("T3", clip)
        _tags(out, {"tag": "cut_in", "start_s": 0.5, "end_s": 1 + i, "attributes": {"track_id": 3}},
              {"tag": "different_scenario", "start_s": 0, "end_s": 1})
        (out / "tracks.csv").write_text("id,t\n3,0\n3,1\n7,1\n", encoding="utf-8")
    report = step_report(run, "T3")
    assert _metrics(report) == {"cut_in_tags": (3, "count"), "tracks": (6, "count"), "cut_in_duration_s": (4.5, "s")}
    assert report["checks"] == []


@pytest.mark.parametrize("unlabeled", [[], ["clip_c"], None])
def test_t3e_metrics(run, unlabeled):
    total = {"tp": 2, "fp": 0, "fn": 1, "precision": 1, "recall": 0.667, "matches": [
        {"tiou": 0.5, "d_start": 0.5, "d_end": -0.5}, {"tiou": 0.75, "d_start": -1, "d_end": 0},
    ]}
    results = {"total": total, "clips": {}}
    if unlabeled is not None:
        results["unlabeled"] = unlabeled
    _write(run.step_dir("T3e") / "results.json", results)
    report = step_report(run, "T3e")
    expected = {"tp": (2, "count"), "fp": (0, "count"), "fn": (1, "count"), "precision": (1, "ratio"),
                "recall": (0.667, "ratio"), "tiou_mean": (0.625, "ratio"), "d_start_s": (-0.25, "s"),
                "d_end_s": (-0.25, "s")}
    if unlabeled is not None:
        expected["unlabeled_clips"] = (len(unlabeled), "count")
    assert _metrics(report) == expected
    assert report["checks"] == []


def test_t3e_omits_undefined_numbers(run):
    _write(run.step_dir("T3e") / "results.json", {
        "total": {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "matches": []},
        "unlabeled": list(CLIPS), "clips": {},
    })
    assert _metrics(step_report(run, "T3e")) == {
        "tp": (0, "count"), "fp": (0, "count"), "fn": (0, "count"), "unlabeled_clips": (3, "count"),
    }


def test_t4_no_empty_split(run):
    path = run.step_dir("T4") / "split.json"
    cells = {"0_0": "train", "0_1": "train", "1_0": "test"}
    clips = {clip: {"split": split, "cell": cell} for clip, (cell, split) in zip(CLIPS, cells.items())}
    split = {"config": {}, "cells": cells, "clips": clips}
    _write(path, split)
    report = step_report(run, "T4")
    assert _metrics(report) == {
        "train.clips": (2, "count"), "train.samples": (0, "count"), "val.clips": (0, "count"),
        "val.samples": (0, "count"), "test.clips": (1, "count"), "test.samples": (0, "count"),
    }
    assert report["checks"] == [_check("no_empty_split", False, 0, "count", ">=", 1)]

    cells["0_1"] = clips[CLIPS[1]]["split"] = "val"
    _write(path, split)
    _write(run.step_dir("P1.1") / "dataset.json", {"clips": {
        clip: {"split": clips[clip]["split"], "num_samples": n} for clip, n in zip(CLIPS, (4, 0, 7))
    }})
    report = step_report(run, "T4")
    assert _metrics(report) == {
        "train.clips": (1, "count"), "train.samples": (4, "count"), "val.clips": (1, "count"),
        "val.samples": (0, "count"), "test.clips": (1, "count"), "test.samples": (7, "count"),
    }
    assert report["checks"] == [_check("no_empty_split", True, 1, "count", ">=", 1)]


@pytest.mark.parametrize("node", ["T1", "T2", "T3", "T3e", "T4"])
def test_missing_output_is_unavailable(run, node, caplog):
    assert step_report(run, node) == UNAVAILABLE
    if node in ("T1", "T2", "T3"):
        run.step_dir(node, CLIPS[0]).mkdir(parents=True)
    else:
        run.step_dir(node).mkdir(parents=True, exist_ok=True)
    assert step_report(run, node) == UNAVAILABLE
    assert not [record for record in caplog.records if record.name == "tagdrive.pipeline.report"]


@pytest.mark.parametrize(("node", "filename", "content", "error_type", "message"), [
    pytest.param("T1", "meta.json", "{", "JSONDecodeError", "Expecting", id="meta-invalid-json"),
    pytest.param("T1", "meta.json", '{"duration_us": null}', "TypeError", "NoneType", id="meta-invalid-duration"),
    pytest.param("T1", "checks/checks.json", "{}", "KeyError", "valid_t0", id="checks-missing-valid-t0"),
    pytest.param("T1", "quality.json", '{"intervals": []}', "KeyError", "thresholds", id="quality-missing-thresholds"),
    pytest.param("T1", "quality.json", json.dumps({"thresholds": THRESHOLDS}), "KeyError", "intervals",
                 id="quality-missing-intervals"),
    pytest.param("T2", "tags.jsonl", '{"tag": "ego.long.steady", "end_s": 2}\n', "KeyError", "start_s",
                 id="meta-action-missing-start"),
    pytest.param("T3", "tags.jsonl", '{"tag": "cut_in", "end_s": 2}\n', "KeyError", "start_s",
                 id="cut-in-missing-start"),
    pytest.param("T3", "tracks.csv", "t\n", "ValueError", "id", id="tracks-missing-id-column"),
    pytest.param("T3", "tracks.csv", 'id,t\n"3,1\n', "Error", "unexpected end of data", id="tracks-invalid-csv"),
    pytest.param("T3e", "results.json", "{}", "KeyError", "total", id="results-missing-total"),
    pytest.param("T3e", "results.json", '{"total": null}', "AttributeError", "NoneType", id="results-invalid-total"),
    pytest.param("T3e", "results.json", None, "IsADirectoryError", "results.json", id="results-directory"),
])
def test_corrupt_output_is_unavailable_with_error(run, caplog, node, filename, content, error_type, message):
    for clip in CLIPS:
        _t2_tags(run, clip, [("steady", 0, 2)], [("straight", 0, 2)])
        t1 = run.step_dir("T1", clip)
        _write(t1 / "checks/checks.json", {"valid_t0": {"all_cameras": 3}})
        _write(t1 / "quality.json", {"thresholds": THRESHOLDS, "intervals": []})
        t3 = run.step_dir("T3", clip)
        _tags(t3)
        (t3 / "tracks.csv").write_text("id,t\n3,0\n", encoding="utf-8")

    output = run.step_dir(node) if node == "T3e" else run.step_dir(node, CLIPS[1])
    path = output / filename
    if content is None:
        path.mkdir()
    else:
        path.write_text(content, encoding="utf-8")

    report = step_report(run, node)
    error = report.pop("error")
    assert report == UNAVAILABLE
    assert error.startswith(f"{error_type}: ") and message in error
    assert "\n" not in error
    assert any(record.levelno == logging.WARNING and node in record.getMessage() and error in record.getMessage()
               for record in caplog.records if record.name == "tagdrive.pipeline.report")


def test_t4_is_unavailable_in_smoke(run):
    smoke = Run.open(run.data_root, "2026-12-02_smoke", list(CLIPS))
    _write(smoke.step_dir("T4") / "split.json", {"clips": {}})
    assert step_report(smoke, "T4") == UNAVAILABLE
