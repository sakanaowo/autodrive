import datetime as dt
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from tagdrive.pipeline import Run
from tagdrive.pipeline.graph import DATA_NODES
from tagdrive.pipeline.report import node_status
from tagdrive.server.app import create_app
from tagdrive.server.jobs import list_jobs


CLIP = "20260303_0900_VF6_01_clip"
RUN_ID = "2026-12-02_smoke"
REPORT_URL = f"/api/runs/{RUN_ID}/report"


def _run(root, clips=(CLIP,)):
    for clip in clips:
        (root / "raw" / clip).mkdir(parents=True, exist_ok=True)
    return Run.open(root, RUN_ID, list(clips))


@pytest.fixture
def run(tmp_path):
    return _run(tmp_path)


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _json(path, data):
    _write(path, json.dumps(data))


def _job(run, second, status, steps, *, pid=None, suffix="abcdef"):
    time = f"2026-12-02T09:00:{second:02}"
    job_id = f"20261202-0900{second:02}-{suffix}"
    path = run.path / ".web" / "jobs" / f"{job_id}.json"
    _json(path, {
        "job_id": job_id, "run_id": run.run_id, "argv": [], "steps": steps, "status": status,
        "returncode": {"running": None, "failed": 1, "done": 0}[status],
        "started": time, "ended": None if status == "running" else time, "pid": pid,
    })
    return path


def test_status_priority(run):
    steps = {"T1": {"how": "run", "date": "2026-12-02"}}
    _job(run, 2, "failed", ["t1"])
    _job(run, 1, "done", ["T1"])
    _job(run, 3, "done", ["t2"])
    assert node_status(run, "T1", list_jobs(run.path), steps) == "failed"

    _job(run, 4, "done", ["t1"])
    assert node_status(run, "T1", list_jobs(run.path), steps) == "run"

    _job(run, 6, "failed", ["t1"])
    _job(run, 5, "running", ["t1"], pid=os.getpid())
    assert node_status(run, "T1", list_jobs(run.path), steps) == "running"


def test_failed_job_keeps_steps_recorded_after_job_started(run):
    _job(run, 5, "failed", ["t1", "t2", "t3", "t3e", "p1.1", "p2.1"])
    record = run.record
    record["steps"].update({
        "T1": {"how": "run", "recorded_at": "2026-12-02T09:00:06"},
        "T2": {"how": "reuse", "recorded_at": "2026-12-02T09:00:05.001"},
        "T3": {"how": "run", "recorded_at": "2026-12-02T09:00:04"},
        "T3e": {"how": "run", "recorded_at": "2026-12-02T09:00:05"},
        "P1.1": {"how": "run", "date": "2026-12-02"},
        "P2.1": {"how": "run", "recorded_at": "bad timestamp"},
    })
    run._save(record)

    response = TestClient(create_app(run.data_root)).get(REPORT_URL)
    assert response.status_code == 200
    nodes = response.json()["nodes"]
    assert {key: nodes[key]["status"] for key in ("T1", "T2", "T3", "T3e", "P1.1", "P2.1")} == {
        "T1": "run", "T2": "reuse", "T3": "failed", "T3e": "failed", "P1.1": "failed", "P2.1": "failed",
    }


def test_smoke_t4_na(run):
    assert node_status(run, "T4", [{"steps": ["t4"], "status": "running"}], {}) == "n_a"


def test_latest_job_breaks_timestamp_ties_by_write_time(run):
    run.record_step("T1", "run")
    first = _job(run, 1, "failed", ["t1"])
    latest = _job(run, 1, "done", ["t1"], suffix="123abc")
    modified = first.stat().st_mtime_ns
    os.utime(latest, ns=(modified, modified + 1_000_000))
    assert node_status(run, "T1", list_jobs(run.path), run.record["steps"]) == "run"


def test_waiting_human_p2_4(run):
    run.record_step("P2.4", "reuse", source="old_run")
    steps = run.record["steps"]
    _write(run.step_dir("P2.2") / CLIP / "cot_1000000.yaml",
           "event_start_timestamp: 1000000\nfinal_content:\n  ego_behavior_schema:\n"
           "    effect_on_ego_behavior: A sentence\n")
    assert node_status(run, "P2.4", [], steps) == "waiting_human"
    assert node_status(run, "P2.4", [{"steps": ["p2.4"], "status": "failed"}], steps) == "failed"

    _write(run.step_dir("P2.4") / "review.yaml",
           f"labels:\n- clip_id: {CLIP}\n  t_s: 1\n  verdict: ok\n")
    assert node_status(run, "P2.4", [], steps) == "reuse"


def test_failed_validation_blocks_new_review_in_report_and_job_api(run, monkeypatch):
    from tagdrive.server import jobs

    record = run.record
    record["steps"]["P2.3"] = {"how": "run", "recorded_at": "2026-12-02T08:00:00"}
    run._save(record)
    _job(run, 3, "failed", ["p2.3"])
    client = TestClient(create_app(run.data_root))
    job_url = f"/api/runs/{RUN_ID}/jobs"
    body = {"steps": ["p2.4"]}
    nodes = client.get(REPORT_URL).json()["nodes"]
    assert nodes["P2.3"]["status"] == "failed"
    assert nodes["P2.4"]["blocked_reason"] == "phase2_validation_required"
    monkeypatch.setattr(jobs, "_start", lambda *args: {"accepted": True})
    blocked = client.post(job_url, json=body)
    assert blocked.status_code == 409
    assert blocked.json()["detail"] == {"code": "phase2_validation_required",
                                        "message": "Chạy Kiểm định nhãn tự động trước khi duyệt."}
    en = client.post(job_url, json=body, headers={"Accept-Language": "en"})
    assert en.json()["detail"]["message"] == "Run Auto-label validation before human review."

    review = run.step_dir("P2.4") / "review.yaml"
    original = "labels: []\n"
    _write(review, original)
    assert "blocked_reason" not in client.get(REPORT_URL).json()["nodes"]["P2.4"]
    assert client.post(job_url, json=body).json() == {"accepted": True}
    assert review.read_text() == original


def test_waiting_human_t3e(run):
    path = run.step_dir("T3e") / "results.json"
    _json(path, {"total": {}, "unlabeled": [CLIP]})
    assert node_status(run, "T3e", [], {}) == "waiting_human"
    _json(path, {"total": {}, "unlabeled": []})
    assert node_status(run, "T3e", [], {}) == "not_run"


def test_report_route(run, monkeypatch):
    _job(run, 1, "failed", ["t1"])
    _job(run, 2, "running", ["t2"], pid=os.getpid())
    run.record_step("T3", "reuse", source="old_run")
    record = run.record
    record["steps"]["T1"] = {"how": "run", "date": "2026-12-02"}
    run._save(record)
    _json(run.step_dir("P1.2") / "sample_summary.json",
          {"total_tokens": 200, "image_tokens": 50, "loss_tokens": 129})
    read_record = Run.record.fget
    record_reads = []

    def counted_record(request_run):
        record_reads.append(request_run.run_id)
        return read_record(request_run)

    monkeypatch.setattr(Run, "record", property(counted_record))
    response = TestClient(create_app(run.data_root)).get(REPORT_URL)
    assert response.status_code == 200
    assert record_reads == [RUN_ID]
    body = response.json()
    assert {key: body[key] for key in ("run_id", "mode", "clips")} == {
        "run_id": RUN_ID, "mode": "smoke", "clips": [CLIP],
    }
    nodes = body["nodes"]
    assert len(nodes) == 14 and set(nodes) == set(DATA_NODES)
    assert {key: nodes[key]["status"] for key in ("raw", "T1", "T2", "T3", "P1.2")} == {
        "raw": "run", "T1": "failed", "T2": "running", "T3": "reuse", "P1.2": "not_run",
    }
    assert nodes["P1.2"]["available"] is True
    assert [(key, row["failed_checks"]) for key, row in nodes.items() if row["failed_checks"]] == [("P1.2", 1)]
    assert nodes["P1.2"]["checks"][0]["passed"] is False


@pytest.mark.parametrize("run_id", ["unrecognizable", "2026-12-02_full"])
def test_report_unknown_run_404(run, run_id):
    response = TestClient(create_app(run.data_root)).get(f"/api/runs/{run_id}/report")
    assert response.status_code == 404
    assert response.json() == {"detail": "run not found"}


@pytest.mark.parametrize(("content", "clips"), [
    pytest.param("steps: [", [], id="invalid-yaml"),
    pytest.param("- T1", [], id="record-is-list"),
    pytest.param("{}", [], id="missing-fields"),
    pytest.param(f"mode: smoke\nclips: [{CLIP}]\nsteps: [T1]", [CLIP], id="steps-is-list"),
])
def test_report_tolerates_invalid_run_record(run, content, clips):
    _write(run.yaml_path, content)
    response = TestClient(create_app(run.data_root)).get(REPORT_URL)
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "smoke"
    assert body["clips"] == clips
    assert len(body["nodes"]) == 14 and set(body["nodes"]) == set(DATA_NODES)
    assert body["nodes"]["T1"]["status"] == "not_run"
    assert "T4" not in body["nodes"]
    assert body["nodes"]["raw"]["status"] == ("run" if clips else "not_run")
    assert body["nodes"]["raw"]["metrics"][0] == {"key": "clips", "unit": "count", "value": len(clips)}


def test_report_ignores_job_without_steps(run):
    path = _job(run, 1, "failed", ["t1"])
    job = json.loads(path.read_text(encoding="utf-8"))
    del job["steps"]
    _json(path, job)
    response = TestClient(create_app(run.data_root)).get(REPORT_URL)
    assert response.status_code == 200
    nodes = response.json()["nodes"]
    assert len(nodes) == 14 and set(nodes) == set(DATA_NODES)
    assert nodes["T1"]["status"] == "not_run"


def test_report_detects_partial_output_after_failed_job(run):
    client = TestClient(create_app(run.data_root))
    _job(run, 1, "failed", ["t1"])
    assert client.get(REPORT_URL).json()["nodes"]["T1"]["has_output"] is False

    _write(run.step_dir("T1", CLIP) / "partial.txt", "partial output")
    node = client.get(REPORT_URL).json()["nodes"]["T1"]
    assert node["status"] == "failed" and node["available"] is False
    assert node["has_output"] is True


def test_report_marks_dead_job_failed(run):
    _job(run, 1, "running", ["t1"])
    response = TestClient(create_app(run.data_root)).get(REPORT_URL)
    assert response.status_code == 200
    assert response.json()["nodes"]["T1"]["status"] == "failed"


def test_report_corrupt_nodes_are_isolated(run):
    _write(run.step_dir("P2.4") / "review.yaml", "{")
    _json(run.step_dir("T3e") / "results.json", {"total": {"precision": float("nan")}})
    _json(run.step_dir("P1.1") / "checks.json", {
        "num_samples": 0, "skipped": [{"reason": "\ud800"}], "future_xy_err_max_m": None,
    })
    response = TestClient(create_app(run.data_root)).get(REPORT_URL)
    assert response.status_code == 200
    nodes = response.json()["nodes"]
    for node_id in ("P2.4", "T3e", "P1.1"):
        node = nodes[node_id]
        assert node["error"]
        assert node == {"status": "not_run", "failed_checks": 0, "available": False,
                        "metrics": [], "checks": [], "error": node["error"],
                        "has_output": node_id != "P2.4"}
    assert nodes["raw"]["status"] == "run"


def test_report_source_and_exports(tmp_path):
    run = _run(tmp_path, clips=())
    client = TestClient(create_app(tmp_path))
    base = tmp_path / "exports" / run.run_id
    e1 = base / "phase1_20261202-090001"
    e1_latest = base / "phase1_20261202-090002"
    e2 = base / "phase2_20261202-090002"
    _json(e1 / "dataset.json", {})
    _write(e1 / "samples.jsonl", '{"id": "sample"}\n')
    _json(e1_latest / "dataset.json", {})  # Last export is damaged after completion.
    e2.mkdir()
    nodes = client.get(REPORT_URL).json()["nodes"]
    assert nodes["raw"]["status"] == "not_run"
    assert nodes["E1"]["status"] == "run"
    assert nodes["E1"]["available"] is False
    assert nodes["E1"]["metrics"][-1] == {"key": "exports", "value": 1, "unit": "count"}
    assert nodes["E2"]["status"] == "not_run"

    _json(e2 / "dataset.json", {})
    _write(e2 / "samples.jsonl", '{"id": "sample"}\n')
    nodes = client.get(REPORT_URL).json()["nodes"]
    assert nodes["E2"]["status"] == "run" and nodes["E2"]["available"] is False


def test_raw_dates_and_vehicles(tmp_path, monkeypatch):
    with_meta = "20260301_1400_VF6_02_copy"
    with_partial_meta = "20260303_1010_VF6_01_copy"
    with_corrupt_meta = "20260228_1251_VF6_01_copy"
    undated = "undated_clip"
    run = _run(tmp_path, clips=(CLIP, with_meta, with_partial_meta, with_corrupt_meta, undated))
    timestamp = dt.datetime(2026, 3, 3, 23, 59, 59, tzinfo=dt.timezone.utc)
    _json(run.step_dir("T1", with_meta) / "meta.json", {
        "vehicle": "VF6_01", "t_origin_epoch_ns": int(timestamp.timestamp()) * 10**9,
    })
    _json(run.step_dir("T1", undated) / "meta.json", {
        "vehicle": "VF6_01", "t_origin_epoch_ns": int(timestamp.replace(day=4).timestamp()) * 10**9,
    })
    _json(run.step_dir("T1", with_partial_meta) / "meta.json", {"vehicle": "VF6_01"})
    _write(run.step_dir("T1", with_corrupt_meta) / "meta.json", "{")
    try:
        with monkeypatch.context() as env:
            env.setenv("TZ", "ICT-7")
            time.tzset()
            response = TestClient(create_app(tmp_path)).get(REPORT_URL)
    finally:
        time.tzset()
    assert response.status_code == 200
    raw = response.json()["nodes"]["raw"]
    assert raw["available"] is True
    assert {m["key"]: (m["value"], m["unit"]) for m in raw["metrics"]} == {
        "clips": (5, "count"), "dates": ("2026-02-28, 2026-03-01, 2026-03-03, 2026-03-05", ""),
        "vehicles": ("VF6_01", ""),
    }
