"""Fixes of the final review: review save is serialized and backed up, Host check, broken files do not 500."""

import threading

import pytest
import yaml
from fastapi.testclient import TestClient

from helpers import CLIP_ID, make_raw_clip
from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.pipeline.phase2 import p2_5_samples
from tagdrive.server.app import create_app

BASE = f"/api/runs/{RUN_ID}"


@pytest.fixture
def env(server_run):
    data_root, run = server_run
    app = create_app(data_root)
    return TestClient(app), app, run, data_root


def _put(c, t_us, **kw):
    body = {"clip_id": CLIP_ID, "t_us": t_us, "verdict": "wrong", "note": "", "corrected_coc": "Fixed.", **kw}
    return c.put(f"{BASE}/review", json=body)


def test_review_save_during_job_is_409(env):
    c, app, run, _ = env
    t_us = c.get(f"{BASE}/coc").json()[0]["t_us"]
    path = run.step_dir("P2.4") / "review.yaml"
    before = path.read_bytes()
    token = app.state.jobs.claim(RUN_ID, "other")
    assert _put(c, t_us).status_code == 409
    assert path.read_bytes() == before
    app.state.jobs.release(token)
    assert _put(c, t_us).status_code == 200


def test_two_concurrent_review_saves_both_survive(env):
    c, app, run, _ = env
    labels = run.step_dir("P2.2") / CLIP_ID  # a second keyframe: copy the first label under another time
    first = next(labels.glob("cot_*.yaml"))
    t2 = int(first.stem.split("_")[1]) + 2_000_000
    doc = yaml.safe_load(first.read_text())
    doc["event_start_timestamp"] = t2
    (labels / f"cot_{t2}.yaml").write_text(yaml.safe_dump(doc))
    ts = sorted(it["t_us"] for it in c.get(f"{BASE}/coc").json())
    assert len(ts) == 2
    codes = []

    def go(t, text):
        for _ in range(50):  # a save that meets the other one's slot gets 409 and is retried, as the page would
            r = _put(TestClient(app), t, corrected_coc=text)
            if r.status_code != 409:
                codes.append(r.status_code)
                return

    threads = [threading.Thread(target=go, args=(t, f"text {i}")) for i, t in enumerate(ts[:2])]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert codes == [200, 200]
    saved = {round(e["t_s"] * 1e6): e["corrected_coc"]
             for e in yaml.safe_load((run.step_dir("P2.4") / "review.yaml").read_text())["labels"]}
    assert len(saved) == 2 and set(saved.values()) == {"text 0", "text 1"}


def test_review_save_backs_up_previous_file(env):
    c, _, run, _ = env
    path = run.step_dir("P2.4") / "review.yaml"
    t_us = c.get(f"{BASE}/coc").json()[0]["t_us"]
    old = path.read_text()
    assert _put(c, t_us).status_code == 200
    assert _put(c, t_us, corrected_coc="Again.").status_code == 200
    files = sorted((path.parent / ".history").iterdir())
    assert len(files) == 2 and all(f.name.startswith("review_") and f.suffix == ".yaml" for f in files)
    assert sum(f.read_text() == old for f in files) == 1
    # a refused save leaves neither a change nor a new copy
    assert _put(c, t_us, verdict="bad").status_code == 422
    assert len(list((path.parent / ".history").iterdir())) == 2


def test_other_host_header_is_refused(env):
    c, *_ = env
    assert c.get("/api/runs", headers={"host": "evil.example:8000"}).status_code == 400
    assert c.get("/api/runs", headers={"host": "localhost:8000"}).status_code == 200
    assert c.get("/api/runs", headers={"host": "127.0.0.1:8000"}).status_code == 200


def test_broken_human_label_file_does_not_break_timeline(env):
    c, _, run, _ = env
    path = run.step_dir("T3e") / "human_labels" / f"{CLIP_ID}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("labels: [unclosed\n  - {a\n")
    r = c.get(f"{BASE}/clips/{CLIP_ID}/timeline")
    assert r.status_code == 200
    body = r.json()
    assert body["lanes"]["human_cut_in"] == [] and body["human_error"]
    assert body["human_error_code"] == "ParserError"
    assert body["lanes"]["cut_in"]  # the other lanes are intact
    path.write_text(f"clip_id: {CLIP_ID}\nlabeled: true\nlabels: []\n")
    fixed = c.get(f"{BASE}/clips/{CLIP_ID}/timeline").json()
    assert fixed["human_error"] is None and fixed["human_error_code"] is None


def test_malformed_run_yaml_is_skipped_in_list(env):
    c, _, _, data_root = env
    bad = data_root / "pipeline" / "2026-12-05_smoke"
    bad.mkdir(parents=True)
    (bad / "run.yaml").write_text("run_id: [broken\n")
    r = c.get("/api/runs")
    assert r.status_code == 200
    assert [x["run_id"] for x in r.json()] == [RUN_ID]


def test_label_errors_are_vietnamese_and_one_based(env):
    c, *_ = env
    url = f"{BASE}/clips/{CLIP_ID}/cut_in_labels"
    ok = {"start_s": 1.0, "end_s": 2.0}
    r = c.put(url, json={"labels": [ok, {"start_s": 5.0, "end_s": 3.0}]})
    assert r.status_code == 422 and r.json()["detail"].startswith("Đoạn 2:")
    r = c.put(url, json={"labels": [{"start_s": 1.0, "end_s": 2.0, "enter_s": 9.0}]})
    assert r.status_code == 422 and r.json()["detail"].startswith("Đoạn 1:")


def test_review_to_p2_5_flow(env, tmp_path):
    """The web saves a corrected sentence; P2.5 (the step function, with the fixture's trajectory config: the job
    subprocess would need the real HF config) then trains on that sentence and marks its source."""
    c, _, run, _ = env
    t_us = c.get(f"{BASE}/coc").json()[0]["t_us"]
    assert _put(c, t_us, corrected_coc="Xe SUV cắt vào làn, ego giảm tốc.").status_code == 200
    p2_5_samples(run,
                 overwrite=True, config=tmp_path / "traj_config.json")
    items = c.get(f"{BASE}/samples", params={"phase": 2}).json()["items"]
    hit = [i for i in items if round(i["t0_s"] * 1e6) == t_us]
    assert len(hit) == 1
    assert hit[0]["cot_source"] == "human_corrected" and hit[0]["cot"] == "Xe SUV cắt vào làn, ego giảm tốc."
