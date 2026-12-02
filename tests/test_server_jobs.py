"""Web job runner, run creation, adding clips and the API cost gate (fake interpreters, tmp dirs, no real data)."""

import json
import os
import stat
import sys
import time

import pytest
from fastapi.testclient import TestClient

from helpers import CLIP_ID, make_raw_clip
from tagdrive.pipeline import Run
from tagdrive.server import jobs as jobs_mod
from tagdrive.server.app import create_app
from tagdrive.server.clips import check_raw_clip
from tagdrive.server.jobs import JobBusy, JobRunner, build_commands

CAMS = tuple(f"CAM_P_{n}" for n in ("F", "FL", "FR", "L", "R", "B", "LB", "RB"))
RUN_ID = "2026-12-01_smoke"


def fake_python(tmp_path, body="exit 0"):
    p = tmp_path / "fakepy"
    p.write_text(f"#!/bin/sh\n{body}\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def wait_done(runner, timeout=20):
    runner.wait(timeout)


@pytest.fixture
def root(tmp_path):
    make_raw_clip(tmp_path / "raw", cams=CAMS, seconds=0.2)
    return tmp_path


@pytest.fixture
def run(root):
    return Run.open(root, RUN_ID, [CLIP_ID])


@pytest.fixture
def client(root, run):
    return TestClient(create_app(root))


# ---- JobRunner ---------------------------------------------------------------------------------------------
def test_job_runs_and_logs(run):
    runner = JobRunner(run.data_root)
    job = runner.start(RUN_ID, ["-c", "print('a'); print('b')"])
    assert job["status"] == "running"
    wait_done(runner)
    state = json.loads((run.path / ".web" / "jobs" / f"{job['job_id']}.json").read_text())
    assert state["status"] == "done" and state["returncode"] == 0 and state["ended"]
    assert len(state["started"].partition(".")[2]) == 6
    lines = runner.log(job["job_id"], 0)
    assert lines[1:] == ["a", "b"] and runner.log(job["job_id"], 2) == ["b"]
    assert runner.current() is None


def test_failed_job(run):
    runner = JobRunner(run.data_root)
    job = runner.start(RUN_ID, ["-c", "import sys; sys.exit(3)"])
    wait_done(runner)
    assert runner.get(job["job_id"])["status"] == "failed" and runner.get(job["job_id"])["returncode"] == 3


def test_chain_stops_at_first_failure(run):
    runner = JobRunner(run.data_root)
    job = runner.start(RUN_ID, [["-c", "print('one')"], ["-c", "raise SystemExit(1)"], ["-c", "print('three')"]])
    wait_done(runner)
    text = "\n".join(runner.log(job["job_id"], 0))
    assert "one" in text and "three" not in text and runner.get(job["job_id"])["status"] == "failed"


def test_second_job_while_running_is_refused(run):
    runner = JobRunner(run.data_root)
    runner.start(RUN_ID, ["-c", "import time; time.sleep(1.5)"])
    with pytest.raises(JobBusy):
        runner.start(RUN_ID, ["-c", "pass"])
    wait_done(runner)
    runner.start(RUN_ID, ["-c", "pass"])  # free again
    wait_done(runner)


def test_second_job_is_409_over_http(root, run):
    app = create_app(root)
    app.state.jobs = JobRunner(root, python=fake_python(root, "sleep 1.5"))
    c = TestClient(app)
    assert c.post(f"/api/runs/{RUN_ID}/jobs", json={"steps": ["t1"]}).status_code == 200
    assert c.get("/api/jobs/current").json()["run_id"] == RUN_ID
    assert c.post(f"/api/runs/{RUN_ID}/jobs", json={"steps": ["t2"]}).status_code == 409
    app.state.jobs.wait()
    assert c.get("/api/jobs/current").json() is None


def test_dead_pid_running_job_becomes_failed_after_restart(run):
    d = run.path / ".web" / "jobs"
    d.mkdir(parents=True)
    state = {"job_id": "20261201-000000-abcdef", "run_id": RUN_ID, "argv": [], "status": "running",
             "returncode": None, "started": "x", "ended": None, "pid": 2 ** 22 + 12345}
    (d / "20261201-000000-abcdef.json").write_text(json.dumps(state))
    runner = JobRunner(run.data_root)
    assert runner.get("20261201-000000-abcdef")["status"] == "failed"
    assert runner.current() is None


def test_live_pid_running_job_blocks_start(run):
    d = run.path / ".web" / "jobs"
    d.mkdir(parents=True)
    state = {"job_id": "20261201-000000-abcdef", "run_id": RUN_ID, "argv": [], "status": "running",
             "returncode": None, "started": "x", "ended": None, "pid": os.getpid()}
    (d / "20261201-000000-abcdef.json").write_text(json.dumps(state))
    runner = JobRunner(run.data_root)
    with pytest.raises(JobBusy):
        runner.start(RUN_ID, ["-c", "pass"])


def test_log_endpoint(root, run):
    app = create_app(root)
    app.state.jobs = JobRunner(root, python=sys.executable)
    c = TestClient(app)
    job = app.state.jobs.start(RUN_ID, ["-c", "print('x1'); print('x2')"])
    app.state.jobs.wait()
    body = c.get(f"/api/jobs/{job['job_id']}/log?since=1").json()
    assert body["lines"] == ["x1", "x2"] and body["next"] == 3 and body["status"] == "done"
    assert c.get("/api/jobs/nope/log").status_code == 404
    assert c.get("/api/jobs/../x/log").status_code == 404


def test_run_job_history_filters_step_and_returns_newest_first(client, run):
    jobs = run.path / ".web" / "jobs"
    jobs.mkdir(parents=True)

    def write_job(second, steps):
        job_id = f"20261201-0000{second:02d}-abcdef"
        at = f"2026-12-01T00:00:{second:02d}"
        path = jobs / f"{job_id}.json"
        path.write_text(json.dumps({
            "job_id": job_id, "run_id": RUN_ID, "steps": steps, "status": "done",
            "returncode": 0, "started": at, "ended": at,
        }))
        os.utime(path, (second, second))
        return job_id

    oldest = write_job(1, ["t1"])
    newest = write_job(2, ["T1", "t2"])
    other = write_job(3, ["t2"])
    write_job(4, None)

    url = f"/api/runs/{RUN_ID}/jobs"
    response = client.get(url, params={"step": "T1"})
    assert response.status_code == 200
    assert [job["job_id"] for job in response.json()] == [newest, oldest]
    assert [job["job_id"] for job in client.get(url, params={"step": "t2"}).json()] == [other, newest]
    assert client.get(url, params={"step": "T3"}).json() == []


def test_run_job_history_unknown_run_404(client):
    response = client.get("/api/runs/2026-12-01_full/jobs", params={"step": "T1"})
    assert response.status_code == 404
    assert response.json() == {"detail": "run not found"}


# ---- steps -> argv -----------------------------------------------------------------------------------------
def test_step_mapping(run):
    cmds = build_commands(run, ["p2.1", "t1", "p1.2", "t2"], overwrite=True, sample=f"{CLIP_ID}:2.0")
    names = [(c[0].rsplit("/", 1)[1], c[1:c.index("--run")]) for c in cmds]
    assert names == [("preprocess.py", ["t1", "t2"]), ("phase1.py", ["p1.2"]), ("phase2.py", ["p2.1"])]
    assert all("--overwrite" in c and c[c.index("--data") + 1] == str(run.data_root) for c in cmds)
    assert "--sample" in cmds[1] and "--sample" not in cmds[0]
    assert "--api" not in sum(cmds, [])


def test_job_endpoint_refuses(client):
    url = f"/api/runs/{RUN_ID}/jobs"
    for steps in (["p1.3"], ["p2.6"], ["p2.7"], ["p1.5"], ["zz"], [], ["p2.2"], ["t4"]):  # train, unknown, paid, wrong mode
        assert client.post(url, json={"steps": steps}).status_code == 400, steps
    assert client.post(url, json={"steps": ["p1.2"], "sample": "nope:1"}).status_code == 422
    assert client.post("/api/runs/2026-12-01_full/jobs", json={"steps": ["t1"]}).status_code == 404


# ---- new run -----------------------------------------------------------------------------------------------
def test_create_run(root):
    import datetime as dt
    client = TestClient(create_app(root))
    today = dt.date.today().isoformat()
    r = client.post("/api/runs", json={"mode": "smoke", "clips": [CLIP_ID]})
    assert r.status_code == 200 and r.json()["run_id"] == f"{today}_smoke"
    assert client.post("/api/runs", json={"mode": "smoke", "clips": [CLIP_ID]}).json()["run_id"] == f"{today}_smoke_b"
    assert (root / "pipeline" / f"{today}_smoke" / "run.yaml").is_file()
    assert client.post("/api/runs", json={"mode": "big", "clips": [CLIP_ID]}).status_code == 422
    assert client.post("/api/runs", json={"mode": "smoke", "clips": ["nope"]}).status_code == 422
    assert client.post("/api/runs", json={"mode": "smoke", "clips": []}).status_code == 422
    assert client.post("/api/runs", json={"mode": "full", "clips": ["../raw"]}).status_code == 422


# ---- clips -------------------------------------------------------------------------------------------------
def test_list_raw_clips(root):
    raw = root / "raw"
    incomplete = raw / "20260303_incomplete"
    incomplete.mkdir()
    (raw / "not_a_clip.txt").touch()
    (raw / "broken_link").symlink_to(root / "absent", target_is_directory=True)
    (root / "outside_raw").mkdir()
    client = TestClient(create_app(root))

    assert client.get("/api/clips").json() == [
        {"clip_id": CLIP_ID}, {"clip_id": incomplete.name},
    ]
    assert client.get("/api/clips", params=[("check", "true"), ("clip", CLIP_ID)]).json() == [
        {"clip_id": CLIP_ID, "missing": [], "date": "2026-03-03", "vehicle": "TEST",
         "duration_s": 0.167, "camera_count": 8, "expected_camera_count": 8},
    ]
    assert client.get("/api/clips", params={"check": "true", "clip": incomplete.name}).json() == [
        {"clip_id": incomplete.name, "missing": check_raw_clip(incomplete), "date": "2026-03-03",
         "vehicle": None, "duration_s": None, "camera_count": 0, "expected_camera_count": 8},
    ]
    assert client.get("/api/clips", params={"check": "true", "clip": "../outside_raw"}).json() == []


def test_check_raw_clip_ok_and_missing_nav(root, tmp_path):
    clip = root / "raw" / CLIP_ID
    assert check_raw_clip(clip) == []
    import shutil
    shutil.rmtree(clip / "OTHERS" / "NAV")
    assert check_raw_clip(clip) == ["OTHERS/*NAV*.csv"]


def test_check_raw_clip_few_cameras_and_no_calibration(tmp_path):
    clip = make_raw_clip(tmp_path / "x", cams=CAMS[:3], seconds=0.1)
    assert check_raw_clip(clip) == ["CAMERA/CAM_P_* (có 3/8 camera)"]
    import shutil
    shutil.rmtree(clip / "Calibration_params")
    assert "Calibration_params/" in check_raw_clip(clip)


def test_list_raw_clip_without_front_frames(tmp_path, monkeypatch):
    clip = make_raw_clip(tmp_path / "raw", cams=("CAM_P_L", "CAM_P_R"), seconds=0.1)
    (clip / "CAMERA" / "CAM_P_F.jpg").touch()
    monkeypatch.setattr("tagdrive.server.clips.NUM_CAMERAS", 6)
    row, = TestClient(create_app(tmp_path)).get("/api/clips?check=true").json()
    assert row["camera_count"] == 2 and row["duration_s"] is None
    assert row["expected_camera_count"] == 6
    assert row["missing"] == check_raw_clip(clip)


def test_check_raw_clip_calibration_without_period_for_date(tmp_path):
    src = tmp_path / "src"
    clip = make_raw_clip(src, cams=CAMS, seconds=0.1)
    late = src.parent / "20260325_0900_VF6_01_late"
    clip.rename(late)
    problems = check_raw_clip(late)
    assert len(problems) == 1 and "2026-03-25" in problems[0] and problems[0].startswith("Calibration_params")


def test_add_clip_symlinks_and_never_copies(client, root, tmp_path):
    src = make_raw_clip(tmp_path / "elsewhere", cams=CAMS, seconds=0.1)
    renamed = src.parent / "20260303_0900_VF6_01_copy"
    src.rename(renamed)
    r = client.post("/api/clips", json={"path": str(renamed)})
    assert r.status_code == 200 and r.json()["clip_id"] == renamed.name
    link = root / "raw" / renamed.name
    assert link.is_symlink() and link.resolve() == renamed.resolve()
    assert client.post("/api/clips", json={"path": str(renamed)}).status_code == 409
    assert renamed.name in [c["clip_id"] for c in client.get("/api/clips").json()]
    assert client.get("/api/clips", params={"check": "true", "clip": renamed.name}).json() == [
        {"clip_id": renamed.name, "missing": [], "date": "2026-03-03", "vehicle": "VF6_01",
         "duration_s": 0.067, "camera_count": 8, "expected_camera_count": 8},
    ]


def test_add_clip_refusals(client, root, tmp_path):
    assert client.post("/api/clips", json={"path": "relative/dir"}).status_code == 422
    assert client.post("/api/clips", json={"path": str(tmp_path / "nothing")}).status_code == 422
    empty = tmp_path / "20260303_empty"
    empty.mkdir()
    r = client.post("/api/clips", json={"path": str(empty)})
    assert r.status_code == 422 and r.json()["detail"]["missing"]
    assert not (root / "raw" / empty.name).exists()


def test_add_clip_calibration_gap_makes_no_symlink(client, root, tmp_path):
    src = make_raw_clip(tmp_path / "s", cams=CAMS, seconds=0.1)
    late = src.parent / "20260325_0900_VF6_01_late"
    src.rename(late)
    r = client.post("/api/clips", json={"path": str(late)})
    assert r.status_code == 422 and "2026-03-25" in r.json()["detail"]["missing"][0]
    assert not (root / "raw" / late.name).exists()


# ---- API gate ----------------------------------------------------------------------------------------------
@pytest.fixture
def api_app(root, run, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    kf = run.step_dir("P2.1", CLIP_ID)
    kf.mkdir(parents=True)
    (kf / "keyframes.json").write_text(json.dumps([{"t_us": 1, "status": "ok"}]))
    app = create_app(root)
    app.state.jobs = JobRunner(root, python=fake_python(root))
    return app


def write_estimate(run, total=0.5, cost=0.5, hash_=None):
    from tagdrive.pipeline.phase2 import keyframes_hash
    (run.path / ".web").mkdir(exist_ok=True)
    doc = {"run_id": run.run_id, "keyframes_hash": hash_ or keyframes_hash(run),
           "rows": [{"clip_id": CLIP_ID, "t_us": 1, "images": 16, "input_tokens": 1, "output_tokens": 1, "cost_usd": cost}],
           "total_usd": total}
    (run.path / ".web" / "estimate.json").write_text(json.dumps(doc))


def post_api(app, total, steps=("p2.2", "p2.3")):
    return TestClient(app).post(f"/api/runs/{RUN_ID}/jobs/api", json={"steps": list(steps), "confirm_total_usd": total})


def test_api_without_estimate_is_400(api_app):
    r = post_api(api_app, 0.5)
    assert r.status_code == 400 and "ước tính" in r.json()["detail"]


def test_api_without_key_is_400_and_run_reports_it(api_app, run, monkeypatch):
    write_estimate(run)
    monkeypatch.delenv("OPENAI_API_KEY")
    r = post_api(api_app, 0.5)
    assert r.status_code == 400 and "OPENAI_API_KEY" in r.json()["detail"]
    detail = TestClient(api_app).get(f"/api/runs/{RUN_ID}").json()
    assert detail["has_api_key"] is False and "sk-" not in json.dumps(detail)


def test_api_stale_hash_is_400(api_app, run):
    write_estimate(run)
    kf = run.step_dir("P2.1", CLIP_ID) / "keyframes.json"
    kf.write_text(json.dumps([{"t_us": 2, "status": "ok"}]))
    r = post_api(api_app, 0.5)
    assert r.status_code == 400 and "cũ" in r.json()["detail"]


def test_api_wrong_total_is_400(api_app, run):
    write_estimate(run)
    assert post_api(api_app, 0.4).status_code == 400


def test_api_unknown_cost_is_400(api_app, run):
    write_estimate(run, total=None, cost=None)
    assert post_api(api_app, 0.0).status_code == 400
    write_estimate(run, total=0.5, cost=None)
    assert post_api(api_app, 0.5).status_code == 400


def test_api_only_for_paid_steps(api_app, run):
    write_estimate(run)
    assert post_api(api_app, 0.5, steps=("p2.1",)).status_code == 400


def test_api_confirmed_starts_with_api_flag(api_app, run):
    write_estimate(run)
    r = post_api(api_app, 0.5)
    assert r.status_code == 200
    argv = r.json()["argv"][0]
    assert "--api" in argv and argv[1:3] == ["p2.2", "p2.3"] and argv[0].endswith("phase2.py")
    api_app.state.jobs.wait()
    assert has_key_not_logged(api_app, r.json()["job_id"])


def has_key_not_logged(app, job_id):
    return "sk-test" not in "\n".join(app.state.jobs.log(job_id, 0))


def test_free_job_never_has_api_flag(root, run):
    app = create_app(root)
    app.state.jobs = JobRunner(root, python=fake_python(root))
    r = TestClient(app).post(f"/api/runs/{RUN_ID}/jobs", json={"steps": ["t1", "t2", "p2.1"]})
    assert r.status_code == 200 and all("--api" not in c for c in r.json()["argv"])
    app.state.jobs.wait()


def test_estimate_runs_phase2_script(root, run):
    app = create_app(root)
    fake = root / "fake_est.py"
    fake.write_text("import sys,json\np=sys.argv[sys.argv.index('--estimate-json')+1]\n"
                    "open(p,'w').write(json.dumps({'run_id':'r','keyframes_hash':'h','rows':[],'total_usd':0.1}))\n")
    wrapper = fake_python(root, f'exec {sys.executable} {fake} "$@"')
    app.state.jobs = JobRunner(root, python=wrapper)
    r = TestClient(app).post(f"/api/runs/{RUN_ID}/estimate")
    assert r.status_code == 200 and r.json()["total_usd"] == 0.1
    assert (run.path / ".web" / "estimate.json").is_file()


# ---- fix round 1 -------------------------------------------------------------------------------------------
def test_exception_in_worker_still_fails_job_and_frees_slot(run):
    runner = JobRunner(run.data_root, python=None)  # Popen raises TypeError, not OSError
    job = runner.start(RUN_ID, ["-c", "pass"])
    runner.wait()
    assert runner.get(job["job_id"])["status"] == "failed" and runner.get(job["job_id"])["returncode"] is None
    assert runner.current() is None
    runner.python = sys.executable
    runner.start(RUN_ID, ["-c", "pass"])
    runner.wait()


def test_partial_last_log_line_is_held_back_until_complete(run):
    runner = JobRunner(run.data_root)
    job = runner.start(RUN_ID, ["-c", "import sys,time; sys.stdout.write('abc\\nhal'); sys.stdout.flush(); time.sleep(1.5); print('f')"])
    deadline = time.time() + 10
    while time.time() < deadline and "abc" not in runner.log(job["job_id"], 0):
        time.sleep(0.1)
    seen = runner.log(job["job_id"], 0)
    assert "abc" in seen and not any(l.startswith("hal") for l in seen)
    runner.wait()
    assert runner.log(job["job_id"], 0)[-2:] == ["abc", "half"]


def test_estimate_holds_the_slot_and_a_job_start_meanwhile_is_409(root, run):
    app = create_app(root)
    runner = JobRunner(root, python=fake_python(root))
    app.state.jobs = runner
    token = runner.claim(RUN_ID, "estimate")
    r = TestClient(app).post(f"/api/runs/{RUN_ID}/jobs", json={"steps": ["t1"]})
    assert r.status_code == 409
    assert TestClient(app).post(f"/api/runs/{RUN_ID}/estimate").status_code == 409
    runner.release(token)
    assert TestClient(app).post(f"/api/runs/{RUN_ID}/jobs", json={"steps": ["t1"]}).status_code == 200
    runner.wait()


def test_estimate_route_releases_slot_after_running(root, run):
    app = create_app(root)
    fake = root / "est_fail.py"
    fake.write_text("raise SystemExit(2)\n")
    app.state.jobs = JobRunner(root, python=fake_python(root, f'exec {sys.executable} {fake}'))
    assert TestClient(app).post(f"/api/runs/{RUN_ID}/estimate").status_code == 400
    assert app.state.jobs.current() is None


def test_estimate_hash_is_taken_before_the_rows(run, monkeypatch):
    """A P2.1 change while the rows are priced leaves the stored hash at the old keyframes, so the gate refuses."""
    import tagdrive.pipeline.phase2 as p2
    kf = run.step_dir("P2.1", CLIP_ID)
    kf.mkdir(parents=True)
    (kf / "keyframes.json").write_text(json.dumps([{"t_us": 1, "status": "ok"}]))
    before = p2.keyframes_hash(run)

    class PC:
        def __init__(self, *a):
            pass

    def changing_estimate(*a, **k):
        (kf / "keyframes.json").write_text(json.dumps([{"t_us": 2, "status": "ok"}]))
        return [{"t_us": 1, "images": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.1}]

    monkeypatch.setattr(p2, "PreparedClip", PC)
    monkeypatch.setattr(p2, "estimate_clip", changing_estimate)
    monkeypatch.setattr(p2, "keyframes_of", lambda *a: [])
    monkeypatch.setattr(p2, "read_jsonl", lambda *a: [])
    out = run.path / ".web" / "estimate.json"
    p2.p2_2_coc_vlm(run, estimate_json=out)
    stored = json.loads(out.read_text())["keyframes_hash"]
    assert stored == before and stored != p2.keyframes_hash(run)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert "cũ" in jobs_mod.api_refusal(run, 0.1)
