import json
import shutil
import threading

import pytest

from tagdrive.server.catalog import Catalog, NotFound
from tagdrive.server.jobs import Jobs, rebuild_run
from tagdrive.server.review import save_review


def test_job_runs_and_reports_progress():
    jobs = Jobs()

    def work(progress, n):
        for i in range(n):
            progress(i + 1, n)
        return {"n": n}

    jid = jobs.submit("demo", work, 3)
    job = jobs.wait(jid, timeout=5)
    assert job["state"] == "done" and job["result"] == {"n": 3} and job["progress"] == [3, 3]
    assert job["kind"] == "demo" and job["error"] is None


def test_job_error_is_recorded():
    jobs = Jobs()

    def boom(progress):
        raise RuntimeError("no luck")

    job = jobs.wait(jobs.submit("demo", boom), timeout=5)
    assert job["state"] == "error" and "no luck" in job["error"]


def test_one_job_at_a_time():
    jobs = Jobs()
    gate = threading.Event()
    first = jobs.submit("a", lambda progress: gate.wait(5))
    second = jobs.submit("b", lambda progress: 1)
    assert jobs.get(second)["state"] == "queued"
    gate.set()
    assert jobs.wait(first, 5)["state"] == "done" and jobs.wait(second, 5)["state"] == "done"


def test_unknown_job():
    with pytest.raises(NotFound):
        Jobs().get("nope")


def test_rebuild_copies_new_review_into_c_sample(ui_ws, tmp_path):
    coc = tmp_path / "coc"
    shutil.copytree(ui_ws["cfg"].coc_dir, coc)
    cat = Catalog(ui_ws["cfg"].__class__(**{**ui_ws["cfg"].__dict__, "coc_dir": coc}))
    cid, kf = ui_ws["clip_id"], ui_ws["kf_us"]
    sample = coc / ui_ws["run"] / cid / "samples" / f"{kf}.json"
    assert json.loads(sample.read_text())["human_review"] is None
    usage_before = (coc / ui_ws["run"] / "usage.jsonl").read_text()

    save_review(cat, ui_ws["run"], cid, kf, "wrong", "parallel", "")
    seen = []
    result = rebuild_run(lambda d, n: seen.append((d, n)), cat, ui_ws["run"])
    assert result["clips"] == [{"clip_id": cid, "reused": 1, "errors": 0}]
    assert seen[-1] == (1, 1)
    assert json.loads(sample.read_text())["human_review"]["verdict"] == "wrong"
    assert (coc / ui_ws["run"] / "usage.jsonl").read_text() == usage_before  # nothing paid, nothing logged
