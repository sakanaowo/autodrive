"""Human cut-in labels over the web (T3e): save, read back, refusals. Tmp dirs only."""

import pytest
from fastapi.testclient import TestClient

from helpers import CLIP_ID, make_raw_clip
from tagdrive.evaluate import LABEL_TEMPLATE, is_labeled
from tagdrive.pipeline import Run
from tagdrive.server.app import create_app

RUN_ID = "2026-12-01_smoke"
URL = f"/api/runs/{RUN_ID}/clips/{CLIP_ID}/cut_in_labels"
SEG = {"start_s": 3.03, "enter_s": 4.77, "end_s": 7.8, "cls": "car", "side": "right", "note": "SUV"}


@pytest.fixture
def env(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=0.2)
    run = Run.open(tmp_path, RUN_ID, [CLIP_ID])
    app = create_app(tmp_path)
    return TestClient(app), app, run.step_dir("T3e") / "human_labels" / f"{CLIP_ID}.yaml"


def test_get_without_file_is_unlabeled(env):
    c, _, path = env
    assert c.get(URL).json() == {"labeled": False, "labels": []}
    path.parent.mkdir(parents=True)
    path.write_text(LABEL_TEMPLATE.format(clip_id=CLIP_ID))
    assert c.get(URL).json() == {"labeled": False, "labels": []}


def test_put_two_segments_then_get(env):
    c, _, path = env
    second = {"start_s": 9.0, "end_s": 11.5, "cls": "truck", "side": "left", "start_observed": False, "note": ""}
    r = c.put(URL, json={"labels": [SEG, second]})
    assert r.status_code == 200
    got = c.get(URL).json()
    assert got["labeled"] is True and len(got["labels"]) == 2
    assert got["labels"][0] == SEG and got["labels"][1]["start_observed"] is False
    assert is_labeled(path) and path.read_text().startswith("# Human labels")
    assert "tag: cut_in" in path.read_text()


def test_empty_list_is_a_labeled_negative(env):
    c, _, path = env
    assert c.put(URL, json={"labels": []}).status_code == 200
    assert c.get(URL).json() == {"labeled": True, "labels": []} and is_labeled(path)


@pytest.mark.parametrize("bad", [
    {**SEG, "end_s": 2.0}, {**SEG, "enter_s": 9.0}, {**SEG, "cls": "tank"}, {**SEG, "side": "up"},
    {**SEG, "start_s": -1.0}, {"end_s": 3.0},
])
def test_invalid_label_is_422_and_file_unchanged(env, bad):
    c, _, path = env
    assert c.put(URL, json={"labels": [SEG]}).status_code == 200
    before = path.read_text()
    r = c.put(URL, json={"labels": [SEG, bad]})
    assert r.status_code == 422 and r.json()["detail"]
    assert path.read_text() == before


def test_unknown_run_or_clip_is_404(env):
    c, _, _ = env
    assert c.get(f"/api/runs/2026-12-01_nope/clips/{CLIP_ID}/cut_in_labels").status_code == 404
    assert c.get(f"/api/runs/{RUN_ID}/clips/nope/cut_in_labels").status_code == 404
    assert c.put(f"/api/runs/{RUN_ID}/clips/nope/cut_in_labels", json={"labels": []}).status_code == 404


def test_save_refused_while_a_job_runs(env):
    c, app, path = env
    app.state.jobs.claim(RUN_ID, "x")
    r = c.put(URL, json={"labels": [SEG]})
    assert r.status_code == 409 and not path.exists()


def test_t3e_job_allows_overwrite(env):
    from tagdrive.server.jobs import FREE_STEPS, build_commands
    _, _, _ = env
    assert FREE_STEPS["t3e"] == "preprocess"
    run = Run(env[1].state.data_root, RUN_ID)
    assert "--overwrite" in build_commands(run, ["t3e"], overwrite=True)[0]


def test_old_touch_s_reads_as_enter_s(env):
    c, _, path = env
    path.parent.mkdir(parents=True)
    path.write_text(f"clip_id: {CLIP_ID}\nlabeled: true\nlabels:\n  - {{tag: cut_in, start_s: 3.0, end_s: 7.8, touch_s: 4.77}}\n")
    assert c.get(URL).json()["labels"] == [{"start_s": 3.0, "end_s": 7.8, "enter_s": 4.77}]
