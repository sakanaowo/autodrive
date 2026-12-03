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
    assert c.get(URL).json() == {"labeled": False, "labels": [], "has_body_comments": False}
    path.parent.mkdir(parents=True)
    path.write_text(LABEL_TEMPLATE.format(clip_id=CLIP_ID))
    got = c.get(URL).json()
    assert got["labeled"] is False and got["labels"] == []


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
    assert c.get(URL).json() == {"labeled": True, "labels": [], "has_body_comments": False} and is_labeled(path)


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


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_save_archives_previous_file_and_never_overwrites_history(env):
    c, _, path = env
    _write(path, f"# head\nclip_id: {CLIP_ID}\nlabeled: true\nlabels: []\n# diagnosis kept in history\n")
    old = path.read_text()
    assert c.put(URL, json={"labels": [SEG]}).status_code == 200
    assert c.put(URL, json={"labels": [SEG, SEG]}).status_code == 200
    assert c.put(URL, json={"labels": []}).status_code == 200
    files = sorted((path.parent / ".history").iterdir())
    assert len(files) == 3 and all(f.name.startswith(f"{CLIP_ID}_") for f in files)
    assert sum(f.read_text() == old for f in files) == 1  # the original, byte for byte


def test_failed_save_archives_nothing(env):
    c, _, path = env
    assert c.put(URL, json={"labels": [SEG]}).status_code == 200
    assert c.put(URL, json={"labels": [{**SEG, "end_s": 1.0}]}).status_code == 422
    assert not (path.parent / ".history").exists() or len(list((path.parent / ".history").iterdir())) == 0


def test_unknown_keys_follow_their_entry_not_the_index(env):
    c, _, path = env
    _write(path, f"clip_id: {CLIP_ID}\nlabeled: true\nlabels:\n"
                 "  - {tag: cut_in, start_s: 1.0, end_s: 2.0, track_id: 1}\n"
                 "  - {tag: cut_in, start_s: 3.0, end_s: 4.0, track_id: 2}\n"
                 "  - {tag: cut_in, start_s: 5.0, end_s: 6.0, track_id: 3}\n")
    got = c.get(URL).json()["labels"]
    assert [x["track_id"] for x in got] == [1, 2, 3]
    new = [got[0], got[2], {"start_s": 7.0, "end_s": 8.0}]  # form style: B deleted, D added
    out = c.put(URL, json={"labels": new}).json()["labels"]
    assert [x.get("track_id") for x in out] == [1, 3, None]
    # an API client that omits the extras loses them (the old file is in .history/)
    out = c.put(URL, json={"labels": [{"start_s": 1.0, "end_s": 2.0}]}).json()["labels"]
    assert "track_id" not in out[0]


def test_touch_s_in_request_maps_to_enter_s_only_when_alone(env):
    c, _, path = env
    out = c.put(URL, json={"labels": [{"start_s": 3.0, "end_s": 7.8, "touch_s": 4.77},
                                      {"start_s": 9.0, "end_s": 10.0, "enter_s": 9.5, "touch_s": 9.1}]}).json()["labels"]
    assert out[0]["enter_s"] == 4.77 and out[1]["enter_s"] == 9.5
    assert "touch_s" not in path.read_text()


def test_malformed_existing_file_is_422_and_untouched(env):
    c, _, path = env
    for text in ("labels: [unclosed\n", f"clip_id: x\nlabels: 5\n", "- just\n- a list\n",
                 *(f"clip_id: x\nlabels: {v}\n" for v in ("0", "false", "''", "{}"))):
        _write(path, text)
        r = c.put(URL, json={"labels": [SEG]})
        assert r.status_code == 422 and r.json()["detail"].startswith("file nhãn hiện tại hỏng")
        assert path.read_text() == text
    assert c.app.state.jobs.current() is None


def test_has_body_comments(env):
    c, _, path = env
    assert c.get(URL).json()["has_body_comments"] is False
    _write(path, f"# head\nclip_id: {CLIP_ID}\nlabeled: true\nlabels:\n  - {{tag: cut_in, start_s: 1.0, end_s: 2.0}}  # ý định\n")
    assert c.get(URL).json()["has_body_comments"] is True
    c.put(URL, json={"labels": [SEG]})
    assert c.get(URL).json()["has_body_comments"] is False


def test_slot_is_released_after_save_and_after_failure(env):
    c, app, _ = env
    assert c.put(URL, json={"labels": [{**SEG, "end_s": 1.0}]}).status_code == 422
    assert app.state.jobs.current() is None
    assert c.put(URL, json={"labels": [SEG]}).status_code == 200 and app.state.jobs.current() is None


def test_t3e_results_ignore_history_dir(tmp_path):
    import json
    from tagdrive.pipeline.preprocess import t3e_eval
    make_raw_clip(tmp_path / "raw", seconds=0.2)
    run = Run.open(tmp_path, RUN_ID, [CLIP_ID])
    from tagdrive.schema import write_jsonl
    write_jsonl([], run.prepare("T3", CLIP_ID) / "tags.jsonl")
    labels = run.step_dir("T3e") / "human_labels" / f"{CLIP_ID}.yaml"
    _write(labels, f"clip_id: {CLIP_ID}\nlabeled: true\nlabels:\n  - {{tag: cut_in, start_s: 1.0, end_s: 2.0}}\n")
    t3e_eval(run, overwrite=True, video=False)
    res = run.step_dir("T3e") / "results.json"
    before = res.read_text()
    _write(labels.parent / ".history" / f"{CLIP_ID}_20260101-000000.yaml",
           f"clip_id: {CLIP_ID}\nlabeled: true\nlabels:\n  - {{tag: cut_in, start_s: 5.0, end_s: 6.0}}\n")
    t3e_eval(run, overwrite=True, video=False)
    assert json.loads(res.read_text()) == json.loads(before)
