import json

import pytest
import yaml

from helpers import CLIP_ID, make_raw_clip
from tagdrive.evaluate import is_labeled
from tagdrive.pipeline import HumanFile, Run, StepExists
from tagdrive.pipeline.preprocess import t1_standard_clip, t2_meta_action, t3e_eval, t4_split
from tagdrive.schema import Tag, read_jsonl, write_jsonl


@pytest.fixture
def run(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=12.0, nav_end_s=14.0)
    return Run.open(tmp_path, "2026-11-26_smoke", [CLIP_ID])


def test_t1_t2(run):
    t1_standard_clip(run)
    d = run.step_dir("T1", CLIP_ID)
    for f in ("meta.json", "egomotion.parquet", "calibration.json", "quality.json", "camera/CAM_P_F.timestamps.parquet"):
        assert (d / f).exists(), f
    facts = json.loads((d / "checks/checks.json").read_text())
    assert facts["valid_t0"]["CAM_P_F"] > 0 and "LIDAR" in facts["calib"]
    assert [s["ok"] for s in facts["samples"]] == [True, True, False]  # NAV ends at 14 s: 10.0 lacks 6.4 s of future
    assert (d / "checks/sample_3.0s.png").exists() and (d / "checks/frames_3.0s.png").exists()
    assert json.loads((d / "meta.json").read_text())["source_dir"] == f"../../../../../raw/{CLIP_ID}"
    assert run.record["steps"]["T1"]["how"] == "run"
    with pytest.raises(StepExists):
        t1_standard_clip(run)

    t2_meta_action(run)
    m = run.step_dir("T2", CLIP_ID)
    tags = read_jsonl(m / "tags.jsonl")
    assert tags and all(g.clip_id == CLIP_ID for g in tags)
    assert any(g.tag.startswith("ego.long.") for g in tags)  # driving straight at constant speed
    assert (m / "ego.png").exists() and (m / "ego.csv").exists()
    readme = (run.path / "preprocess/02_meta_action/README.md").read_text()
    assert f"![ego.png]({CLIP_ID}/ego.png)" in readme


def test_t3e_copies_labels_once_and_never_overwrites(run, tmp_path):
    t3 = run.prepare("T3", CLIP_ID)
    write_jsonl([Tag(CLIP_ID, "cut_in", 3.5, 7.5, 0.9, "cut_in_tracker@test", {"track_id": 4, "enter_s": 5.0})],
                t3 / "tags.jsonl")
    src = tmp_path / "labels"
    src.mkdir()
    (src / f"{CLIP_ID}.yaml").write_text(yaml.safe_dump(
        {"clip_id": CLIP_ID, "labels": [{"tag": "cut_in", "start_s": 3.0, "end_s": 7.8, "enter_s": 4.8}]}))

    t3e_eval(run, labels_from=src, video=False)
    out = run.step_dir("T3e")
    res = json.loads((out / "results.json").read_text())
    assert res["total"]["tp"] == 1 and res["total"]["fp"] == 0 and res["total"]["fn"] == 0
    m = res["clips"][CLIP_ID]["matches"][0]
    assert m["d_start"] == 0.5 and m["d_enter"] == 0.2 and m["d_end"] == -0.3
    assert "nhãn người chép" in run.record["steps"]["T3e"]["note"]

    # a person edits the labels: re-running keeps the edit, labels_from is not copied again
    edited = out / "human_labels" / f"{CLIP_ID}.yaml"
    edited.write_text(yaml.safe_dump({"clip_id": CLIP_ID, "labels": []}))
    t3e_eval(run, overwrite=True, labels_from=src, video=False)
    assert yaml.safe_load(edited.read_text())["labels"] == []
    assert json.loads((out / "results.json").read_text())["total"]["fp"] == 1
    with pytest.raises(HumanFile):
        run.guard("T3e", edited)


def test_t3e_template_for_unlabeled_clip(run):
    write_jsonl([], run.prepare("T3", CLIP_ID) / "tags.jsonl")
    t3e_eval(run, video=False)
    labels = yaml.safe_load((run.step_dir("T3e") / "human_labels" / f"{CLIP_ID}.yaml").read_text())
    assert labels == {"clip_id": CLIP_ID, "labeled": False, "labels": []}
    assert "khung trống" in run.record["steps"]["T3e"]["note"]


def test_t3e_leaves_unlabeled_clips_out(run):
    write_jsonl([Tag(CLIP_ID, "cut_in", 3.5, 7.5, 0.9, "cut_in_tracker@test", {})], run.prepare("T3", CLIP_ID) / "tags.jsonl")
    t3e_eval(run, video=False)
    res = json.loads((run.step_dir("T3e") / "results.json").read_text())
    assert (res["total"]["tp"], res["total"]["fp"], res["total"]["fn"]) == (0, 0, 0)
    assert res["unlabeled"] == [CLIP_ID]
    assert res["clips"][CLIP_ID] == {"labeled": False, "preds": 1}
    assert not is_labeled(run.step_dir("T3e") / "human_labels" / f"{CLIP_ID}.yaml")
    assert not is_labeled(run.path / "missing.yaml")


def test_t3e_old_label_file_without_key_counts(run):
    write_jsonl([Tag(CLIP_ID, "cut_in", 3.5, 7.5, 0.9, "cut_in_tracker@test", {})], run.prepare("T3", CLIP_ID) / "tags.jsonl")
    out = run.prepare("T3e")
    (out / "human_labels").mkdir()
    (out / "human_labels" / f"{CLIP_ID}.yaml").write_text(yaml.safe_dump({"clip_id": CLIP_ID, "labels": []}))
    t3e_eval(run, overwrite=True, video=False)
    res = json.loads((out / "results.json").read_text())
    assert res["total"]["fp"] == 1 and res["unlabeled"] == []


def test_t4_only_in_full(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=4.0)
    smoke = Run.open(tmp_path, "2026-11-26_smoke", [CLIP_ID])
    t1_standard_clip(smoke)
    t4_split(smoke)
    assert not smoke.step_dir("T4").exists() and smoke.record["steps"]["T4"]["how"] == "skipped"

    full = Run.open(tmp_path, "2026-11-26_full", [CLIP_ID])
    t1_standard_clip(full)
    t4_split(full)
    split = json.loads((full.step_dir("T4") / "split.json").read_text())
    assert split["clips"][CLIP_ID]["split"] == "train"  # one cell only
    assert split["config"]["cell_km"] == 2.0
