import json

import pytest
import yaml

from helpers import CLIP_ID, make_raw_clip
from tagdrive.coc.validate import STAGES
from tagdrive.pipeline import HumanFile, Run
from tagdrive.pipeline.phase2 import keyframes_hash, p2_1_keyframes, p2_2_coc_vlm, p2_3_vlm_validation, p2_4_human_review
from tagdrive.pipeline.preprocess import t1_standard_clip, t2_meta_action
from tagdrive.schema import Tag, write_jsonl

pytest.importorskip("alpamayo2_super")


@pytest.fixture
def run(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0)
    run = Run.open(tmp_path, "2026-11-26_smoke", [CLIP_ID])
    t1_standard_clip(run)
    t2_meta_action(run)
    write_jsonl([Tag(CLIP_ID, "cut_in", 2.5, 6.0, 0.9, "t@0", {"track_id": 1})],
                run.prepare("T3", CLIP_ID) / "tags.jsonl")
    p2_1_keyframes(run)
    return run


def ok_times(run) -> list[int]:
    data = json.loads((run.step_dir("P2.1", CLIP_ID) / "keyframes.json").read_text())
    return [k["t_us"] for k in data if k["status"] == "ok"]


def old_coc_run(root, times: list[int]):
    """A CoC run folder as the old layout keeps it: labels, the 3 stage files, usage rows, run.yaml, review."""
    (root / CLIP_ID).mkdir(parents=True)
    for t in times:
        (root / CLIP_ID / f"cot_{t}.yaml").write_text(yaml.safe_dump(
            {"event_start_timestamp": t, "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": f"s{t}"}}}))
    for spec in STAGES.values():
        rows = [{"row_key": f"{CLIP_ID}_{t}", "ok": True} for t in times]
        (root / f"{spec['output']}.json").write_text(json.dumps(rows))
        (root / f"{spec['output']}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    steps = ["coc"] * len(times) + ["stage1", "stage2", "stage3"] * len(times)
    (root / "usage.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in steps))
    (root / "run.yaml").write_text("runs: []\n")
    (root / "review.yaml").write_text(yaml.safe_dump({"reviewer": "me", "labels": [
        {"clip_id": CLIP_ID, "t_s": times[0] / 1e6, "verdict": "ok", "corrected_coc": ""}]}))
    return root


def test_p2_1_writes_keyframes_and_timeline(run):
    assert ok_times(run) == [2_500_000]  # the cut-in start; constant speed gives no meta-action change
    assert (run.step_dir("P2.1", CLIP_ID) / "keyframes.png").exists()
    assert run.record["steps"]["P2.1"]["how"] == "run"


def test_estimate_json_lists_every_ok_keyframe(run, tmp_path):
    path = tmp_path / "out" / "est.json"
    before = sorted(run.step_dir("P2.2").rglob("*"))
    p2_2_coc_vlm(run, estimate=True, estimate_json=path)
    data = json.loads(path.read_text())
    assert data["run_id"] == run.run_id
    assert data["keyframes_hash"] == keyframes_hash(run)
    assert [(r["clip_id"], r["t_us"]) for r in data["rows"]] == [(CLIP_ID, 2_500_000)]
    assert all(r["cost_usd"] is not None for r in data["rows"])
    assert data["total_usd"] == sum(r["cost_usd"] for r in data["rows"])
    assert sorted(run.step_dir("P2.2").rglob("*")) == before  # nothing written (only the README exists)


def test_p2_2_p2_3_never_call_the_api_unasked(run):
    with pytest.raises(RuntimeError, match="paid API"):
        p2_2_coc_vlm(run)
    with pytest.raises(RuntimeError, match="paid API"):
        p2_3_vlm_validation(run)
    assert not (run.step_dir("P2.2") / CLIP_ID).exists()


def test_reuse_checks_labels_against_keyframes(run, tmp_path):
    wrong = old_coc_run(tmp_path / "wrong", [2_500_000, 4_000_000])
    with pytest.raises(ValueError, match="keyframes of P2.1"):
        p2_2_coc_vlm(run, reuse=wrong)

    old = old_coc_run(tmp_path / "old", ok_times(run))
    p2_2_coc_vlm(run, reuse=old)
    p2_3_vlm_validation(run, reuse=old)
    p2_4_human_review(run, reuse=old)
    assert (run.step_dir("P2.2") / CLIP_ID / "cot_2500000.yaml").exists()
    assert [json.loads(x)["step"] for x in (run.step_dir("P2.2") / "usage.jsonl").read_text().splitlines()] == ["coc"]
    assert len((run.step_dir("P2.3") / "usage.jsonl").read_text().splitlines()) == 3
    assert all((run.step_dir("P2.3") / f"{s['output']}.json").exists() for s in STAGES.values())
    steps = run.record["steps"]
    assert [steps[s]["how"] for s in ("P2.2", "P2.3", "P2.4")] == ["reuse"] * 3
    assert "1/1 câu đã duyệt (ok 1)" in steps["P2.4"]["note"]


def test_p2_3_reuse_needs_every_label_validated(run, tmp_path):
    old = old_coc_run(tmp_path / "old", ok_times(run))
    p2_2_coc_vlm(run, reuse=old)
    stage1 = old / f"{STAGES[1]['output']}.json"
    stage1.write_text("[]")
    with pytest.raises(ValueError, match="lacks ok rows"):
        p2_3_vlm_validation(run, reuse=old)


def test_p2_4_skeleton_once_then_never_touched(run, tmp_path):
    p2_2_coc_vlm(run, reuse=old_coc_run(tmp_path / "old", ok_times(run)))
    p2_4_human_review(run)
    path = run.step_dir("P2.4") / "review.yaml"
    skeleton = yaml.safe_load(path.read_text())
    assert skeleton["labels"][0]["coc"] == "s2500000" and skeleton["labels"][0]["verdict"] is None
    assert "0/1 câu đã duyệt" in run.record["steps"]["P2.4"]["note"]

    path.write_text(path.read_text().replace("verdict: null", "verdict: wrong"))  # the person reviews
    p2_4_human_review(run, overwrite=True, reuse=tmp_path / "old")  # neither overwrite nor reuse replaces it
    assert yaml.safe_load(path.read_text())["labels"][0]["verdict"] == "wrong"
    assert "không ghi đè" in run.record["steps"]["P2.4"]["note"]
    with pytest.raises(HumanFile):
        run.guard("P2.4", path)


def test_p2_5_to_p2_7_with_a_reused_train_run(run, tmp_path):
    import numpy as np

    from tagdrive.pipeline.phase2 import p2_5_samples, p2_6_train, p2_7_results
    from tagdrive.train.export import read_samples
    from test_train_export import CKPT

    old = old_coc_run(tmp_path / "old", ok_times(run))
    p2_2_coc_vlm(run, reuse=old)
    p2_3_vlm_validation(run, reuse=old)
    p2_4_human_review(run, reuse=old)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CKPT))
    p2_5_samples(run, config=cfg)
    out = run.step_dir("P2.5")
    meta, records = read_samples(out)
    assert [r["cot"] for r in records] == ["s2500000"] and meta["used"][0]["cot_source"] == "vlm"
    assert json.loads((out / "checks.json").read_text())["skipped"] == []
    assert len(read_samples(out / "pack")[1]) == 1 and "pack/ gồm 1 mẫu, mọi mẫu" in run.record["steps"]["P2.5"]["note"]

    train = tmp_path / "phase2_train"
    (train / "adapter").mkdir(parents=True)
    (train / "samples.txt").write_text(records[0]["id"] + "\n")
    (train / "loss.csv").write_text("step,epoch,sample,loss,traj_loss,cot_loss,traj_acc,cot_acc,seconds\n"
                                    "1,1,0,20.0,10.0,10.0,0.0,0.0,5.0\n2,1,0,1.0,0.5,0.5,0.9,0.9,5.0\n")
    (train / "generations.json").write_text(json.dumps([{
        "id": records[0]["id"], "t0_us": records[0]["t0_us"], "real_cot": "s2500000", "before_text": "x",
        "after_text": "<|cot_start|>s2500000<|cot_end|>", "before_error_6_4s_m": 3.0, "after_error_6_4s_m": 0.5}]))
    z = np.zeros((1, 64, 3))
    np.savez(train / "predictions.npz", ego_history_xyz=np.zeros((1, 16, 3)), ego_future_xyz=z, before_xyz=z,
             after_xyz=z)
    p2_6_train(run, reuse=train)
    p2_7_results(run)
    assert run.record["steps"]["P2.6"]["how"] == "reuse"
    assert {p.name for p in run.step_dir("P2.7").glob("*.png")} == {"loss.png", "answers.png"}

    (train / "samples.txt").write_text("other/1\n")
    with pytest.raises(ValueError, match="train set"):
        p2_6_train(run, overwrite=True, reuse=train)


def test_refresh_review_note(run):
    from tagdrive.coc.review import save_review_entry
    from tagdrive.pipeline.phase2 import refresh_review_note
    t = ok_times(run)[0]
    (run.step_dir("P2.2") / CLIP_ID).mkdir(parents=True, exist_ok=True)
    (run.step_dir("P2.2") / CLIP_ID / f"cot_{t}.yaml").write_text(yaml.safe_dump(
        {"event_start_timestamp": t, "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": "s"}}}))
    p2_4_human_review(run)
    assert "0/1 câu đã duyệt (chưa có)" in run.record["steps"]["P2.4"]["note"]
    save_review_entry(run.step_dir("P2.4") / "review.yaml", run.step_dir("P2.2"), CLIP_ID, t, "ok", "", "", "web")
    note = refresh_review_note(run)
    assert note == run.record["steps"]["P2.4"]["note"]
    assert note.startswith("tạo khung trống để người duyệt; 1/1 câu đã duyệt (ok 1); sửa trên web ")
    again = refresh_review_note(run)
    assert again.count("sửa trên web") == 1 and again.count("câu đã duyệt") == 1
    assert run.record["steps"]["P2.4"]["how"] == "run"
