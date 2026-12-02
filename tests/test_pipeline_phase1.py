import json
import os
from pathlib import Path

import pytest

from helpers import CLIP_ID, make_raw_clip
from tagdrive.pipeline import Run, StepExists
from tagdrive.pipeline.phase1 import (SHOW_SAMPLE, default_sample, p1_1_samples, p1_2_conversation, p1_3_train_vlm,
                                      p1_4_train_expert, p1_5_results, pick_sample)
from tagdrive.pipeline.preprocess import t1_standard_clip, t4_split
from tagdrive.train.export import read_samples
from test_train_export import CKPT


@pytest.fixture
def setup(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CKPT))
    return tmp_path, cfg


def test_smoke_samples_and_pack(setup):
    data, cfg = setup
    run = Run.open(data, "2026-11-26_smoke", [CLIP_ID])
    t1_standard_clip(run)
    p1_1_samples(run, config=cfg, pack_size=3)
    out = run.step_dir("P1.1")
    meta, records = read_samples(out)
    assert meta["num_samples"] == len(records) > 3 and "split" not in meta["clips"][CLIP_ID]
    assert json.loads((out / "checks.json").read_text())["num_samples"] == len(records)
    pmeta, packed = read_samples(out / "pack")
    assert len(packed) == 3 and packed[0]["id"] == records[0]["id"] and packed[-1]["id"] == records[-1]["id"]
    assert "pack/ gồm 3 mẫu" in run.record["steps"]["P1.1"]["note"]
    with pytest.raises(StepExists):
        p1_1_samples(run, config=cfg)

    # a reused train run: the pack holds exactly the samples it was trained on
    trained = data / "samples.txt"
    trained.write_text(f"{records[2]['id']}\n{records[1]['id']}  extra words\n")
    p1_1_samples(run, overwrite=True, config=cfg, pack_ids=trained)
    _, packed = read_samples(out / "pack")
    assert [r["id"] for r in packed] == [records[2]["id"], records[1]["id"]]


def test_full_has_splits_and_no_pack(setup):
    data, cfg = setup
    run = Run.open(data, "2026-11-26_full", [CLIP_ID])
    t1_standard_clip(run)
    t4_split(run)
    p1_1_samples(run, config=cfg)
    meta, _ = read_samples(run.step_dir("P1.1"))
    assert meta["clips"][CLIP_ID]["split"] == "train"
    assert not (run.step_dir("P1.1") / "pack").exists()


VLM = Path(os.environ.get("TAGDRIVE_TEST_VLM", Path(__file__).resolve().parents[2] / "data/hf/Qwen3-VL-8B-Instruct"))


@pytest.mark.skipif(not (VLM / "tokenizer.json").exists(), reason=f"no processor files in {VLM}")
def test_p1_2_writes_text_and_figures(setup):
    data, cfg = setup
    run = Run.open(data, "2026-11-26_smoke", [CLIP_ID])
    t1_standard_clip(run)
    p1_1_samples(run, config=cfg, pack_size=2)
    p1_2_conversation(run, sample=("0303", 5.0), processor=str(VLM))
    out = run.step_dir("P1.2")
    names = sorted(p.name for p in out.iterdir() if p.name != "README.md")
    assert names == ["03-03_t0_5.0s_answer.png", "03-03_t0_5.0s_conversation.txt", "03-03_t0_5.0s_input.png",
                     "03-03_t0_5.0s_summary.json", "03-03_t0_5.0s_tokens.txt"]
    conv = (out / "03-03_t0_5.0s_conversation.txt").read_text()
    assert f"image: raw/{CLIP_ID}/CAMERA/CAM_P_F/" in conv and "<|traj_future|> ×128" in conv
    tokens = (out / "03-03_t0_5.0s_tokens.txt").read_text()
    assert "130 vị trí tính loss" in tokens and "future trajectory" in tokens
    summary = json.loads((out / "03-03_t0_5.0s_summary.json").read_text())
    assert summary["loss_tokens"] == 130 and summary["total_tokens"] > summary["image_tokens"] > 0
    assert "![03-03_t0_5.0s_input.png](03-03_t0_5.0s_input.png)" in (out / "README.md").read_text()


def fake_train_outputs(root: Path, ids: list[str]) -> tuple[Path, Path]:
    """Stage 1 and 2 output folders as a train run elsewhere leaves them (no model weights needed to reuse)."""
    import numpy as np

    s1, s2 = root / "stage1", root / "stage2"
    for d in (s1, s2):
        d.mkdir()
        (d / "samples.txt").write_text("".join(f"{i}\n" for i in ids))
    (s1 / "loss.csv").write_text("step,epoch,sample,loss,acc,seconds\n1,1,0,19.7,0.0,5.9\n2,1,1,9.1,0.2,4.4\n")
    (s2 / "loss.csv").write_text("step,update,sample,loss,seconds\n1,1,0,1.1,\n1,2,0,0.9,\n")
    (s1 / "adapter").mkdir()
    (s1 / "adapter" / "token_rows.pt").write_bytes(b"rows")
    (s2 / "expert").mkdir()
    (s2 / "expert" / "expert.pt").write_bytes(b"w")
    n, z = len(ids), np.zeros((len(ids), 64, 3))
    np.savez(s2 / "predictions.npz", ids=np.array(ids), ego_history_xyz=np.zeros((n, 16, 3)), ego_future_xyz=z,
             expert_xyz=z + [1.0, 0.0, 0.0], vlm_xyz=z + [0.0, 2.0, 0.0], vlm_tokens=np.zeros((n, 128)),
             future_tokens=np.zeros((n, 128)))
    return s1, s2


def test_p1_3_p1_4_reuse_checks_the_samples(setup):
    data, cfg = setup
    run = Run.open(data, "2026-11-26_smoke", [CLIP_ID])
    t1_standard_clip(run)
    p1_1_samples(run, config=cfg, pack_size=3)
    _, packed = read_samples(run.step_dir("P1.1") / "pack")
    ids = [r["id"] for r in packed]

    (data / "wrong").mkdir()
    wrong, _ = fake_train_outputs(data / "wrong", ids[:2])
    with pytest.raises(ValueError, match="train set"):
        p1_3_train_vlm(run, reuse=wrong)
    assert not run.step_dir("P1.3").joinpath("samples.txt").exists()

    (data / "old").mkdir()
    s1, s2 = fake_train_outputs(data / "old", ids)
    p1_3_train_vlm(run, reuse=s1)
    p1_4_train_expert(run, reuse=s2)
    assert (run.step_dir("P1.3") / "adapter" / "token_rows.pt").read_bytes() == b"rows"
    e = run.record["steps"]
    assert e["P1.3"]["how"] == "reuse" and e["P1.3"]["source"].endswith("old/stage1")
    err = json.loads((run.step_dir("P1.4") / "errors.json").read_text())
    assert err["expert"] == {"mean_m": 1.0, "at_6_4s_m": 1.0} and err["vlm"]["mean_m"] == 2.0
    assert err["vlm_token_acc"] == 1.0
    p1_5_results(run)
    assert {p.name for p in run.step_dir("P1.5").glob("*.png")} == {"loss.png", "trajectories.png"}
    assert "![trajectories.png](trajectories.png)" in (run.step_dir("P1.5") / "README.md").read_text()

    with pytest.raises(FileNotFoundError, match="nothing trained"):
        p1_3_train_vlm(run, overwrite=True, reuse=s2)  # right samples, but no adapter/ there
    (s2 / "samples.txt").write_text(ids[0] + "\n")
    with pytest.raises(ValueError, match="P1.3"):
        p1_4_train_expert(run, overwrite=True, reuse=s2)


def test_default_sample_prefers_show_sample_then_keyframe_then_middle(tmp_path):
    for c in ("20260303_x", "20260401_a"):
        (tmp_path / "raw" / c).mkdir(parents=True)
    recs = [{"clip_id": "20260401_a", "t0_us": int(t * 1e6)} for t in (1.0, 2.0, 3.0)]
    assert default_sample(Run.open(tmp_path, "2026-12-01_smoke", ["20260303_x"]), recs) == SHOW_SAMPLE

    run = Run.open(tmp_path, "2026-12-02_smoke", ["20260401_a"])
    assert default_sample(run, recs) == ("20260401_a", 2.0)  # no P2.1: middle sample
    kf = run.step_dir("P2.1", "20260401_a")
    kf.mkdir(parents=True)
    (kf / "keyframes.json").write_text(json.dumps([{"t_us": 1_000_000, "status": "dropped"},
                                                   {"t_us": 2_000_000, "status": "ok"}]))
    assert default_sample(run, recs) == ("20260401_a", 2.0)
    # a keyframe off the t0 grid resolves to the nearest sample of its own clip, never another clip's
    other = [{"clip_id": "20260501_z", "t0_us": int(t * 1e6)} for t in (1.0, 2.0, 3.0)]
    (kf / "keyframes.json").write_text(json.dumps([{"t_us": 2_550_000, "status": "ok"}]))
    both = other + recs
    pick = pick_sample(both, *default_sample(run, both))
    assert pick["clip_id"] == "20260401_a" and pick["t0_us"] == 3_000_000
    with pytest.raises(ValueError):
        pick_sample(recs, "nope", 1.0)
