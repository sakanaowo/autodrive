"""Phase 2 training from a phase 1 `checkpoint/` (mode full) on a tiny Qwen3-VL (CPU): `--init-from` loads it, the
sentence and trajectory get a loss, a checkpoint comes out. Mode smoke (QLoRA from an adapter) needs a GPU."""

import json

import pytest
import yaml

from helpers import make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.train.collate import Phase1Collator
from tagdrive.train.phase2 import export_phase2
from tagdrive.train.phase2_train import train_phase2
from tagdrive.train.stage1 import save_checkpoint
from tagdrive.train.vlm import load_phase1
from test_train_export import CKPT
from test_train_stage1 import VLM, tiny_model

pytestmark = pytest.mark.skipif(not (VLM / "tokenizer.json").exists(), reason=f"no processor files in {VLM}")
SENT = "Slow down for the car cutting in from the right."


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase2_train")
    prepared = convert_clip(make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0), root / "processed", PrepConfig())
    cid = prepared.name
    (root / "labels" / cid).mkdir(parents=True)
    (root / "labels" / cid / "cot_3000000.yaml").write_text(yaml.safe_dump(
        {"event_start_timestamp": 3_000_000, "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": SENT}}}))
    (root / "review.yaml").write_text(yaml.safe_dump({"labels": [{"clip_id": cid, "t_s": 3.0, "verdict": "ok"}]}))
    cfg = root / "config.json"
    cfg.write_text(json.dumps(CKPT))
    export_phase2(root / "labels", root / "review.yaml", [prepared], root / "samples", config_path=cfg)
    collator = Phase1Collator.from_pretrained(root / "samples", str(VLM), min_pixels=64 * 64, max_pixels=96 * 96)
    save_checkpoint(tiny_model(collator), root / "phase1" / "checkpoint")  # stands for P1.3 of a full run
    return root, collator


def test_full_phase2_from_a_phase1_checkpoint(setup, tmp_path):
    root, collator = setup
    res = train_phase2(collator, collator.records, root / "phase1" / "checkpoint", tmp_path, "full", "unused",
                       steps=2, lr=1e-3, max_text=3, device="cpu")
    assert res["num_samples"] == 1
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["checkpoint", "generations.json", "loss.csv", "predictions.npz", "samples.txt"]
    rows = (tmp_path / "loss.csv").read_text().splitlines()
    assert rows[0].split(",")[4:6] == ["traj_loss", "cot_loss"] and len(rows) == 3
    assert all(float(r.split(",")[5]) > 0 for r in rows[1:])  # the sentence has a loss of its own
    g = json.loads((tmp_path / "generations.json").read_text())[0]
    assert g["real_cot"] == SENT and "before_text" in g and "after_error_6_4s_m" in g
    _, kind, _ = load_phase1(tmp_path / "checkpoint", "unused", collator.ids["history_id0"], len(collator.tokenizer),
                             trainable=False, device="cpu")
    assert kind == "checkpoint"


def test_mode_must_match_the_phase1_model(setup, tmp_path):
    root, collator = setup
    with pytest.raises(ValueError, match="mode smoke trains from a phase 1 adapter"):
        train_phase2(collator, collator.records, root / "phase1" / "checkpoint", tmp_path, "smoke", "unused",
                     steps=1, device="cpu")
