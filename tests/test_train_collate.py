"""Collate with the real Qwen3-VL processor files (tokenizer + preprocessor, no weights); skipped when absent.
Download: huggingface_hub.snapshot_download("Qwen/Qwen3-VL-8B-Instruct", local_dir=VF/data/hf/Qwen3-VL-8B-Instruct,
allow_patterns=["*.json", "merges.txt"], ignore_patterns=["model*"])."""

import json
import os
from pathlib import Path

import pytest

from helpers import make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.train.export import export_phase1
from test_train_export import CKPT

pytest.importorskip("alpamayo2_super")
pytest.importorskip("transformers")

VLM = Path(os.environ.get("TAGDRIVE_TEST_VLM", Path(__file__).resolve().parents[2] / "data/hf/Qwen3-VL-8B-Instruct"))
pytestmark = pytest.mark.skipif(not (VLM / "tokenizer.json").exists(), reason=f"no processor files in {VLM}")

# ids of alpamayo2's tokens in nvidia/Alpamayo2-Super config.json (traj_ids): Qwen3 vocabulary + the same additions
ALPAMAYO2_TRAJ_IDS = {"future_end": 155683, "future_id0": 152669, "future_pad": 155685, "future_start": 155681,
                      "history_end": 155676, "history_id0": 151669, "history_pad": 155684, "history_start": 155674}


@pytest.fixture(scope="module")
def collator(tmp_path_factory):
    from tagdrive.train.collate import Phase1Collator

    root = tmp_path_factory.mktemp("collate")
    cfg = root / "config.json"
    cfg.write_text(json.dumps(CKPT))
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    export_phase1([convert_clip(raw, root / "processed", PrepConfig())], root / "samples", config_path=cfg)
    return Phase1Collator.from_pretrained(root / "samples", str(VLM))


def test_token_ids_match_alpamayo2(collator):
    assert collator.ids == ALPAMAYO2_TRAJ_IDS


def test_batch(collator):
    recs = collator.records[:2]
    b = collator(recs)
    ids, labels = b["input_ids"], b["labels"]
    assert ids.shape == labels.shape and ids.shape[0] == 2
    assert b["image_grid_thw"].shape[0] == 2 * 2 * 4  # 2 samples x 2 cameras x 4 frames
    assert (ids == collator.ids["history_pad"]).sum() == 0 and (ids == collator.ids["future_pad"]).sum() == 0
    for row, lab, r in zip(ids, labels, recs):
        h0, f0 = collator.ids["history_id0"], collator.ids["future_id0"]
        assert ((row[(row >= h0) & (row < h0 + 1000)]) - h0).tolist() == r["history_tokens"]
        assert ((row[(row >= f0) & (row < f0 + 3000)]) - f0).tolist() == r["future_tokens"]
        kept = lab[lab != -100]
        assert len(kept) == 128 + 2  # future tokens + start/end markers
        assert kept[0] == collator.ids["future_start"] and kept[-1] == collator.ids["future_end"]
    assert b["ego_future_xyz"].shape == (2, 64, 3) and b["action"].shape == (2, 64, 2)
    assert b["sample_ids"] == [r["id"] for r in recs]


def test_camera_subset(tmp_path_factory, collator):
    from tagdrive.train.collate import Phase1Collator

    one = Phase1Collator(collator.dir, collator.processor, cameras=["CAM_P_F"])
    assert one(one.records[:1])["image_grid_thw"].shape[0] == 4
    with pytest.raises(KeyError):
        Phase1Collator(collator.dir, collator.processor, cameras=["CAM_P_B"])(collator.records[:1])
