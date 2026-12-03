"""Mode full of stage 1 on a tiny, randomly initialised Qwen3-VL (2 layers, CPU): every weight learns, the vision
encoder at LR x 0.1, the checkpoint loads back. Mode smoke (QLoRA) needs a GPU and is not run here."""

import json
import os
from pathlib import Path

import pytest
import torch

from helpers import make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.train import vlm
from tagdrive.train.collate import Phase1Collator
from tagdrive.train.export import export_phase1
from tagdrive.train.stage1 import VISION_LR_SCALE, full_param_groups, train_stage1
from tagdrive.train.vlm import ROWS_FILE, grow_vocab, load_phase1, prepare, to_device, trajectory_loss
from test_train_export import CKPT

VLM = Path(os.environ.get("TAGDRIVE_TEST_VLM", Path(__file__).resolve().parents[2] / "data/hf/Qwen3-VL-8B-Instruct"))
pytestmark = pytest.mark.skipif(not (VLM / "tokenizer.json").exists(), reason=f"no processor files in {VLM}")


@pytest.fixture(scope="module")
def collator(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage1")
    prepared = convert_clip(make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0), root / "processed", PrepConfig())
    cfg = root / "config.json"
    cfg.write_text(json.dumps(CKPT))
    export_phase1([prepared], root / "samples", config_path=cfg)
    return Phase1Collator.from_pretrained(root / "samples", str(VLM), min_pixels=64 * 64, max_pixels=96 * 96)


def tiny_model(collator):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen3VLConfig(
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[1]),
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=151936,
                         rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True}))
    model = Qwen3VLForConditionalGeneration(config).float()
    grow_vocab(model, collator.ids["history_id0"], len(collator.tokenizer))
    return prepare(model, trainable=True)


def test_new_token_rows_start_at_the_mean(collator):
    model = tiny_model(collator)
    first = collator.ids["history_id0"]
    for table in (model.get_input_embeddings().weight, model.get_output_embeddings().weight):
        assert table.shape[0] == len(collator.tokenizer)
        torch.testing.assert_close(table[-1], table[:first].mean(0))


def test_every_weight_learns_and_vision_lr_is_scaled(collator):
    model = tiny_model(collator)
    loss, _ = trajectory_loss(model, to_device(collator(collator.records[:1]), "cpu", torch.float32))
    loss.backward()
    names = [n for n, p in model.named_parameters()]
    assert all(p.requires_grad for p in model.parameters())
    assert [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()] == []

    groups = {g["name"]: g for g in full_param_groups(model, 1e-3)}
    assert groups["vision"]["lr"] == pytest.approx(1e-3 * VISION_LR_SCALE)
    vision = {id(p) for p in groups["vision"]["params"]}
    assert vision == {id(p) for n, p in model.named_parameters() if ".visual." in f".{n}"} and vision
    assert len(groups["vision"]["params"]) + len(groups["language"]["params"]) == len(names)


def test_full_run_saves_a_checkpoint_that_loads_back(collator, tmp_path):
    model = tiny_model(collator)
    before = model.lm_head.weight.detach().clone()
    out = train_stage1(collator, collator.records[:2], tmp_path, "full", "unused", steps=2, lr=1e-3,
                       device="cpu", model=model)
    assert out == tmp_path / "checkpoint" and (tmp_path / "samples.txt").read_text().count("\n") == 2
    assert len((tmp_path / "loss.csv").read_text().splitlines()) == 3
    assert not torch.equal(model.lm_head.weight, before)  # it trained

    loaded, kind, groups = load_phase1(out, "unused", collator.ids["history_id0"], len(collator.tokenizer),
                                       trainable=False, device="cpu")
    assert groups is None
    assert kind == "checkpoint" and not loaded.training
    w = loaded.lm_head.weight  # loaded in bf16, as mode full trains
    assert w.dtype == torch.bfloat16 and torch.equal(w, model.lm_head.weight.to(torch.bfloat16))


def test_load_phase1_tells_adapter_from_checkpoint(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vlm, "load_vlm", lambda *a, **k: (calls.append(k["adapter_dir"]) or "peft", {"lora": []}))
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / ROWS_FILE).write_bytes(b"")
    assert load_phase1(tmp_path / "adapter", "base", 10, 20, trainable=True) == ("peft", "adapter", {"lora": []})
    assert calls == [tmp_path / "adapter"]
    with pytest.raises(FileNotFoundError):
        load_phase1(tmp_path, "base", 10, 20, trainable=True)


def test_stage2_trains_on_a_full_checkpoint_vlm(collator, tmp_path):
    """Stage 2 is the same in both modes; here the frozen VLM is a full (non-peft) model, as mode full saves."""
    from tagdrive.train.stage2 import train_stage2

    vlm = prepare(tiny_model(collator).to(torch.bfloat16), trainable=False)
    res = train_stage2(collator, collator.records[:2], None, tmp_path, "unused", steps=2, inner=2, hidden=32,
                       intermediate=64, heads=4, device="cpu", adam_8bit=False, vlm=vlm)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["expert", "loss.csv", "predictions.npz", "samples.txt"]
    assert all(v == v for v in res.values())  # finite, not NaN
    assert not any(p.requires_grad for p in vlm.parameters())
