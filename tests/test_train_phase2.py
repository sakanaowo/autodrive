"""Phase 2 samples: which CoC trace is trained on, the exported records, and the collate labels."""

import json
import os
from pathlib import Path

import pytest
import yaml

from helpers import make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.train.conversation import build_messages
from tagdrive.train.export import read_samples
from tagdrive.train.phase2 import choose_cot, export_phase2
from test_train_export import CKPT

pytest.importorskip("alpamayo2_super")
pytest.importorskip("hydra")

VLM_SENT = "Slow down to give way to the SUV cutting into the lane from the right."
FIXED = "Follow the curve of the roundabout at steady speed."
STRUCTURED = {
    "driving_decision": {"longitudinal": "Yield (agent right-of-way)", "lateral": "None", "lateral_direction": "none"},
    "critical_components": [{"category": "Critical objects", "description": "SUV cutting in", "uncertainty": "low"}],
}
# keyframe (s) -> review entry; 6.0 s has none
REVIEW = {3.0: {"verdict": "ok"}, 4.0: {"verdict": "wrong", "corrected_coc": FIXED}, 5.0: {"verdict": "wrong"},
          5.5: {"verdict": "unsure"}}


def test_choose_cot_rule():
    assert choose_cot(None, VLM_SENT) == (None, "not_reviewed")
    assert choose_cot({"verdict": "ok", "corrected_coc": None}, VLM_SENT) == (VLM_SENT, "vlm")
    assert choose_cot({"verdict": "wrong", "corrected_coc": FIXED}, VLM_SENT) == (FIXED, "human_corrected")
    assert choose_cot({"verdict": "ok", "corrected_coc": FIXED}, VLM_SENT) == (FIXED, "human_corrected")
    assert choose_cot({"verdict": "wrong", "corrected_coc": None}, VLM_SENT) == (None, "verdict_wrong")
    assert choose_cot({"verdict": "unsure", "corrected_coc": None}, VLM_SENT) == (None, "verdict_unsure")


@pytest.fixture(scope="module")
def phase2(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase2")
    cfg = root / "config.json"
    cfg.write_text(json.dumps(CKPT))
    prepared = convert_clip(make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0), root / "processed", PrepConfig())
    cid = json.loads((Path(prepared) / "meta.json").read_text())["clip_id"]
    run = root / "coc" / "run1"
    (run / cid).mkdir(parents=True)
    for t in (3.0, 4.0, 5.0, 5.5, 6.0):
        label = {"event_start_timestamp": int(t * 1e6), "coc_prompt_version": "coc_structured_v1",
                 "final_content": {**STRUCTURED, "ego_behavior_schema": {"effect_on_ego_behavior": VLM_SENT}},
                 "extra": {"model": "gpt-test", "keyframe_sources": [{"kind": "meta_action"}]}}
        (run / cid / f"cot_{int(t * 1e6)}.yaml").write_text(yaml.safe_dump(label))
    entries = [{"clip_id": cid, "t_s": t, "coc": VLM_SENT, "note": "", "corrected_coc": "", **r} for t, r in REVIEW.items()]
    (run / "review.yaml").write_text(yaml.safe_dump({"reviewer": "test", "labels": entries}))
    out = root / "samples"
    meta = export_phase2(run, run / "review.yaml", [prepared], out, config_path=cfg)
    return out, meta, cid, cfg


def test_only_usable_traces_become_samples(phase2):
    out, meta, cid, _ = phase2
    _, records = read_samples(out)
    assert [r["t0_us"] for r in records] == [3_000_000, 4_000_000]
    assert [r["cot"] for r in records] == [VLM_SENT, FIXED]
    assert {(s["t0_us"], s["reason"]) for s in meta["skipped"]} == {
        (5_000_000, "verdict_wrong"), (5_500_000, "verdict_unsure"), (6_000_000, "not_reviewed")}
    assert meta["phase"] == 2 and meta["num_samples"] == 2 and meta["clips"][cid]["num_samples"] == 2


def test_checks_list_samples_and_skipped_labels(phase2):
    out, meta, cid, _ = phase2
    checks = json.loads((out / "checks.json").read_text())
    assert checks["num_samples"] == 2 and set(checks["per_sample"]) == {f"{cid}/3000000", f"{cid}/4000000"}
    assert [s["reason"] for s in checks["skipped"]] == ["verdict_wrong", "verdict_unsure", "not_reviewed"]
    assert meta["coc_labels"] == "../coc/run1" and meta["review"] == "../coc/run1/review.yaml"


def test_record_is_a_phase1_record_plus_cot(phase2):
    out, meta, cid, _ = phase2
    _, records = read_samples(out)
    r = records[1]
    phase1_keys = {"id", "clip_id", "t0_us", "cameras", "images", "history_tokens", "future_tokens", "arrays"}
    assert set(r) == phase1_keys | {"cot"}  # the sentence's history stays with its CoC trace
    assert len(r["history_tokens"]) == 45 and len(r["future_tokens"]) == 128
    assert (out / r["arrays"]).is_file()
    assert meta["used"][1] == {"clip_id": cid, "t0_us": 4_000_000, "cot_source": "human_corrected",
                               "coc_trace": f"{cid}/cot_4000000.yaml"}


def test_assistant_writes_the_sentence_before_the_trajectory(phase2):
    out, _, _, _ = phase2
    _, records = read_samples(out)
    r = records[0]
    system, user, assistant = build_messages(r["images"], len(r["history_tokens"]), len(r["future_tokens"]),
                                             cot=r["cot"])
    assert user["content"][-1]["text"] == ("output the chain-of-thought reasoning of the driving process, "
                                           "then output the future trajectory.")
    text = "".join(c["text"] for c in assistant["content"])
    assert text.startswith(f"<|cot_start|>{VLM_SENT}<|cot_end|><|traj_future_start|>")
    assert text.count("<|traj_future|>") == 128 and text.endswith("<|traj_future_end|>")


VLM = Path(os.environ.get("TAGDRIVE_TEST_VLM", Path(__file__).resolve().parents[2] / "data/hf/Qwen3-VL-8B-Instruct"))


@pytest.mark.skipif(not (VLM / "tokenizer.json").exists(), reason=f"no processor files in {VLM}")
def test_collate_labels_cover_sentence_and_trajectory(phase2):
    pytest.importorskip("transformers")
    from tagdrive.train.collate import Phase1Collator

    out, _, _, _ = phase2
    col = Phase1Collator.from_pretrained(out, str(VLM))
    recs = col.records
    b = col(recs)
    for row, lab, r in zip(b["input_ids"], b["labels"], recs):
        kept = lab[lab != -100]
        n_cot = len(col.tokenizer(r["cot"], add_special_tokens=False)["input_ids"])
        assert len(kept) == (n_cot + 2) + (128 + 2)
        assert kept[0] == col.cot_ids["cot_start"] and kept[-1] == col.ids["future_end"]
        assert col.tokenizer.decode(kept[1:n_cot + 1]) == r["cot"]
        # nothing the user wrote is a target: the prompt asks for the reasoning but is not learned
        assert int((row == col.cot_ids["cot_start"]).sum()) == 1
