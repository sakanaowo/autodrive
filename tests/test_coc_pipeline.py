import json

import pytest
import yaml

from helpers import FakeOpenAI, make_raw_clip
from tagdrive.coc.config import CocConfig, Price
from tagdrive.coc.keyframes import select_keyframes
from tagdrive.coc.openai_client import ResponsesClient
from tagdrive.coc.pipeline import estimate_clip, label_clip, record_run, validate_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip, ego_10hz
from tagdrive.schema import Tag
from tagdrive.taggers.meta_action import run_meta_action

pytest.importorskip("alpamayo2_super")

COC = json.dumps({"ego_behavior_schema": {"effect_on_ego_behavior": "Slow down for the car cutting in."}})
S1 = json.dumps({"visual_evidence_score": 0.9, "scene_factor_hallucination_score": 0.1, "explanation": "a"})
S2 = json.dumps({"behavior_match_score": 0.8, "longitudinal_match_score": 0.9, "lateral_match_score": 0.7,
                 "behavior_hallucination_score": 0.1, "explanation": "b"})
S3 = json.dumps({"decision_supported_by_video": 1.0, "causal_evidence_score": 0.8, "causal_consistency_score": 0.85,
                 "causal_hallucination_score": 0.05, "explanation": "c"})
CFG = CocConfig()


@pytest.fixture()
def setup(tmp_path):
    raw = make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0)
    clip = PreparedClip(convert_clip(raw, tmp_path / "processed", PrepConfig()))
    cid = clip.meta["clip_id"]
    meta = run_meta_action(ego_10hz(clip, CFG.camera), cid)
    tags = [Tag(cid, "cut_in", 2.5, 6.0, 0.9, "t@0", {"track_id": 1}),
            Tag(cid, "cut_in", 3.5, 7.0, 0.9, "t@0", {"track_id": 2})]
    sel = select_keyframes(clip, tags, CFG, meta)
    return clip, sel.keyframes, meta, tmp_path / "labels", tmp_path / "eval"


def _client(outputs):
    sdk = FakeOpenAI(outputs)
    return ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)}), sdk


def test_label_then_validate_then_resume_without_calls(setup):
    clip, kfs, meta, labels, evals = setup
    cid = clip.meta["clip_id"]
    client, sdk = _client([COC, COC, S1, S2, S3, S1, S2, S3])
    s = label_clip(clip, kfs, meta, client, CFG, labels)
    assert (s.labeled, s.errors) == (2, 0) and len(sdk.calls) == 2
    rec = yaml.safe_load((labels / cid / "cot_2500000.yaml").read_text())
    assert rec["final_content"]["ego_behavior_schema"]["effect_on_ego_behavior"].startswith("Slow down")
    v = validate_clip(clip, labels, client, CFG, evals)
    assert (v.labeled, v.errors) == (6, 0) and len(sdk.calls) == 8
    for name in ("coc_eval_stage1_evidence", "coc_eval_stage2_behavior", "coc_eval_stage3_causal"):
        assert len(json.loads((evals / f"{name}.json").read_text())) == 2
    rows = json.loads((evals / "coc_eval_stage3_causal.json").read_text())
    assert rows[0]["evaluation"]["causal_consistency_score"] == 0.85
    used = [json.loads(line)["step"] for line in (labels / "usage.jsonl").read_text().splitlines()]
    assert used == ["coc", "coc"]
    used = [json.loads(line)["step"] for line in (evals / "usage.jsonl").read_text().splitlines()]
    assert sorted(set(used)) == ["stage1", "stage2", "stage3"] and len(used) == 6
    assert s.cost_usd + v.cost_usd == pytest.approx(8 * (1000 * 1 + 200 * 5) / 1e6)
    record_run(labels / "run.yaml", CFG, client, s, "P2.2")
    run = yaml.safe_load((labels / "run.yaml").read_text())
    assert run["runs"][-1]["model"] == "gpt-6.1-terra" and run["runs"][-1]["done"] == 2

    client2, sdk2 = _client([])  # any call would fail: nothing left to pay for
    s2 = label_clip(clip, kfs, meta, client2, CFG, labels)
    v2 = validate_clip(clip, labels, client2, CFG, evals)
    assert len(sdk2.calls) == 0 and (s2.reused, v2.reused, s2.errors + v2.errors) == (2, 6, 0)


def test_error_on_one_keyframe_does_not_stop_the_other(setup):
    clip, kfs, meta, labels, _ = setup
    client, _ = _client([{"status": "incomplete", "text": "", "reason": "max_output_tokens"}, COC])
    s = label_clip(clip, kfs, meta, client, CFG, labels)
    cid = clip.meta["clip_id"]
    assert (s.labeled, s.errors) == (1, 1)
    assert not (labels / cid / "cot_2500000.yaml").exists() and (labels / cid / "cot_3500000.yaml").exists()
    first = json.loads((labels / "usage.jsonl").read_text().splitlines()[0])
    assert first["error"].startswith("IncompleteResponse") and first["usage"]["response_tokens"] == 200


def test_only_runs_the_requested_keyframe(setup):
    clip, kfs, meta, labels, _ = setup
    client, _ = _client([COC])
    s = label_clip(clip, kfs, meta, client, CFG, labels, only_s=[3.5])
    assert s.labeled == 1 and (labels / clip.meta["clip_id"] / "cot_3500000.yaml").exists()


def test_estimate_calls_nothing_and_writes_nothing(setup):
    clip, kfs, meta, labels, _ = setup
    est = estimate_clip(clip, kfs, meta, CFG)
    assert not labels.exists() and len(est) == 2
    e = est[0]
    assert e["images"] == 16 + 4 + 12 + 16 and e["input_tokens"] > 0 and e["cost_usd"] > 0


def test_offline_never_calls_and_reports_what_is_missing(setup):
    clip, kfs, meta, labels, evals = setup
    s = label_clip(clip, kfs, meta, None, CFG, labels)
    assert s.errors == 2 and s.labeled == 0
    assert not list(labels.glob("*/cot_*.yaml"))
    rows = [json.loads(line) for line in (labels / "usage.jsonl").read_text().splitlines()]
    assert all(r["error"].startswith("offline") for r in rows)
    v = validate_clip(clip, labels, None, CFG, evals)
    assert (v.labeled, v.errors) == (0, 0)  # no label, nothing to validate
