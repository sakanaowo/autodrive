import json

import pytest
import yaml

from helpers import FakeOpenAI, make_raw_clip
from tagdrive.coc.config import CocConfig, Price
from tagdrive.coc.openai_client import ResponsesClient
from tagdrive.coc.pipeline import run_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.schema import Tag, write_jsonl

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
    clip_dir = convert_clip(raw, tmp_path / "processed", PrepConfig())
    tags = tmp_path / "tags.jsonl"
    write_jsonl([Tag(clip_dir.name, "cut_in", 2.5, 6.0, 0.9, "t@0", {"track_id": 1}),
                 Tag(clip_dir.name, "cut_in", 3.5, 7.0, 0.9, "t@0", {"track_id": 2})], tags)
    return clip_dir, tags, tmp_path / "out"


def _client(outputs):
    sdk = FakeOpenAI(outputs)
    return ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)}), sdk


def test_full_run_writes_everything_then_resumes_without_calls(setup):
    clip_dir, tags, out = setup
    client, sdk = _client([COC, S1, S2, S3] * 2)
    s = run_clip(clip_dir, out, tags, client, CFG)
    assert (s.labeled, s.errors) == (2, 0) and len(sdk.calls) == 8
    cid = clip_dir.name
    kfs = json.loads((out / cid / "keyframes.json").read_text())
    assert [k["t_us"] for k in kfs if k["status"] == "ok"] == [2_500_000, 3_500_000]
    rec = yaml.safe_load((out / cid / "cot_2500000.yaml").read_text())
    assert rec["final_content"]["ego_behavior_schema"]["effect_on_ego_behavior"].startswith("Slow down")
    for name in ("coc_eval_stage1_evidence", "coc_eval_stage2_behavior", "coc_eval_stage3_causal"):
        assert len(json.loads((out / f"{name}.json").read_text())) == 2
    meta = json.loads((out / cid / "samples" / "2500000.json").read_text())
    assert meta["validation"]["stage3"]["causal_consistency_score"] == 0.85
    assert (out / cid / "samples" / "3500000.npz").is_file()
    usage = [json.loads(line) for line in (out / "usage.jsonl").read_text().splitlines()]
    assert len(usage) == 8 and {u["step"] for u in usage} == {"coc", "stage1", "stage2", "stage3"}
    assert s.cost_usd == pytest.approx(8 * (1000 * 1 + 200 * 5) / 1e6)
    run = yaml.safe_load((out / "run.yaml").read_text())
    assert run["runs"][-1]["model"] == "gpt-6.1-terra" and run["runs"][-1]["labeled"] == 2

    client2, sdk2 = _client([])  # any call would fail: nothing left to pay for
    s2 = run_clip(clip_dir, out, tags, client2, CFG)
    assert len(sdk2.calls) == 0 and (s2.labeled, s2.errors) == (0, 0) and s2.reused == 2


def test_error_on_one_keyframe_does_not_stop_the_other(setup):
    clip_dir, tags, out = setup
    client, sdk = _client([{"status": "incomplete", "text": "", "reason": "max_output_tokens"}, COC, S1, S2, S3])
    s = run_clip(clip_dir, out, tags, client, CFG)
    assert (s.labeled, s.errors) == (1, 1)
    assert not (out / clip_dir.name / "cot_2500000.yaml").exists()
    assert (out / clip_dir.name / "cot_3500000.yaml").exists()
    first = json.loads((out / "usage.jsonl").read_text().splitlines()[0])
    assert first["error"].startswith("IncompleteResponse") and first["usage"]["response_tokens"] == 200


def test_only_runs_the_requested_keyframe(setup):
    clip_dir, tags, out = setup
    client, sdk = _client([COC, S1, S2, S3])
    s = run_clip(clip_dir, out, tags, client, CFG, only_s=[3.5])
    assert s.labeled == 1 and (out / clip_dir.name / "cot_3500000.yaml").exists()


def test_dry_run_calls_nothing_and_writes_nothing(setup):
    clip_dir, tags, out = setup
    s = run_clip(clip_dir, out, tags, None, CFG, dry_run=True)
    assert not out.exists()
    assert len(s.estimates) == 2
    e = s.estimates[0]
    assert e["images"] == 16 + 4 + 12 + 16 and e["input_tokens"] > 0 and e["cost_usd"] > 0


def test_review_yaml_reaches_the_c_sample_and_offline_rerun_is_free(setup):
    clip_dir, tags, out = setup
    client, _ = _client([COC, S1, S2, S3] * 2)
    run_clip(clip_dir, out, tags, client, CFG)
    cid = clip_dir.name
    (out / "review.yaml").write_text(
        f"reviewer: me\nlabels:\n  - {{clip_id: {cid}, t_s: 2.5, verdict: wrong, note: parallel car}}\n")
    s = run_clip(clip_dir, out, tags, None, CFG)  # offline: no client at all
    assert (s.errors, s.labeled, s.reused) == (0, 0, 2)
    m25 = json.loads((out / cid / "samples" / "2500000.json").read_text())
    m35 = json.loads((out / cid / "samples" / "3500000.json").read_text())
    assert m25["human_review"] == {"verdict": "wrong", "note": "parallel car", "corrected_coc": None, "reviewer": "me"}
    assert m25["cot"].startswith("Slow down")  # VLM sentence kept
    assert m35["human_review"] is None


def test_offline_run_never_calls_and_reports_what_is_missing(setup):
    clip_dir, tags, out = setup
    s = run_clip(clip_dir, out, tags, None, CFG)
    assert s.errors == 2 and s.labeled == 0
    assert not list((out / clip_dir.name).glob("cot_*.yaml"))
    rows = [json.loads(line) for line in (out / "usage.jsonl").read_text().splitlines()]
    assert all(r["error"].startswith("offline") for r in rows)
