import json

import pytest

from helpers import FakeOpenAI, make_raw_clip
from tagdrive.coc import prompts as P
from tagdrive.coc.config import CocConfig, Price
from tagdrive.coc.openai_client import ResponsesClient
from tagdrive.coc.validate import STAGES, finalize_json, stage_frames, validate_keyframe
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip

CFG = CocConfig()
COC = "Decelerate to yield to the SUV cutting in."
S1 = json.dumps({"visual_evidence_score": 0.9, "scene_factor_hallucination_score": 0.1, "explanation": "ok"})
S2 = json.dumps({"behavior_match_score": 0.8, "longitudinal_match_score": 0.9, "lateral_match_score": 0.7,
                 "behavior_hallucination_score": 0.1, "explanation": "Observed longitudinal: decelerate."})
S3 = json.dumps({"decision_supported_by_video": 1.0, "causal_evidence_score": 0.8, "causal_consistency_score": 0.85,
                 "causal_hallucination_score": 0.05, "explanation": "ok"})


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("val")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    return PreparedClip(convert_clip(raw, root / "processed", PrepConfig()))


def _frames():
    return [{"file": f"f{i}.jpg", "t_us": 1000 * i, "frame_idx": i} for i in range(16)]


def test_stage_frames_split_the_16_frames():
    fr = _frames()
    assert [f["frame_idx"] for f in stage_frames(fr, 1, CFG)] == [0, 1, 2, 3]  # -2.0 ... -0.5 s
    assert [f["frame_idx"] for f in stage_frames(fr, 2, CFG)] == list(range(4, 16))  # 0 ... +5.5 s
    assert [f["frame_idx"] for f in stage_frames(fr, 3, CFG)] == list(range(16))


def _run(clip, outputs, frames):
    sdk = FakeOpenAI(outputs)
    client = ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)})
    recs = validate_keyframe(client, clip, "clipA", 2_000_000, COC, "out/clipA/cot_2000000.yaml", frames, CFG)
    return recs, sdk


def _real_frames(clip):
    from tagdrive.coc.vlm_input import select_frames

    idx, t, files = select_frames(clip, CFG, 2_000_000)
    return [{"file": f, "t_us": int(tt), "frame_idx": int(i)} for f, tt, i in zip(files, t, idx)]


def test_three_stages_send_prompt_then_images(clip):
    recs, sdk = _run(clip, [S1, S2, S3], _real_frames(clip))
    assert [len(c["input"][0]["content"]) - 1 for c in sdk.calls] == [4, 12, 16]
    for stage, call in zip((1, 2, 3), sdk.calls):
        (msg,) = call["input"]
        assert msg["role"] == "user"
        assert msg["content"][0] == {"type": "input_text",
                                     "text": P.STAGES[stage].build_prompt("clipA", 2_000_000, COC)}
        assert all(p["type"] == "input_image" and p["detail"] == "high" for p in msg["content"][1:])
    assert [r["stage"] for r in recs] == [1, 2, 3]


def test_record_fields_like_the_repo(clip):
    recs, _ = _run(clip, [S1, S2, S3], _real_frames(clip))
    r = recs[1]
    assert r["row_key"] == "clipA_2000000" and r["clip_id"] == "clipA" and r["event_timestamp"] == 2_000_000
    assert r["video_segment"] == "6s_future" and r["coc_label"] == COC and r["ok"] is True
    assert r["yaml_path"] == "out/clipA/cot_2000000.yaml" and r["evaluator_model_name"] == "gpt-6.1-terra"
    assert r["evaluation"]["behavior_match_score"] == 0.8 and r["evaluation"]["explanation"].startswith("Observed")
    assert r["parse_error"] is None and r["error"] is None and r["model_response_raw"] == S2
    assert r["usage"]["prompt_tokens"] == 1000 and len(r["frame_times_us"]) == 12


def test_out_of_range_score_is_a_parse_error(clip):
    bad = S1.replace("0.9", "1.4")
    recs, _ = _run(clip, [bad, S2, S3], _real_frames(clip))
    assert recs[0]["ok"] is False and recs[0]["evaluation"] is None
    assert recs[0]["parse_error"] == "validation_error:invalid_score:visual_evidence_score"
    assert recs[1]["ok"] and recs[2]["ok"]


def test_api_error_is_recorded_and_other_stages_still_run(clip):
    recs, sdk = _run(clip, [{"status": "incomplete", "text": "", "reason": "max_output_tokens"}, S2, S3],
                     _real_frames(clip))
    assert recs[0]["ok"] is False and recs[0]["error"].startswith("api_error:IncompleteResponse")
    assert recs[0]["usage"]["response_tokens"] == 200  # billed tokens still logged
    assert recs[0]["finish_reason"] == "max_output_tokens"
    assert len(sdk.calls) == 3


def test_finalize_json_keeps_the_last_row_per_key(tmp_path):
    p = tmp_path / "coc_eval_stage1_evidence.jsonl"
    rows = [{"row_key": "a", "ok": False}, {"row_key": "b", "ok": True}, {"row_key": "a", "ok": True}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = finalize_json(p)
    assert out == tmp_path / "coc_eval_stage1_evidence.json"
    assert json.loads(out.read_text()) == [{"row_key": "a", "ok": True}, {"row_key": "b", "ok": True}]


def test_stage_names_match_repo_files():
    assert {k: v["output"] for k, v in STAGES.items()} == {
        1: "coc_eval_stage1_evidence", 2: "coc_eval_stage2_behavior", 3: "coc_eval_stage3_causal"}
