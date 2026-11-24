import json

import pytest
import yaml

from helpers import FakeOpenAI, make_raw_clip
from tagdrive.coc import prompts as P
from tagdrive.coc.config import CocConfig, Price
from tagdrive.coc.keyframes import Keyframe
from tagdrive.coc.label import label_keyframe, write_label
from tagdrive.coc.openai_client import IncompleteResponse, ResponsesClient
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip
from tagdrive.schema import Tag

CFG = CocConfig(feed_lateral_meta_action=True)
COC = "Decelerate to yield to the black SUV cutting in from the right lane."
GOOD = json.dumps({"ego_behavior_schema": {"effect_on_ego_behavior": COC}})
TAGS = [Tag("c", "ego.long.gentle_deceleration", 0.0, 3.0, 1.0, "t")]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("label")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    return PreparedClip(convert_clip(raw, root / "processed", PrepConfig()))


def _client(outputs):
    sdk = FakeOpenAI(outputs)
    return ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)}, reasoning_effort="medium"), sdk


KF = Keyframe(2_000_000, [{"kind": "cut_in", "track_id": 20}], clamped_from_us=901_849)


def test_label_record_has_the_coc_agent_keys(clip):
    client, sdk = _client([GOOD])
    rec = label_keyframe(client, clip, KF, TAGS, CFG)
    assert rec["event_start_frame"] == 20 and rec["event_start_timestamp"] == 2_000_000
    assert rec["coc_prompt_version"] == P.coc.PROMPT_VERSION
    assert rec["final_content"] == {"ego_behavior_schema": {"effect_on_ego_behavior": COC}}
    assert rec["model_usage"] == {"prompt_tokens": 1000, "response_tokens": 200, "reasoning_tokens": 150,
                                  "cached_input_tokens": 0, "cost_usd": pytest.approx(0.002)}
    x = rec["extra"]
    assert x["model"] == "gpt-6.1-terra-test" and x["requested_model"] == "gpt-6.1-terra"
    assert x["reasoning_effort"] == "medium" and x["response_id"] == "resp_1"
    assert x["keyframe_sources"] == KF.sources and x["clamped_from_us"] == 901_849
    assert x["feed_lateral_meta_action"] is True and len(x["frames"]) == 16
    assert len(sdk.calls) == 1


def test_prompt_log_keeps_text_and_replaces_images(clip):
    client, _ = _client([GOOD])
    rec = label_keyframe(client, clip, KF, TAGS, CFG)
    msgs = rec["prompt"]
    assert [m["m_type"] for m in msgs] == ["text", "text", "video", "text", "text", "text", "text", "text"]
    assert msgs[0] == {"role": "system", "m_type": "text", "content": P.coc.system}
    video = msgs[2]["content"]
    assert video.startswith("\n[VIDEO CONTENT PLACEHOLDER INFO]\n") and "base64" not in video
    assert video.count("[CAMERA/CAM_P_F/") == 16 and ", index=60, ts=2000000]" in video


def test_write_label_uses_the_repo_layout(clip, tmp_path):
    client, _ = _client([GOOD])
    rec = label_keyframe(client, clip, KF, TAGS, CFG)
    path = write_label(rec, tmp_path, "clipA")
    assert path == tmp_path / "clipA" / "cot_2000000.yaml"
    back = yaml.safe_load(path.read_text())
    assert back["final_content"]["ego_behavior_schema"]["effect_on_ego_behavior"] == COC
    assert list(back)[:4] == ["event_start_frame", "event_start_timestamp", "coc_prompt_version", "final_content"]


def test_api_failure_propagates_without_writing(clip):
    client, _ = _client([{"status": "incomplete", "text": "", "reason": "max_output_tokens"}])
    with pytest.raises(IncompleteResponse):
        label_keyframe(client, clip, KF, TAGS, CFG)
