import numpy as np
import pytest

from helpers import make_raw_clip
from tagdrive.coc import prompts as P
from tagdrive.coc.config import CocConfig
from tagdrive.coc.keyframes import Keyframe
from tagdrive.coc.openai_client import Image
from tagdrive.coc.vlm_input import (
    FrameGap,
    coc_messages,
    ego_speed_text,
    latest_frame_idx,
    meta_action_text,
    project_speed,
    select_frames,
    speed_rel_s,
)
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip
from tagdrive.schema import Tag

CFG = CocConfig()


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("vlm")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    return PreparedClip(convert_clip(raw, root / "processed", PrepConfig()))


# --- frames ----------------------------------------------------------------------------------------

def test_latest_frame_idx_rule():
    ft = np.array([0, 33_333, 66_667, 100_000])
    np.testing.assert_array_equal(latest_frame_idx(ft, [33_333, 50_000, 100_000]), [1, 1, 3])
    with pytest.raises(FrameGap, match="no frame"):
        latest_frame_idx(ft, [-1])
    with pytest.raises(FrameGap, match="after the last frame"):
        latest_frame_idx(ft, [100_001])
    with pytest.raises(FrameGap, match="ms old"):
        latest_frame_idx(np.array([0, 300_000]), [200_000], max_age_us=100_000)


def test_select_frames_gives_16_original_frames(clip):
    idx, t_us, files = select_frames(clip, CFG, 2_000_000)
    assert len(idx) == 16 and (t_us <= 2_000_000 + np.round(CFG.rel_s() * 1e6)).all()
    assert t_us[4] == 2_000_000  # frame 60 sits exactly on the keyframe
    assert files[4] == f"CAMERA/CAM_P_F/{clip.frame_name['CAM_P_F'][60]}"


# --- meta-action text (MetaActionLoader with add_ts_prefix) ----------------------------------------

TAGS = [
    Tag("c", "ego.long.gentle_deceleration", 0.0, 3.0, 1.0, "t"),
    Tag("c", "ego.long.gentle_acceleration", 3.0, 6.0, 1.0, "t"),
    Tag("c", "ego.lat.steer_left", 1.0, 4.0, 1.0, "t"),
]


def test_meta_action_text_matches_repo_format():
    text = meta_action_text(TAGS, 2.0, CFG.rel_s())
    lines = text.split("\n")
    assert lines[0] == "" and lines[1] == "Meta-actions by sampled timestamp (relative to event, unit: seconds):"
    assert len(lines) == 2 + 16
    assert lines[2] == "(t=-2.0s) longitudinal: Gentle Deceleration, lateral: Not Available, lane: Not Available"
    assert lines[2 + 6] == "(t=+1.0s) longitudinal: Gentle Acceleration, lateral: Not Available, lane: Not Available"
    assert lines[-1].startswith("(t=+5.5s) longitudinal: Not Available")  # 7.5 s: no tag


def test_lateral_meta_action_only_when_asked():
    # the repo leaves lateral out of the prompt (assignment commented out in MetaActionLoader)
    text = meta_action_text(TAGS, 2.0, CFG.rel_s(), feed_lateral=True)
    assert "(t=-1.0s) longitudinal: Gentle Deceleration, lateral: Steer Left, lane: Not Available" in text


# --- ego speed text (VectorLoader.convert_speed_to_text) -------------------------------------------

def test_speed_times_are_17_like_the_repo():
    rel = speed_rel_s(CFG)
    np.testing.assert_allclose(rel, np.r_[np.arange(-2.0, 0.01, 0.5), np.arange(0.5, 6.01, 0.5)])


def test_project_speed_right_is_positive():
    # facing east (heading 0): moving south is moving right
    lon, lat = project_speed(np.array([[10.0, -1.0]]), np.array([0.0]))
    assert lon[0] == pytest.approx(10.0) and lat[0] == pytest.approx(1.0)


def test_ego_speed_text_matches_repo_format(clip):
    text = ego_speed_text(clip, 2_000_000, CFG)
    lines = text.split("\n")
    assert lines[0] == "Ego speed time series (relative to event time t=0.0s):"
    assert lines[1].startswith("- Longitudinal (m/s): [(t=-2.0s, v_long=10.000 m/s), (t=-1.5s, v_long=10.000 m/s)")
    assert lines[1].count("v_long=") == 17 and "(t=0.0s, v_long=" in lines[1] and lines[1].endswith("(t=6.0s, v_long=10.000 m/s)]")
    assert lines[2].startswith("- Lateral (m/s): [(t=-2.0s, v_lat=") and lines[2].count("v_lat=") == 17
    assert lines[3] == "Positive lateral speed means rightward motion, negative means leftward motion."


# --- messages --------------------------------------------------------------------------------------

def test_coc_messages_order_and_content(clip):
    kf = Keyframe(2_000_000, [{"kind": "cut_in"}])
    msgs, frames = coc_messages(clip, kf, TAGS, CFG)
    assert [m["role"] for m in msgs] == ["system"] + ["user"] * 7
    assert msgs[0]["content"] == [P.coc.system]
    assert msgs[1]["content"] == [P.coc.images_prompt]
    imgs = msgs[2]["content"]
    assert len(imgs) == 16 and all(isinstance(i, Image) and i.detail == "high" for i in imgs)
    assert imgs[4].data == (clip.source / frames[4]["file"]).read_bytes()  # original JPG bytes
    assert msgs[3]["content"] == [P.coc.meta_action_prompt]
    assert msgs[4]["content"][0].startswith("\nMeta-actions by sampled timestamp")
    assert msgs[5]["content"] == [P.coc.ego_state_prompt]
    assert msgs[6]["content"][0].startswith("Ego speed time series")
    assert msgs[7]["content"] == [P.coc.output_prompts]
    assert [f["t_us"] for f in frames][4] == 2_000_000 and len(frames) == 16
