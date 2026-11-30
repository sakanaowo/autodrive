import numpy as np
import pytest

from helpers import make_raw_clip
from tagdrive.coc.config import CocConfig
from tagdrive.coc.keyframes import (
    Keyframe,
    cut_in_keyframes,
    merge_keyframes,
    meta_action_keyframes,
    select_keyframes,
    window_us,
)
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip, ego_10hz
from tagdrive.schema import Tag
from tagdrive.taggers.meta_action import run_meta_action

LO, HI = 2_000_000, 3_967_000


def _select(clip, tags, cfg):
    """select_keyframes with the meta-actions step T2 computes for the clip."""
    return select_keyframes(clip, tags, cfg, run_meta_action(ego_10hz(clip, cfg.camera), clip.meta["clip_id"]))


def _clip(tmp_path, drop=None):
    raw = make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0, drop=drop)
    return PreparedClip(convert_clip(raw, tmp_path / "processed", PrepConfig()))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return _clip(tmp_path_factory.mktemp("kf"))


def _tag(name, start, end, **attrs):
    return Tag("c", name, start, end, 1.0, "test@0", attrs)


# --- window and ego --------------------------------------------------------------------------------

def test_window_needs_2s_before_and_6s_after(clip):
    lo, hi = window_us(clip, CocConfig())
    assert lo == 2_000_000
    assert hi == clip.frame_t["CAM_P_F"][-1] - 6_000_000  # last frame 9.967 s


def test_ego_10hz_on_camera_window(clip):
    ego = ego_10hz(clip, "CAM_P_F")
    assert ego.t[0] == 0.0 and np.allclose(np.diff(ego.t), 0.1)
    assert ego.t[-1] <= clip.frame_t["CAM_P_F"][-1] * 1e-6
    np.testing.assert_allclose(ego.heading, 0.0, atol=1e-3)  # driving east
    np.testing.assert_allclose(ego.speed, 10.0, atol=0.05)
    np.testing.assert_allclose(np.diff(ego.x), 1.0, atol=0.01)


# --- meta-action -----------------------------------------------------------------------------------

def test_meta_action_keyframes_follow_keyframe_auto_select():
    tags = [
        _tag("ego.long.gentle_deceleration", 0.0, 3.0),  # starts before lo -> outside window
        _tag("ego.long.gentle_acceleration", 3.0, 4.5),  # ok
        _tag("ego.lat.steer_left", 2.5, 3.2),  # 0.7 s < 1 s -> not a candidate at all
        _tag("ego.lat.go_straight", 2.2, 3.2),  # exactly 1.0 s -> ok
        _tag("ego.long.maintain_speed", 4.5, 9.9),  # starts after hi -> outside window
        _tag("cut_in", 2.5, 6.0),  # not a meta-action
    ]
    kfs = meta_action_keyframes(tags, LO, HI)
    got = {(k.t_us, k.sources[0]["tag"], k.status) for k in kfs}
    assert got == {
        (0, "ego.long.gentle_deceleration", "outside_window"),
        (3_000_000, "ego.long.gentle_acceleration", "ok"),
        (2_200_000, "ego.lat.go_straight", "ok"),
        (4_500_000, "ego.long.maintain_speed", "outside_window"),
    }
    src = next(k for k in kfs if k.t_us == 3_000_000).sources[0]
    assert src == {"kind": "meta_action", "tag": "ego.long.gentle_acceleration", "start_s": 3.0, "end_s": 4.5}


# --- cut-in ----------------------------------------------------------------------------------------

def test_cut_in_before_window_is_moved_to_lo():
    t = _tag("cut_in", 0.9018, 8.77, track_id=20, cls="car", side="right", enter_s=6.30, start_observed=False)
    (k,) = cut_in_keyframes([t], LO, HI, front_t0_us=0)
    assert (k.t_us, k.clamped_from_us, k.status) == (LO, 901_800, "ok")
    s = k.sources[0]
    assert s["kind"] == "cut_in" and s["track_id"] == 20 and s["enter_s"] == 6.30 and s["start_observed"] is False


def test_cut_in_inside_and_after_window():
    a, b = cut_in_keyframes([_tag("cut_in", 3.0, 5.0), _tag("cut_in", 5.0, 7.0)], LO, HI, front_t0_us=0)
    assert (a.t_us, a.clamped_from_us, a.status) == (3_000_000, None, "ok")
    assert b.status == "outside_window"


def test_cut_in_times_are_shifted_to_the_clip_time_base():
    # CutInTagger counts from the first CAM_P_F frame; the prepared clip from the earliest camera frame
    (k,) = cut_in_keyframes([_tag("cut_in", 3.0, 5.0)], LO, HI, front_t0_us=12_000)
    assert k.t_us == 3_012_000


# --- merge -----------------------------------------------------------------------------------------

def test_merge_keyframes_closer_than_tolerance():
    a = Keyframe(2_000_000, [{"kind": "cut_in"}], clamped_from_us=900_000)
    b = Keyframe(2_030_000, [{"kind": "meta_action"}])
    c = Keyframe(2_180_000, [{"kind": "meta_action"}])
    out = merge_keyframes([c, b, a], tol_us=50_000)
    assert [k.t_us for k in out] == [2_000_000, 2_180_000]
    assert [s["kind"] for s in out[0].sources] == ["cut_in", "meta_action"]
    assert out[0].clamped_from_us == 900_000


def test_merge_does_not_join_skipped_keyframes_into_ok_ones():
    ok = Keyframe(2_000_000, [{"kind": "cut_in"}])
    skipped = Keyframe(2_010_000, [{"kind": "meta_action"}], status="outside_window")
    out = merge_keyframes([ok, skipped], tol_us=50_000)
    assert [(k.t_us, k.status) for k in out] == [(2_000_000, "ok"), (2_010_000, "outside_window")]


# --- select_keyframes (synthetic clip, constant speed -> no meta-action change inside the window) ---

def test_select_keyframes_on_clip(clip):
    sel = _select(clip, [_tag("cut_in", 0.9, 8.0, track_id=1)], CocConfig())
    ok = [k for k in sel.keyframes if k.status == "ok"]
    assert [(k.t_us, k.sources[0]["kind"]) for k in ok] == [(2_000_000, "cut_in")]
    assert sel.meta_tags and all(g.tag.startswith("ego.") for g in sel.meta_tags)
    assert (sel.lo_us, sel.hi_us) == window_us(clip, CocConfig())


def test_single_dropped_front_frame_is_fine(tmp_path):
    clip = _clip(tmp_path, drop={"CAM_P_F": {75}})  # 2.5 s, inside the 8 s window of keyframe 2.0
    (k,) = [k for k in _select(clip, [_tag("cut_in", 2.0, 5.0)], CocConfig()).keyframes
            if k.sources[0]["kind"] == "cut_in"]
    assert k.status == "ok"


def test_long_front_gap_rejects_the_keyframe(tmp_path):
    clip = _clip(tmp_path, drop={"CAM_P_F": set(range(30, 46))})  # nothing between 0.967 s and 1.533 s
    (k,) = [k for k in _select(clip, [_tag("cut_in", 2.5, 5.0)], CocConfig()).keyframes
            if k.sources[0]["kind"] == "cut_in"]
    assert k.status.startswith("frames:") and "CAM_P_F" in k.status


def test_invalid_b_sample_rejects_the_keyframe(tmp_path):
    clip = _clip(tmp_path, drop={"CAM_P_L": {57}})  # 1.9 s: inside the 4-image window of t0 = 2.0 s
    (k,) = [k for k in _select(clip, [_tag("cut_in", 2.0, 5.0)], CocConfig()).keyframes
            if k.sources[0]["kind"] == "cut_in"]
    assert k.status.startswith("invalid_sample:")


def test_default_merge_is_half_a_second_from_the_earliest():
    # 03/03: gentle_acceleration 6.55 s and go_straight 6.70 s gave the same CoC sentence (2026-11-19)
    assert CocConfig().merge_keyframes_s == 0.5
    kfs = [Keyframe(6_550_000, [{"tag": "ego.long.gentle_acceleration"}]), Keyframe(6_700_000, [{"tag": "ego.lat.go_straight"}]),
           Keyframe(7_000_000, [{"tag": "x"}]), Keyframe(10_500_000, [{"tag": "y"}])]
    out = merge_keyframes(kfs, tol_us=500_000)
    # a keyframe joins a group when it starts < 0.5 s after the group's first (kept) keyframe
    assert [k.t_us for k in out] == [6_550_000, 10_500_000]
    assert [x["tag"] for x in out[0].sources] == ["ego.long.gentle_acceleration", "ego.lat.go_straight", "x"]


def test_select_keyframes_uses_the_config_tolerance(clip):
    tags = [_tag("cut_in", 2.5, 6.0), _tag("cut_in", 2.8, 6.0)]
    merged = _select(clip, tags, CocConfig())
    apart = _select(clip, tags, CocConfig(merge_keyframes_s=0.1))
    assert [k.t_us for k in merged.keyframes if k.ok and k.sources[0]["kind"] == "cut_in"] == [2_500_000]
    assert [k.t_us for k in apart.keyframes if k.ok and k.sources[0]["kind"] == "cut_in"] == [2_500_000, 2_800_000]
