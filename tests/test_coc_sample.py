import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from helpers import make_raw_clip
from tagdrive.coc.sample import ACTION_SPACE, build_c_sample, traj_actions, write_c_sample
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip

pytest.importorskip("alpamayo2_super")

T_HIST = np.arange(-15, 1) * 0.1
T_FUT = np.arange(1, 65) * 0.1


def _yaw_rot(yaw):
    return Rotation.from_euler("z", np.asarray(yaw)[:, None]).as_matrix()


def _traj(pos, yaw):
    """pos(t) -> (N, 3), yaw(t) -> (N,) for history and future times."""
    return (pos(T_HIST), _yaw_rot(yaw(T_HIST)), pos(T_FUT), _yaw_rot(yaw(T_FUT)))


def _xyz(x, y):
    return np.stack([x, y, np.zeros_like(x)], axis=1)


def test_straight_constant_speed_has_no_accel_or_curvature():
    a = traj_actions(*_traj(lambda t: _xyz(10.0 * t, 0 * t), lambda t: 0 * t))
    assert a.shape == (64, 2) and a.dtype == np.float32
    np.testing.assert_allclose(a[5:-5], 0.0, atol=0.05)


def test_constant_turn_gives_one_over_radius():
    r, v = 50.0, 10.0
    th = lambda t: v * t / r  # noqa: E731
    a = traj_actions(*_traj(lambda t: _xyz(r * np.sin(th(t)), r * (1 - np.cos(th(t)))), th))
    np.testing.assert_allclose(a[5:-5, 1], 1 / r, atol=2e-3)  # left turn: positive curvature
    np.testing.assert_allclose(a[5:-5, 0], 0.0, atol=0.05)


def test_constant_deceleration():
    acc, v0 = -1.0, 10.0
    a = traj_actions(*_traj(lambda t: _xyz(v0 * t + 0.5 * acc * t**2, 0 * t), lambda t: 0 * t))
    np.testing.assert_allclose(a[5:-5, 0], acc, atol=0.05)


def test_action_space_is_documented_unnormalized():
    assert ACTION_SPACE["normalized"] is False and ACTION_SPACE["dt"] == 0.1
    assert ACTION_SPACE["columns"] == ["accel_mps2", "curvature_1pm"]


# --- C sample on a synthetic clip -------------------------------------------------------------------

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("csample")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    return PreparedClip(convert_clip(raw, root / "processed", PrepConfig()))


LABEL = {
    "event_start_timestamp": 2_000_000, "coc_prompt_version": "coc_autolabeling_release",
    "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": "Keep lane at steady speed."}},
    "extra": {"requested_model": "gpt-6.1-terra", "model": "gpt-6.1-terra-x", "reasoning_effort": "medium",
              "keyframe_sources": [{"kind": "meta_action", "tag": "ego.long.maintain_speed"}],
              "clamped_from_us": None, "feed_lateral_meta_action": True},
}
EVALS = {1: {"ok": True, "evaluation": {"visual_evidence_score": 0.9, "scene_factor_hallucination_score": 0.1,
                                        "explanation": "x"}},
         2: {"ok": False, "evaluation": None}, 3: None}


def test_c_sample_contents(clip):
    arrays, meta = build_c_sample(clip, LABEL, EVALS, "out/c/cot_2000000.yaml")
    assert "image_frames" not in arrays
    assert arrays["ego_history_xyz"].shape == (16, 3) and arrays["ego_future_rot"].shape == (64, 3, 3)
    assert arrays["action"].shape == (64, 2) and arrays["image_frame_idx"].shape == (2, 4)
    np.testing.assert_allclose(arrays["action"][5:-5], 0.0, atol=0.05)  # synthetic clip drives straight at 10 m/s
    assert meta["t0_us"] == 2_000_000 and meta["clip_id"] == clip.meta["clip_id"]
    assert meta["cot"] == "Keep lane at steady speed."
    assert meta["camera_names"] == ["CAM_P_F", "CAM_P_L"] and len(meta["image_files"]) == 2
    assert meta["source_dir"] == str(clip.source)
    assert meta["validation"] == {"stage1": EVALS[1]["evaluation"], "stage2": None, "stage3": None}
    assert meta["keyframe"] == {"sources": LABEL["extra"]["keyframe_sources"], "clamped_from_us": None}
    assert meta["label"]["yaml_path"] == "out/c/cot_2000000.yaml" and meta["label"]["model"] == "gpt-6.1-terra-x"
    assert meta["action_space"] == ACTION_SPACE
    json.dumps(meta)  # plain JSON


def test_write_and_reload(clip, tmp_path):
    arrays, meta = build_c_sample(clip, LABEL, EVALS, "y.yaml")
    npz, js = write_c_sample(arrays, meta, tmp_path, "clipA")
    assert npz == tmp_path / "clipA" / "samples" / "2000000.npz" and js.with_suffix(".npz") == npz
    back = np.load(npz)
    assert set(back.files) == set(arrays)
    for k in arrays:
        np.testing.assert_array_equal(back[k], arrays[k])
    assert json.loads(js.read_text()) == meta


def test_current_keyframe_sources_override_the_label_ones(clip):
    from tagdrive.coc.keyframes import Keyframe

    kf = Keyframe(2_000_000, [{"kind": "meta_action", "tag": "a"}, {"kind": "meta_action", "tag": "b"}])
    _, meta = build_c_sample(clip, LABEL, EVALS, "y.yaml", keyframe=kf)
    assert meta["keyframe"] == {"sources": kf.sources, "clamped_from_us": None}
