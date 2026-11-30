import json
import shutil

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from helpers import frame_level, make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import InvalidSample, PreparedClip, load_sample, to_t0_frame, valid_t0s

SHORT = dict(num_history_steps=16, num_future_steps=20, time_step=0.1, num_frames=4)  # 2 s future


# to_t0_frame


def test_t0_pose_becomes_origin_and_identity():
    xyz = np.array([[5.0, 5.0, 1.0], [6.0, 5.0, 1.0], [7.0, 5.0, 1.0]])
    rot = Rotation.from_euler("z", [[90.0]] * 3, degrees=True)
    loc_xyz, loc_rot = to_t0_frame(xyz, rot, i0=1)
    np.testing.assert_allclose(loc_xyz[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(loc_rot[1], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(loc_xyz[2], [0.0, -1.0, 0.0], atol=1e-12)  # world +x is the right side


def test_constant_turn_matches_circle():
    r, w = 20.0, np.radians(10.0)  # left turn, 10 deg/s
    t = np.arange(0, 3.01, 0.1)
    yaw = w * t
    xyz = np.c_[r * np.sin(yaw), r * (1 - np.cos(yaw)), np.zeros_like(t)]
    rot = Rotation.from_euler("z", yaw[:, None])
    loc_xyz, loc_rot = to_t0_frame(xyz, rot, i0=10)
    dy = yaw[-1] - yaw[10]
    np.testing.assert_allclose(loc_xyz[-1], [r * np.sin(dy), r * (1 - np.cos(dy)), 0.0], atol=1e-9)
    assert Rotation.from_matrix(loc_rot[-1]).as_euler("zyx")[0] == pytest.approx(dy)


# loader on a converted synthetic clip (driving east at 10 m/s)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("prep")
    raw = make_raw_clip(root / "raw", drop={"CAM_P_L": {45}})
    return convert_clip(raw, root / "processed", PrepConfig())


def test_sample_shapes_and_keys(clip):
    s = load_sample(clip, 2_000_000, cameras=["CAM_P_F", "CAM_P_L"], **SHORT)
    assert s["image_frames"].shape == (2, 4, 3, 48, 64) and s["image_frames"].dtype == np.uint8
    assert s["camera_names"] == ["CAM_P_F", "CAM_P_L"]
    assert s["ego_history_xyz"].shape == (16, 3) and s["ego_history_rot"].shape == (16, 3, 3)
    assert s["ego_future_xyz"].shape == (20, 3) and s["ego_future_rot"].shape == (20, 3, 3)
    assert s["relative_timestamps"].shape == (2, 4) and s["absolute_timestamps"].shape == (2, 4)
    assert s["relative_timestamps"].dtype == np.float32
    assert s["camera_tmin"] == s["absolute_timestamps"].min()
    np.testing.assert_allclose(s["ego_history_tvals"], np.arange(-15, 1) * 0.1, atol=1e-6)
    np.testing.assert_allclose(s["ego_future_tvals"], np.arange(1, 21) * 0.1, atol=1e-6)
    assert s["ego_t0_frame_idx"] == 3
    assert s["ego_t0_relative"] == pytest.approx((2_000_000 - s["camera_tmin"]) * 1e-6)
    assert s["t0_us"] == 2_000_000 and s["clip_id"] == clip.name


def test_trajectory_in_t0_frame(clip):
    s = load_sample(clip, 2_000_000, cameras=["CAM_P_F"], **SHORT)
    np.testing.assert_allclose(s["ego_history_xyz"][-1], 0.0, atol=1e-6)
    np.testing.assert_allclose(s["ego_history_rot"][-1], np.eye(3), atol=1e-6)
    steps = np.arange(1, 21) * 0.1
    np.testing.assert_allclose(s["ego_future_xyz"][:, 0], 10.0 * steps, rtol=3e-3)  # forward
    np.testing.assert_allclose(s["ego_future_xyz"][:, 1:], 0.0, atol=0.02)
    np.testing.assert_allclose(s["ego_history_xyz"][0, 0], -1.5 * 10.0, rtol=3e-3)


def test_images_are_the_latest_frames_at_or_before_requested_times(clip):
    # requested 1.725 ... 2.025 s; frames every 1/30 s, so frame 51 sits at 1.700 s and frame 52 at 1.733 s:
    # the nearest frame would be 52 (in the future of the request), physical_ai_av takes 51
    t0 = 2_025_000
    s = load_sample(clip, t0, cameras=["CAM_P_F"], **SHORT)
    expected_idx = [51, 54, 57, 60]
    np.testing.assert_array_equal(s["absolute_timestamps"][0], [round(i * 1e6 / 30) for i in expected_idx])
    assert (s["absolute_timestamps"][0] <= t0 + 100_000 * np.arange(-3, 1)).all()
    np.testing.assert_allclose(s["relative_timestamps"][0], [0.0, 0.1, 0.2, 0.3], atol=1e-4)  # s from camera_tmin
    levels = s["image_frames"][0].mean(axis=(1, 2, 3))
    np.testing.assert_allclose(levels, [frame_level(i) for i in expected_idx], atol=1.5)


def test_whole_tree_can_move(clip, tmp_path):
    """source_dir is relative: a copy of raw + processed elsewhere still reads the JPGs."""
    shutil.copytree(clip.parent.parent, tmp_path / "copy")
    pc = PreparedClip(tmp_path / "copy" / "processed" / clip.name)
    assert pc.source == tmp_path / "copy" / "raw" / clip.name
    assert pc.read_image("CAM_P_F", 0).shape == (48, 64, 3)


def test_moved_raw_clip_gives_a_clear_error(clip, tmp_path):
    moved = tmp_path / clip.name
    shutil.copytree(clip, moved)
    meta = json.loads((moved / "meta.json").read_text())
    meta["source_dir"] = str(tmp_path / "gone")
    (moved / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(FileNotFoundError, match="source_dir"):
        load_sample(moved, 2_000_000, cameras=["CAM_P_F"], **SHORT)


def test_window_limits(clip):
    with pytest.raises(InvalidSample, match="camera"):
        load_sample(clip, 200_000, cameras=["CAM_P_F"], **SHORT)  # first image before the first frame
    with pytest.raises(InvalidSample, match="egomotion"):
        load_sample(clip, 2_000_000, cameras=["CAM_P_F"])  # 6.4 s future > NAV end (6 s)


def test_camera_gap_only_rejects_the_affected_camera_and_image_window(clip):
    t_gap = 1_500_000  # frame 45 of CAM_P_L dropped
    with pytest.raises(InvalidSample, match="camera_gap"):
        load_sample(clip, t_gap + 100_000, cameras=["CAM_P_L"], **SHORT)
    load_sample(clip, t_gap + 100_000, cameras=["CAM_P_F"], **SHORT)
    load_sample(clip, t_gap - 400_000, cameras=["CAM_P_L"], **SHORT)  # gap lies after t0: images unaffected


def test_nav_interval_rejects_the_whole_trajectory_window(clip, tmp_path):
    bad = tmp_path / clip.name
    shutil.copytree(clip, bad)
    q = json.loads((bad / "quality.json").read_text())
    q["intervals"].append({"kind": "nav_poor", "start_us": 3_500_000, "end_us": 3_600_000})
    (bad / "quality.json").write_text(json.dumps(q))
    with pytest.raises(InvalidSample, match="nav_poor"):
        load_sample(bad, 2_000_000, cameras=["CAM_P_F"], **SHORT)  # inside the 2 s future


def test_valid_t0s_agree_with_load_sample(clip):
    pc = PreparedClip(clip)
    t0s = pc.valid_t0s(cameras=["CAM_P_L"], **SHORT)
    assert len(t0s) > 0
    for t0 in range(0, 3_000_001, 100_000):
        ok = t0 in set(t0s.tolist())
        try:
            pc.sample(t0, cameras=["CAM_P_L"], **SHORT)
            assert ok, t0
        except InvalidSample:
            assert not ok, t0


def test_default_cameras_are_all(clip):
    s = load_sample(clip, 2_000_000, **SHORT)
    assert s["camera_names"] == ["CAM_P_F", "CAM_P_L"]
    assert len(valid_t0s(clip, **SHORT)) > 0


def test_image_index_and_files_point_to_the_loaded_frames(clip):
    t0 = 2_025_000
    s = load_sample(clip, t0, cameras=["CAM_P_F", "CAM_P_L"], **SHORT)
    assert s["image_frame_idx"].shape == (2, 4) and s["image_frame_idx"].dtype == np.int64
    np.testing.assert_array_equal(s["image_frame_idx"][0], [51, 54, 57, 60])
    pc = PreparedClip(clip)
    for c, cam in enumerate(s["camera_names"]):
        for k in range(4):
            rel = s["image_files"][c][k]
            assert rel == f"CAMERA/{cam}/{pc.frame_name[cam][s['image_frame_idx'][c, k]]}"
            assert (pc.source / rel).is_file()
    np.testing.assert_array_equal(s["image_frames"][0, 3], pc.read_image("CAM_P_F", 60).transpose(2, 0, 1))


def test_without_images_skips_pixels_only(clip):
    full = load_sample(clip, 2_000_000, cameras=["CAM_P_F"], **SHORT)
    lite = load_sample(clip, 2_000_000, cameras=["CAM_P_F"], with_images=False, **SHORT)
    assert "image_frames" not in lite
    assert set(full) - set(lite) == {"image_frames"}
    for k, v in lite.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(v, full[k])
        else:
            assert v == full[k], k


def test_without_images_does_not_read_jpgs(clip, monkeypatch):
    pc = PreparedClip(clip)
    monkeypatch.setattr(pc, "read_image", lambda *a: pytest.fail("read_image called"))
    pc.sample(2_000_000, cameras=["CAM_P_F"], with_images=False, **SHORT)
