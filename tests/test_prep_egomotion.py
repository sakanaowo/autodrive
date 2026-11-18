import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from helpers import NAV_T_ORIGIN_NS, T_VEHICLE_NAV, write_nav
from tagdrive.prep.egomotion import (
    apply_mount,
    geodetic_to_enu,
    interpolate,
    load_nav_egomotion,
    nav_attitude,
)

ORIGIN = (21.0, 105.8, -19.0)

EAST, NORTH, UP = np.eye(3)


# geodetic_to_enu


def test_origin_maps_to_zero():
    np.testing.assert_allclose(geodetic_to_enu([21.0], [105.8], [-19.0], ORIGIN), [[0, 0, 0]], atol=1e-6)


def test_small_offsets_map_to_metres():
    enu = geodetic_to_enu([21.001, 21.0, 21.0], [105.8, 105.801, 105.8], [-19.0, -19.0, -9.0], ORIGIN)
    assert enu[0, 1] == pytest.approx(110.7, abs=0.3) and abs(enu[0, 0]) < 1e-3  # 0.001 deg north
    assert enu[1, 0] == pytest.approx(103.9, abs=0.3) and abs(enu[1, 1]) < 1e-2  # 0.001 deg east
    assert enu[2, 2] == pytest.approx(10.0, abs=1e-3)


# nav_attitude: heading = compass deg (0 north, clockwise), pitch > 0 nose up, roll > 0 right side down


def _forward(rot):
    return rot.apply([0.0, 1.0, 0.0])  # NAV forward axis


def test_heading_zero_points_north_and_ninety_points_east():
    np.testing.assert_allclose(_forward(nav_attitude(0.0, 0.0, 0.0)), NORTH, atol=1e-12)
    np.testing.assert_allclose(_forward(nav_attitude(90.0, 0.0, 0.0)), EAST, atol=1e-12)


def test_heading_wraps_without_jump():
    a, b = _forward(nav_attitude(359.0, 0, 0)), _forward(nav_attitude(1.0, 0, 0))
    assert np.degrees(np.arccos(a @ b)) == pytest.approx(2.0, abs=1e-6)


def test_positive_pitch_raises_the_nose():
    assert _forward(nav_attitude(0.0, 5.0, 0.0))[2] == pytest.approx(np.sin(np.radians(5.0)))


def test_positive_roll_lowers_the_right_side():
    right = nav_attitude(0.0, 0.0, 5.0).apply([1.0, 0.0, 0.0])
    assert right[2] == pytest.approx(-np.sin(np.radians(5.0)))


def test_attitude_is_vectorised():
    assert len(nav_attitude(np.zeros(4), np.zeros(4), np.zeros(4))) == 4


# apply_mount


def test_vehicle_pose_from_nav_pose():
    nav_xyz = np.array([[10.0, 20.0, 1.0]])
    xyz, rot = apply_mount(nav_xyz, nav_attitude([90.0], [0.0], [0.0]), T_VEHICLE_NAV)
    np.testing.assert_allclose(xyz, [[10.0, 20.0, 1.0 - 0.579]], atol=1e-12)
    np.testing.assert_allclose(rot.apply([1.0, 0.0, 0.0]), [EAST], atol=1e-12)  # vehicle x = forward
    np.testing.assert_allclose(rot.apply([0.0, 1.0, 0.0]), [NORTH], atol=1e-12)  # vehicle y = left


# interpolate


def test_interpolate_position_cubic_spline_like_physical_ai_av():
    t = np.arange(5) * 1_000_000
    xyz = np.c_[(t / 1e6) ** 2, np.zeros(5), np.zeros(5)]  # constant acceleration: x = t^2
    q_xyz, _ = interpolate(t, xyz, Rotation.identity(5), np.array([500_000, 2_500_000]))
    np.testing.assert_allclose(q_xyz[:, 0], [0.25, 6.25], atol=1e-9)  # linear would give 0.5, 6.5


def test_interpolate_two_points_linear_and_rotation_slerp():
    t = np.array([0, 1_000_000])
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    rot = Rotation.from_euler("z", [[0.0], [90.0]], degrees=True)
    q_xyz, q_rot = interpolate(t, xyz, rot, np.array([500_000]))
    np.testing.assert_allclose(q_xyz, [[5.0, 0.0, 0.0]])
    assert q_rot.as_euler("zyx", degrees=True)[0, 0] == pytest.approx(45.0)


def test_interpolate_outside_range_raises():
    t = np.array([0, 1_000_000])
    with pytest.raises(ValueError, match="outside"):
        interpolate(t, np.zeros((2, 3)), Rotation.identity(2), np.array([1_000_001]))


# load_nav_egomotion

T_ORIGIN_NS = NAV_T_ORIGIN_NS


def test_egomotion_schema_and_time_base(tmp_path):
    ego, info = load_nav_egomotion(write_nav(tmp_path / "nav.csv", latency_s=0.0), T_VEHICLE_NAV, T_ORIGIN_NS)
    assert list(ego.columns) == [
        "t_us", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "pos_std", "heading_std"
    ]
    assert ego["t_us"].dtype == np.int64
    assert ego["t_us"].iloc[0] == pytest.approx(-2_000_000, abs=1) and ego["t_us"].is_monotonic_increasing
    origin = info["local_origin"]
    assert origin["lat"] == pytest.approx(21.0) and origin["alt"] == pytest.approx(-19.0)
    assert ego["pos_std"].iloc[0] == pytest.approx(0.03)  # worse of lat/lon


def test_time_comes_from_gps_time_aligned_to_host_clock(tmp_path):
    nav = write_nav(tmp_path / "nav.csv", latency_s=0.028, jitter_s=0.010)
    ego, info = load_nav_egomotion(nav, T_VEHICLE_NAV, T_ORIGIN_NS)
    dt = np.diff(ego["t_us"])
    assert dt.min() >= 9_999 and dt.max() <= 10_001  # host jitter removed
    assert info["nav_clock_offset_s"] == pytest.approx(-18.0 + 0.028, abs=1e-3)
    assert ego["t_us"].iloc[0] == pytest.approx(-2_000_000 + 28_000, abs=1_000)  # host-clock alignment kept


def test_driving_east_moves_along_x_with_vehicle_axis_on_velocity(tmp_path):
    nav = write_nav(tmp_path / "nav.csv", heading_deg=90.0, jitter_s=0.010)
    ego, _ = load_nav_egomotion(nav, T_VEHICLE_NAV, T_ORIGIN_NS)
    speed = np.hypot(np.diff(ego["x"]), np.diff(ego["y"])) / (np.diff(ego["t_us"]) * 1e-6)
    np.testing.assert_allclose(speed, 10.0, rtol=2e-3)
    fwd = Rotation.from_quat(ego[["qx", "qy", "qz", "qw"]].to_numpy()).apply([1.0, 0.0, 0.0])
    np.testing.assert_allclose(fwd, np.tile(EAST, (len(ego), 1)), atol=1e-9)
    np.testing.assert_allclose(ego["z"], -0.579, atol=1e-3)


def test_unsorted_rows_are_sorted(tmp_path):
    p = write_nav(tmp_path / "nav.csv")
    df = pd.read_csv(p, dtype={"Timestamp": str})
    df.iloc[::-1].to_csv(p, index=False)
    ego, _ = load_nav_egomotion(p, T_VEHICLE_NAV, T_ORIGIN_NS)
    assert ego["t_us"].is_monotonic_increasing
