import numpy as np
import pytest

from helpers import K, LIDAR_POS, forward_extrinsic, ground_scene, lidar_extrinsic, project, write_calib_dir, write_laz
from tagdrive.data.calib import CameraCalib, load_sensor_extrinsic
from tagdrive.data.lidar import estimate_ground_z, project_to_image, read_laz, to_vehicle


def _calib():
    return CameraCalib("CAM_P_F", K, np.zeros(5), forward_extrinsic(), (1920, 1536), 0.0)


def test_ground_height_found_despite_car_wall_and_low_outliers():
    assert estimate_ground_z(ground_scene(ground_z=-0.3)) == pytest.approx(-0.3, abs=0.03)


def test_ground_estimate_fails_without_points_near_ego():
    far = np.c_[np.full(100, 40.0), np.zeros(100), np.zeros(100)]
    with pytest.raises(ValueError):
        estimate_ground_z(far)


def test_laz_round_trip_and_sensor_to_vehicle(tmp_path):
    pts_vehicle = ground_scene(ground_z=0.0)[:500]
    write_laz(tmp_path / "1-0.laz", pts_vehicle - LIDAR_POS)
    back = to_vehicle(read_laz(tmp_path / "1-0.laz"), lidar_extrinsic())
    np.testing.assert_allclose(back, pts_vehicle, atol=0.002)


def test_projection_matches_opencv_and_drops_points_behind_or_outside():
    pts = np.array([[11.0, 0.0, 0.0], [11.0, 1.75, 0.0], [-5.0, 0.0, 0.0], [2.0, 30.0, 0.0]])
    uv, depth, keep = project_to_image(_calib(), pts)
    assert keep.tolist() == [True, True, False, False]
    np.testing.assert_allclose(uv, project(_calib(), pts[:2]), atol=1e-6)
    np.testing.assert_allclose(depth, [10.0, 10.0])


def test_lidar_extrinsic_follows_date(tmp_path):
    d = write_calib_dir(tmp_path / "Calibration_params")
    np.testing.assert_allclose(load_sensor_extrinsic(d, "2026-03-03"), lidar_extrinsic())
