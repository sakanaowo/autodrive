import json

import cv2
import numpy as np
import pytest

from tagdrive.data.calib import CameraCalib, image_to_ground, load_camera_calib

K = np.array([[1842.5, 0.0, 953.8], [0.0, 1842.3, 780.7], [0.0, 0.0, 1.0]])
DIST_CAM_P_F = np.array([-0.494617, 0.254457, -0.002633, -0.001096, -0.078763])
CENTER = np.array([1.0, 0.0, 1.8])  # vehicle frame: x forward, y left, z up


def _forward_extrinsic(center=CENTER):
    """vehicle -> camera for a camera looking along +x (OpenCV camera axes)."""
    R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ center
    return T


def _calib(dist=np.zeros(5), ground_z=0.0):
    return CameraCalib("CAM_P_F", K, dist, _forward_extrinsic(), (1920, 1536), ground_z)


def _project(calib, pts_vehicle):
    T = calib.T_cam_from_vehicle
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    uv, _ = cv2.projectPoints(pts_vehicle.astype(np.float64), rvec, T[:3, 3], calib.K, calib.dist)
    return uv.reshape(-1, 2)


GROUND_PTS = np.array([[11.0, 0.0, 0.0], [11.0, 1.75, 0.0], [25.0, -3.5, 0.0], [6.0, 2.0, 0.0]])


def test_pixel_of_ground_point_maps_back_to_same_point():
    calib = _calib()
    xy = image_to_ground(calib, _project(calib, GROUND_PTS))
    np.testing.assert_allclose(xy, GROUND_PTS[:, :2], atol=0.01)


def test_ground_height_is_respected():
    calib = _calib(ground_z=-0.4)
    pts = GROUND_PTS.copy()
    pts[:, 2] = -0.4
    np.testing.assert_allclose(image_to_ground(calib, _project(calib, pts)), pts[:, :2], atol=0.01)


def test_strong_lens_distortion_is_removed_before_projection():
    calib = _calib(dist=DIST_CAM_P_F)
    xy = image_to_ground(calib, _project(calib, GROUND_PTS))
    np.testing.assert_allclose(xy, GROUND_PTS[:, :2], atol=0.05)


def test_pixel_above_horizon_gives_nan():
    calib = _calib()
    xy = image_to_ground(calib, np.array([[960.0, 300.0]]))
    assert np.isnan(xy).all()


@pytest.fixture
def calib_dir(tmp_path):
    intr = {
        "CAM_P_F": {
            "image_height": 1536,
            "image_width": 1920,
            "camera_matrix": K.tolist(),
            "distortion_coefficients": DIST_CAM_P_F.tolist(),
        }
    }
    other = (np.eye(4) * 2).tolist()
    extr = {
        "vehicle": "VF6_01",
        "date_format": "YYYY-MM-DD",
        "interval": "[valid_from, valid_to)",
        "sensor_offset": {"CAM_P_F": -33.33},
        "periods": [
            {"id": "old", "valid_from": "2026-01-01", "valid_to": "2026-02-28",
             "extrinsics": {"CAM_P_F": other}},
            {"id": "new", "valid_from": "2026-02-28", "valid_to": "2026-03-20",
             "extrinsics": {"CAM_P_F": _forward_extrinsic().tolist()}},
        ],
    }
    (tmp_path / "VF6_01_Intrinsics.json").write_text(json.dumps(intr))
    (tmp_path / "VF6_01_Extrinsics_By_Dates.json").write_text(json.dumps(extr))
    return tmp_path


def test_load_picks_intrinsics_and_period_valid_on_date(calib_dir):
    c = load_camera_calib(calib_dir, "CAM_P_F", "2026-03-03", ground_z=-0.3)
    np.testing.assert_allclose(c.K, K)
    np.testing.assert_allclose(c.dist, DIST_CAM_P_F)
    np.testing.assert_allclose(c.T_cam_from_vehicle, _forward_extrinsic())
    assert c.image_size == (1920, 1536)
    assert c.ground_z == -0.3
    assert c.time_offset_s == pytest.approx(-0.03333)


def test_period_end_is_exclusive(calib_dir):
    c = load_camera_calib(calib_dir, "CAM_P_F", "2026-02-28", ground_z=0.0)
    np.testing.assert_allclose(c.T_cam_from_vehicle, _forward_extrinsic())


def test_load_fails_when_no_period_covers_date(calib_dir):
    with pytest.raises(ValueError, match="2026-05-01"):
        load_camera_calib(calib_dir, "CAM_P_F", "2026-05-01", ground_z=0.0)


def test_load_rejects_non_pinhole_camera(calib_dir):
    with pytest.raises(ValueError, match="CAM_F_F"):
        load_camera_calib(calib_dir, "CAM_F_F", "2026-03-03", ground_z=0.0)
