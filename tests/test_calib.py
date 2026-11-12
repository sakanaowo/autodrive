import numpy as np
import pytest

from helpers import DIST_CAM_P_F, K, forward_extrinsic, project, write_calib_dir
from tagdrive.data.calib import CameraCalib, image_to_ground, load_camera_calib


def _calib(dist=np.zeros(5), ground_z=0.0):
    return CameraCalib("CAM_P_F", K, dist, forward_extrinsic(), (1920, 1536), ground_z)


GROUND_PTS = np.array([[11.0, 0.0, 0.0], [11.0, 1.75, 0.0], [25.0, -3.5, 0.0], [6.0, 2.0, 0.0]])


def test_pixel_of_ground_point_maps_back_to_same_point():
    calib = _calib()
    xy = image_to_ground(calib, project(calib, GROUND_PTS))
    np.testing.assert_allclose(xy, GROUND_PTS[:, :2], atol=0.01)


def test_ground_height_is_respected():
    calib = _calib(ground_z=-0.4)
    pts = GROUND_PTS.copy()
    pts[:, 2] = -0.4
    np.testing.assert_allclose(image_to_ground(calib, project(calib, pts)), pts[:, :2], atol=0.01)


def test_strong_lens_distortion_is_removed_before_projection():
    calib = _calib(dist=DIST_CAM_P_F)
    xy = image_to_ground(calib, project(calib, GROUND_PTS))
    np.testing.assert_allclose(xy, GROUND_PTS[:, :2], atol=0.05)


def test_pixel_above_horizon_gives_nan():
    calib = _calib()
    xy = image_to_ground(calib, np.array([[960.0, 300.0]]))
    assert np.isnan(xy).all()


@pytest.fixture
def calib_dir(tmp_path):
    return write_calib_dir(tmp_path / "Calibration_params")


def test_load_picks_intrinsics_and_period_valid_on_date(calib_dir):
    c = load_camera_calib(calib_dir, "CAM_P_F", "2026-03-03", ground_z=-0.3)
    np.testing.assert_allclose(c.K, K)
    np.testing.assert_allclose(c.dist, DIST_CAM_P_F)
    np.testing.assert_allclose(c.T_cam_from_vehicle, forward_extrinsic())
    assert c.image_size == (1920, 1536)
    assert c.ground_z == -0.3
    assert c.time_offset_s == pytest.approx(-0.03333)


def test_period_end_is_exclusive(calib_dir):
    c = load_camera_calib(calib_dir, "CAM_P_F", "2026-02-28", ground_z=0.0)
    np.testing.assert_allclose(c.T_cam_from_vehicle, forward_extrinsic())


def test_load_fails_when_no_period_covers_date(calib_dir):
    with pytest.raises(ValueError, match="2026-05-01"):
        load_camera_calib(calib_dir, "CAM_P_F", "2026-05-01", ground_z=0.0)


def test_load_rejects_non_pinhole_camera(calib_dir):
    with pytest.raises(ValueError, match="CAM_F_F"):
        load_camera_calib(calib_dir, "CAM_F_F", "2026-03-03", ground_z=0.0)


def test_calibration_period_bundles_the_valid_period(tmp_path):
    from tagdrive.data.calib import load_calibration_period

    cal = load_calibration_period(write_calib_dir(tmp_path / "cal"), "2026-03-03")
    assert cal["period_id"] == "new" and cal["valid_from"] == "2026-02-28"
    assert cal["extrinsics"]["CAM_P_F"] == forward_extrinsic().tolist()
    assert cal["intrinsics"]["CAM_P_F"]["image_width"] == 1920
    assert cal["sensor_offset_ms"] == {"CAM_P_F": -33.33}
    assert "vehicle -> camera" in cal["conventions"]["camera_extrinsics"]
