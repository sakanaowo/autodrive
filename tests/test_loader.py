import numpy as np
import pytest

from helpers import LIDAR_POS, ground_scene, write_calib_dir, write_jpg, write_laz
from tagdrive.data.loaders import image_folder

CLIP = "20260303_0900_VF6_01_1772503233_1772503971_1772503935_1772503955"


@pytest.fixture
def clip_dir(tmp_path):
    d = tmp_path / CLIP
    write_calib_dir(d / "Calibration_params")
    cam = d / "CAMERA" / "CAM_P_F"
    cam.mkdir(parents=True)
    for name in ("1772503935-032768700.jpg", "1772503935-064497778.jpg"):
        write_jpg(cam / name)
    (cam / "ffmpeg_input.txt").write_text("x\n")
    return d


def test_loader_builds_clip_from_folder_name_camera_and_calibration(clip_dir):
    clip = image_folder.load(clip_dir, camera="CAM_P_F", ground_z=-0.1)
    assert clip.clip_id == CLIP
    assert len(clip.front) == 2
    assert clip.calib.name == "CAM_P_F"
    assert clip.calib.ground_z == -0.1
    assert clip.ego is None


def test_loader_estimates_ground_from_lidar_when_not_given(clip_dir):
    lid = clip_dir / "LIDAR" / "LIDAR_TOP"
    lid.mkdir(parents=True)
    for i in range(3):
        write_laz(lid / f"177250393{5 + i}-099681854.laz", ground_scene(ground_z=-0.2, seed=i) - LIDAR_POS)
    clip = image_folder.load(clip_dir, camera="CAM_P_F")
    assert clip.calib.ground_z == pytest.approx(-0.2, abs=0.03)


def test_loader_rejects_folder_without_date_prefix(tmp_path):
    with pytest.raises(ValueError, match="YYYYMMDD"):
        image_folder.load(tmp_path / "no_date_here", camera="CAM_P_F", ground_z=0.0)


def test_loader_reads_ego_motion_from_nav_over_the_frames(clip_dir):
    from test_nav import write_nav

    nav = clip_dir / "OTHERS" / "NAV"
    nav.mkdir(parents=True)
    write_nav(nav / "1772503927-533456048.csv", start=1772503930.0, seconds=10.0)
    clip = image_folder.load(clip_dir, camera="CAM_P_F", ground_z=0.0)
    assert clip.ego is not None
    assert clip.ego.t[0] == 0.0
    assert clip.ego.t[-1] == pytest.approx(clip.front.timestamps()[-1], abs=0.1)
