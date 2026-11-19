import cv2
import numpy as np
import pytest

from tagdrive.data import EgoMotion, FrameSource


def _write_jpg(path, value):
    cv2.imwrite(str(path), np.full((8, 8, 3), value, np.uint8))


@pytest.fixture
def image_dir(tmp_path):
    d = tmp_path / "CAM_P_F"
    d.mkdir()
    # shuffled on purpose; "99-..." sorts after "100-..." as a string
    _write_jpg(d / "100-500000000.jpg", 30)
    _write_jpg(d / "99-900000000.jpg", 10)
    _write_jpg(d / "100-033333333.jpg", 20)
    (d / "ffmpeg_input.txt").write_text("file '/somewhere/else.jpg'\n")
    return d


def test_image_folder_frames_sorted_by_timestamp_and_relative_to_first(image_dir):
    src = FrameSource(image_dir)
    np.testing.assert_allclose(src.timestamps(), [0.0, 0.133333333, 0.6], atol=1e-9)
    assert src.t0_epoch == pytest.approx(99.9)


def test_image_folder_ignores_files_not_matching_pattern(image_dir):
    assert len(FrameSource(image_dir)) == 3


def test_image_folder_iterates_frames_in_time_order(image_dir):
    frames = list(FrameSource(image_dir))
    assert [round(t, 3) for t, _ in frames] == [0.0, 0.133, 0.6]
    assert [int(img[0, 0, 0]) for _, img in frames] == [10, 20, 30]


def test_video_file_timestamps_follow_fps(tmp_path):
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (16, 16))
    for i in range(10):
        w.write(np.full((16, 16, 3), i * 20, np.uint8))
    w.release()
    src = FrameSource(path)
    assert src.t0_epoch is None
    np.testing.assert_allclose(src.timestamps(), np.arange(10) / 25)
    assert sum(1 for _ in src) == 10


def test_ego_motion_rejects_arrays_of_different_length():
    t = np.arange(5) * 0.1
    with pytest.raises(ValueError):
        EgoMotion(t=t, x=t, y=t, heading=t, speed=t[:4])


def test_nearest_returns_frame_closest_in_time(image_dir):
    t, img = FrameSource(image_dir).nearest(0.5)
    assert t == pytest.approx(0.6)
    assert int(img[0, 0, 0]) == 30
