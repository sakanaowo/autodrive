import cv2
import numpy as np
import pytest

from helpers import frame_level
from tagdrive.server.catalog import Catalog, NotFound
from tagdrive.server.images import frame_jpeg


@pytest.fixture(scope="module")
def ws(ui_ws):
    return {**ui_ws, "cat": Catalog(ui_ws["cfg"])}


def _decode(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def test_original_bytes_without_width(ws):
    b = frame_jpeg(ws["cat"], ws["clip_id"], "CAM_P_F", 7)
    img = _decode(b)
    assert img.shape == (48, 64, 3)
    assert abs(int(img.mean()) - frame_level(7)) <= 2


def test_downscaled_keeps_aspect(ws):
    img = _decode(frame_jpeg(ws["cat"], ws["clip_id"], "CAM_P_F", 7, w=32))
    assert img.shape == (24, 32, 3)


def test_no_upscale(ws):
    assert _decode(frame_jpeg(ws["cat"], ws["clip_id"], "CAM_P_F", 7, w=640)).shape == (48, 64, 3)


@pytest.mark.parametrize("camera,idx", [("CAM_P_X", 0), ("CAM_P_F", 300), ("CAM_P_F", -1)])
def test_unknown_camera_or_index(ws, camera, idx):
    with pytest.raises(NotFound):
        frame_jpeg(ws["cat"], ws["clip_id"], camera, idx)


def test_bad_width(ws):
    with pytest.raises(ValueError):
        frame_jpeg(ws["cat"], ws["clip_id"], "CAM_P_F", 0, w=0)
