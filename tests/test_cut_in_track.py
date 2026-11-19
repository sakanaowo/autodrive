from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from helpers import K, forward_extrinsic, project, write_jpg
from tagdrive.data import Clip, FrameSource
from tagdrive.data.calib import CameraCalib
from tagdrive.taggers.cut_in import CutInConfig, CutInTagger
from tagdrive.viz import plot_lateral

CALIB = CameraCalib("CAM_P_F", K, np.zeros(5), forward_extrinsic(), (1920, 1536), 0.0)
FPS = 30.0
HALF_CAR = 0.95


def ground_box(x, y):
    """Pixel box whose bottom corners are the ground points (x, y +/- HALF_CAR)."""
    (ul, vl), (ur, vr) = project(CALIB, [[x, y + HALF_CAR, 0.0], [x, y - HALF_CAR, 0.0]])
    v = (vl + vr) / 2
    return [ul, v - 300, ur, v]


class FakeYolo:
    """Stands in for ultralytics.YOLO: replays one track of a car cutting in from the right."""

    names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, n):
        t = np.arange(n) / FPS
        self.ys = np.interp(t, [0, 1, 3, 5], [-4, -4, 0, 0])
        self.i = 0
        self.calls = []

    def track(self, img, **kw):
        self.calls.append(kw)
        box = ground_box(15.0, self.ys[self.i])
        self.i += 1
        boxes = SimpleNamespace(xyxy=np.array([box]), id=np.array([4]), cls=np.array([2]), conf=np.array([0.9]))
        return [SimpleNamespace(boxes=boxes)]


@pytest.fixture
def clip(tmp_path):
    d = tmp_path / "CAM_P_F"
    d.mkdir()
    for i in range(150):
        ns = int(round(i / FPS * 1e9))
        write_jpg(d / f"{100 + ns // 10**9}-{ns % 10**9:09d}.jpg")
    return Clip("clip", FrameSource(d), CALIB)


def test_track_projects_boxes_to_metric_columns(clip):
    tagger = CutInTagger(CutInConfig(), model=FakeYolo(150))
    tracks = tagger.track(clip)
    assert list(tracks["id"].unique()) == [4]
    assert (tracks["cls"] == "car").all()
    np.testing.assert_allclose(tracks["x_fwd"], 15.0, atol=0.02)
    np.testing.assert_allclose(tracks["y_lat"], tagger.model.ys, atol=0.02)
    np.testing.assert_allclose(tracks["y_lat_l"] - tracks["y_lat_r"], 2 * HALF_CAR, atol=0.02)


def test_track_asks_model_only_for_configured_classes(clip):
    model = FakeYolo(150)
    CutInTagger(CutInConfig(classes=("car", "truck"), tracker="bytetrack.yaml"), model=model).track(clip)
    assert model.calls[0]["classes"] == [2, 7]
    assert model.calls[0]["persist"] is True
    assert model.calls[0]["tracker"] == "bytetrack.yaml"


def test_calling_tagger_on_clip_gives_cut_in_tag(clip):
    tags = CutInTagger(CutInConfig(), model=FakeYolo(150))(clip)
    assert len(tags) == 1 and tags[0].attributes["track_id"] == 4
    assert tags[0].attributes["enter_s"] == pytest.approx(2.125, abs=0.05)


def test_frames_without_track_ids_are_skipped(clip):
    class NoIds(FakeYolo):
        def track(self, img, **kw):
            res = super().track(img, **kw)
            res[0].boxes.id = None
            return res

    assert len(CutInTagger(CutInConfig(), model=NoIds(150)).track(clip)) == 0


def test_lateral_plot_is_written(tmp_path, clip):
    tagger = CutInTagger(CutInConfig(), model=FakeYolo(150))
    tracks = tagger.track(clip)
    out = tmp_path / "lateral.png"
    plot_lateral(tracks, tagger.detect(tracks, "clip"), tagger.config, out)
    assert out.stat().st_size > 0


def test_box_cut_by_bottom_image_border_has_no_ground_position():
    """e.g. the ego hood detected as a car: its bottom edge is not where a wheel touches the road."""
    from tagdrive.taggers.cut_in import add_ground_columns

    df = pd.DataFrame({"x1": [300.0, 800.0], "y1": [1480.0, 900.0], "x2": [1650.0, 1000.0], "y2": [1535.0, 1100.0]})
    out = add_ground_columns(df, CALIB)
    assert out.loc[0, ["x_fwd", "y_lat", "y_lat_l", "y_lat_r"]].isna().all()
    assert out.loc[0, "cut_bottom"]
    assert np.isfinite(out.loc[1, "x_fwd"]) and not out.loc[1, "cut_bottom"]
