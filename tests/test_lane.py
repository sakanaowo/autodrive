import numpy as np
import pandas as pd
import pytest

from helpers import K, forward_extrinsic, project
from tagdrive.data.calib import CameraCalib
from tagdrive.lane import BevMapper, LaneConfig, lane_lines, paint_profile, smooth_lane

CALIB = CameraCalib("CAM_P_F", K, np.zeros(5), forward_extrinsic(), (1920, 1536), 0.0)
CFG = LaneConfig()


def synthetic_bev(mapper, lines_y, road=90, paint=220, dash=True):
    img = np.full(mapper.shape, road, np.uint8)
    for y in lines_y:
        c = mapper.col(y)
        img[:, c - 2 : c + 3] = paint
        if dash:
            img[(np.arange(mapper.shape[0]) // 40) % 2 == 1, c - 2 : c + 3] = road
    return img


def test_bev_pixel_shows_ground_point_seen_by_camera():
    mapper = BevMapper(CALIB, CFG)
    img = np.zeros((1536, 1920, 3), np.uint8)
    (u, v), = project(CALIB, [[12.0, 1.5, 0.0]])
    img[int(v) - 3 : int(v) + 4, int(u) - 3 : int(u) + 4] = 255
    bev = mapper.warp(img)
    r, c = np.unravel_index(bev[..., 0].argmax(), bev.shape[:2])
    assert mapper.xs[r] == pytest.approx(12.0, abs=0.1)
    assert mapper.ys[c] == pytest.approx(1.5, abs=0.1)


def test_paint_profile_peaks_at_painted_lines():
    mapper = BevMapper(CALIB, CFG)
    bev = synthetic_bev(mapper, [1.1, 4.2])
    prof = paint_profile(bev, np.ones(mapper.shape, bool), CFG)
    left, _, nxt, _ = lane_lines(mapper.ys, prof, CFG)
    assert left == pytest.approx(1.1, abs=0.05)
    assert nxt == pytest.approx(4.2, abs=0.05)


def test_hidden_columns_do_not_count_as_paint():
    mapper = BevMapper(CALIB, CFG)
    bev = synthetic_bev(mapper, [1.1, 4.2])
    valid = np.ones(mapper.shape, bool)
    c = mapper.col(1.1)
    valid[:, c - 5 : c + 6] = False  # a vehicle covers the near line
    prof = paint_profile(bev, valid, CFG)
    _, score, _, _ = lane_lines(mapper.ys, prof, CFG)
    assert score < CFG.min_paint


def test_vehicle_box_mask_hides_its_ground_pixels():
    mapper = BevMapper(CALIB, CFG)
    (u, v), = project(CALIB, [[12.0, 1.5, 0.0]])
    valid = mapper.valid_mask([(u - 50, v - 200, u + 50, v + 5)])
    assert not valid[mapper.row(12.0), mapper.col(1.5)]
    assert valid[mapper.row(12.0), mapper.col(-1.5)]


def raw_measures(n=100, left=1.1, nxt=4.2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.2
    L = left + rng.normal(0, 0.1, n)
    L[::7] = rng.uniform(0.3, 2.8, len(L[::7]))  # outliers
    return pd.DataFrame({"t": t, "left": L, "left_score": 0.5, "next": nxt + rng.normal(0, 0.1, n), "next_score": 0.5})


def test_smoothing_removes_outliers_and_right_border_follows_lane_width():
    lane = smooth_lane(raw_measures(), CFG, default_half_width=1.75)
    assert (lane["source"] == "paint").all()
    np.testing.assert_allclose(lane["left_m"], 1.1, atol=0.15)
    np.testing.assert_allclose(lane["width_m"], 3.1, atol=0.15)
    np.testing.assert_allclose(lane["right_m"], 1.1 - 3.1, atol=0.25)


def test_too_few_frames_with_paint_falls_back_to_ego_centered_lane():
    raw = raw_measures()
    raw["left_score"] = 0.0
    lane = smooth_lane(raw, CFG, default_half_width=1.75)
    assert (lane["source"] == "default").all()
    assert (lane["left_m"] == 1.75).all() and (lane["right_m"] == -1.75).all()


def test_lane_width_falls_back_to_default_when_next_line_never_seen():
    raw = raw_measures()
    raw["next_score"] = 0.0
    lane = smooth_lane(raw, CFG, default_half_width=1.75)
    np.testing.assert_allclose(lane["width_m"], 3.5)
