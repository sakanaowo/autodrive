import numpy as np
import pandas as pd
import pytest

from tagdrive.taggers.cut_in import CutInConfig, CutInTagger

HALF_CAR = 0.95


def track(t, y_lat, x_fwd=15.0, tid=1, conf=0.8, cls="car"):
    y = np.asarray(y_lat, float)
    x = np.broadcast_to(np.asarray(x_fwd, float), y.shape)
    return pd.DataFrame({
        "frame": np.arange(len(t)), "t": t, "id": tid, "cls": cls, "conf": conf,
        "x_fwd": x, "y_lat": y, "y_lat_l": y + HALF_CAR, "y_lat_r": y - HALF_CAR,
    })


def cut_in_from_right(fps=30.0):
    """outside at -4 m for 1 s, moves to the lane center over 2 s, stays 2 s."""
    t = np.arange(0, 5, 1 / fps)
    y = np.interp(t, [0, 1, 3, 5], [-4, -4, 0, 0])
    return t, y


def detect(df, **cfg):
    return CutInTagger(CutInConfig(**cfg)).detect(df, "clip")


def test_vehicle_entering_ego_lane_from_right_gives_one_tag():
    t, y = cut_in_from_right()
    tags = detect(track(t, y))
    assert len(tags) == 1
    tag = tags[0]
    assert tag.tag == "cut_in" and tag.clip_id == "clip"
    assert tag.attributes["side"] == "right"
    # starts moving toward the lane at 1.0 s, |y| < 1.75 at 2.125 s, both corners inside at 2.6 s
    assert tag.start_s == pytest.approx(1.0, abs=0.15)
    assert tag.attributes["start_observed"] is True
    assert tag.attributes["enter_s"] == pytest.approx(2.125, abs=0.05)
    assert tag.end_s == pytest.approx(2.6, abs=0.05)
    assert tag.confidence == pytest.approx(0.8)
    assert tag.source == f"cut_in_tracker@{CutInTagger.VERSION}"


def test_vehicle_entering_from_left_is_marked_left():
    t, y = cut_in_from_right()
    assert detect(track(t, -y))[0].attributes["side"] == "left"


def test_vehicle_already_in_lane_gives_no_tag():
    t = np.arange(0, 5, 1 / 30)
    assert detect(track(t, np.zeros_like(t))) == []


def test_short_lane_intrusion_gives_no_tag():
    t = np.arange(0, 5, 1 / 30)
    y = np.interp(t, [0, 1.5, 1.8, 2.2, 2.5, 5], [-4, -4, -1.0, -1.0, -4, -4])
    assert detect(track(t, y)) == []


def test_cut_in_beyond_max_forward_distance_gives_no_tag():
    t, y = cut_in_from_right()
    assert detect(track(t, y, x_fwd=40.0)) == []


def test_vehicle_driving_in_neighbour_lane_gives_no_tag():
    t = np.arange(0, 5, 1 / 30)
    rng = np.random.default_rng(0)
    assert detect(track(t, -3.5 + rng.normal(0, 0.3, len(t)))) == []


def test_box_flicker_does_not_break_a_real_cut_in():
    t, y = cut_in_from_right()
    y = y.copy()
    y[(t > 2.5) & (np.arange(len(t)) % 4 == 0)] = -2.2  # bottom of the box jumps every 4th frame
    assert len(detect(track(t, y))) == 1


def test_result_does_not_depend_on_frame_rate():
    a = detect(track(*cut_in_from_right(fps=30.0)))[0]
    b = detect(track(*cut_in_from_right(fps=25.0)))[0]
    assert a.start_s == pytest.approx(b.start_s, abs=0.08)
    assert a.attributes["enter_s"] == pytest.approx(b.attributes["enter_s"], abs=0.05)
    assert a.end_s == pytest.approx(b.end_s, abs=0.05)


def test_each_track_is_judged_separately():
    t, y = cut_in_from_right()
    df = pd.concat([track(t, y, tid=1), track(t, np.full_like(t, 3.5), tid=2)])
    tags = detect(df)
    assert [tg.attributes["track_id"] for tg in tags] == [1]


def test_empty_tracks_give_no_tag():
    assert detect(track([], [])) == []


def test_config_loads_from_yaml(tmp_path):
    p = tmp_path / "cut_in.yaml"
    p.write_text("lane_half_width_m: 1.6\nmax_fwd_m: 30\nclasses: [car, truck]\nstart_lat_speed_mps: 0.3\n")
    cfg = CutInTagger.from_yaml(p).config
    assert cfg.lane_half_width_m == 1.6 and cfg.max_fwd_m == 30
    assert cfg.classes == ("car", "truck")
    assert cfg.min_in_s == CutInConfig().min_in_s
    assert cfg.start_lat_speed_mps == 0.3


def test_only_cars_buses_trucks_by_default():
    """user decision 2026-11-09: motorcycles not counted for now."""
    assert CutInConfig().classes == ("car", "bus", "truck")


def test_vehicle_already_moving_when_first_seen_starts_at_first_observation():
    """e.g. coming out of a side road at the image border."""
    t = np.arange(0, 5, 1 / 30)
    y = np.interp(t, [0, 2, 5], [-4, 0, 0])
    tag = detect(track(t, y))[0]
    assert tag.start_s == pytest.approx(0.0, abs=0.05)
    assert tag.attributes["start_observed"] is False


def test_slow_drift_below_threshold_is_not_the_start():
    t = np.arange(0, 6, 1 / 30)
    # drifts at 0.1 m/s until 2 s, then moves at 2 m/s into the lane
    y = np.interp(t, [0, 2, 4, 6], [-4.2, -4.0, 0, 0])
    tag = detect(track(t, y))[0]
    assert tag.start_s == pytest.approx(2.0, abs=0.15)
    assert tag.attributes["start_observed"] is True


def test_time_to_collision_from_closing_speed():
    t, y = cut_in_from_right()
    x = 25.0 - 3.0 * t  # closing at 3 m/s
    tag = detect(track(t, y, x_fwd=x))[0]
    a = tag.attributes
    assert a["min_ttc_s"] == pytest.approx(a["min_x_fwd_m"] / 3.0, rel=0.05)


def test_no_closing_speed_means_no_ttc():
    t, y = cut_in_from_right()
    assert detect(track(t, y))[0].attributes["min_ttc_s"] is None


def test_lane_borders_shift_the_entry_time():
    t, y = cut_in_from_right()
    lane = pd.DataFrame({"t": [0.0, 5.0], "left_m": [1.1, 1.1], "right_m": [-2.1, -2.1]})
    tag = CutInTagger(CutInConfig()).detect(track(t, y), "clip", lane=lane)[0]
    # y = -2.1 at 1 + 2 * 1.9 / 4 = 1.95 s; right corner (y - 0.95) > -2.1 at y > -1.15 -> 2.425 s
    assert tag.attributes["enter_s"] == pytest.approx(1.95, abs=0.05)
    assert tag.end_s == pytest.approx(2.425, abs=0.05)
    # start does not depend on the borders: lateral motion begins at 1.0 s
    assert tag.start_s == pytest.approx(1.0, abs=0.15)
