import numpy as np
import pandas as pd

from tagdrive.prep.quality import camera_gaps, nav_poor, overlaps, speed_mismatch


def test_regular_and_jittered_frames_have_no_gap():
    t = np.cumsum(np.tile([29_500, 36_900, 33_300], 30))
    assert camera_gaps(t, "CAM_P_F", factor=1.5) == []


def test_one_dropped_frame_gives_one_interval_between_neighbours():
    t = np.arange(30) * 33_333
    t = np.delete(t, 10)
    assert camera_gaps(t, "CAM_P_F", factor=1.5) == [
        {"kind": "camera_gap", "camera": "CAM_P_F", "start_us": int(t[9]), "end_us": int(t[10])}
    ]


def _ego(n=200, pos_std=0.02, heading_std=0.1):
    t = np.arange(n) * 10_000
    return pd.DataFrame({"t_us": t, "x": t * 1e-6, "y": 0.0, "pos_std": pos_std, "heading_std": heading_std})


def test_nav_poor_flags_and_merges_bad_rows():
    ego = _ego()
    ego.loc[50:59, "pos_std"] = 0.5
    ego.loc[60:64, "heading_std"] = 1.0  # adjacent -> merged with the run above
    ego.loc[150, "pos_std"] = 0.5
    assert nav_poor(ego, pos_std_max_m=0.1, heading_std_max_deg=0.5) == [
        {"kind": "nav_poor", "start_us": 500_000, "end_us": 640_000},
        {"kind": "nav_poor", "start_us": 1_500_000, "end_us": 1_500_000},
    ]


def test_nav_poor_clean_log():
    assert nav_poor(_ego(), pos_std_max_m=0.1, heading_std_max_deg=0.5) == []


def _vehicle(ego, offset_mps=0.0, bad=None):
    """Wheel speed at 50 Hz matching the 1 m/s ego, plus an offset over `bad` (start_s, end_s)."""
    t = np.arange(0, ego["t_us"].iloc[-1] + 1, 20_000)
    v = np.full(len(t), 1.0)
    if bad:
        v[(t >= bad[0] * 1e6) & (t <= bad[1] * 1e6)] += offset_mps
    return t, v


def test_speed_mismatch_needs_minimum_duration():
    ego = _ego(n=600)  # 6 s at 1 m/s
    t, v = _vehicle(ego, offset_mps=2.0, bad=(1.0, 1.5))
    assert speed_mismatch(ego, t, v, diff_max_mps=0.5, min_s=1.0) == []
    t, v = _vehicle(ego, offset_mps=2.0, bad=(2.0, 4.0))
    (iv,) = speed_mismatch(ego, t, v, diff_max_mps=0.5, min_s=1.0)
    assert iv["kind"] == "speed_mismatch"
    assert abs(iv["start_us"] - 2_000_000) <= 100_000 and abs(iv["end_us"] - 4_000_000) <= 100_000


def test_speed_mismatch_ignores_time_outside_vehicle_log():
    ego = _ego(n=600)
    t, v = _vehicle(ego)
    keep = t <= 3_000_000
    assert speed_mismatch(ego, t[keep], v[keep], diff_max_mps=0.5, min_s=1.0) == []


def test_overlaps():
    iv = [
        {"kind": "camera_gap", "camera": "CAM_P_L", "start_us": 100, "end_us": 200},
        {"kind": "nav_poor", "start_us": 1_000, "end_us": 1_000},
    ]
    assert overlaps(iv, 150, 160, cameras=["CAM_P_L"])
    assert not overlaps(iv, 150, 160, cameras=["CAM_P_F"])  # gap of another camera
    assert overlaps(iv, 200, 300, cameras=["CAM_P_L"])  # touching the border counts
    assert overlaps(iv, 900, 1_100, cameras=[])
    assert not overlaps(iv, 201, 999, cameras=["CAM_P_L"])


def test_single_frame_and_disjoint_logs_give_no_interval():
    assert camera_gaps(np.array([0]), "CAM_P_F", factor=1.5) == []
    ego = _ego(n=100)  # 0-1 s
    t = np.arange(2_000_000, 3_000_000, 20_000)
    assert speed_mismatch(ego, t, np.ones(len(t)), diff_max_mps=0.5, min_s=1.0) == []
