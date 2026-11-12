"""Quality checks -> flagged time intervals (quality.json); the sample loader rejects t0 touching them.

An interval is {"kind", "start_us", "end_us"} plus "camera" for camera_gap, on the clip time base.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPEED_STEP_US = 100_000  # speed from positions over 0.1 s


def _runs(t: np.ndarray, bad: np.ndarray) -> list[tuple[int, int]]:
    """(first t, last t) of each run of consecutive bad samples."""
    edges = np.diff(np.concatenate([[0], bad.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return [(int(t[s]), int(t[e])) for s, e in zip(starts, ends)]


def camera_gaps(t_us: np.ndarray, camera: str, factor: float) -> list[dict]:
    """Frame intervals longer than factor x the median interval (dropped frames)."""
    dt = np.diff(t_us)
    if len(dt) == 0:
        return []
    return [
        {"kind": "camera_gap", "camera": camera, "start_us": int(t_us[i]), "end_us": int(t_us[i + 1])}
        for i in np.flatnonzero(dt > factor * np.median(dt))
    ]


def nav_poor(ego: pd.DataFrame, pos_std_max_m: float, heading_std_max_deg: float) -> list[dict]:
    """Rows whose NAV position or heading uncertainty exceeds the limits."""
    bad = (ego["pos_std"].to_numpy() > pos_std_max_m) | (ego["heading_std"].to_numpy() > heading_std_max_deg)
    return [{"kind": "nav_poor", "start_us": s, "end_us": e} for s, e in _runs(ego["t_us"].to_numpy(), bad)]


def speed_mismatch(ego: pd.DataFrame, vehicle_t_us: np.ndarray, vehicle_speed_mps: np.ndarray,
                   diff_max_mps: float, min_s: float) -> list[dict]:
    """Stretches of at least min_s where speed from egomotion positions departs from the wheel speed."""
    t_ego = ego["t_us"].to_numpy()
    lo, hi = max(t_ego[0], vehicle_t_us[0]), min(t_ego[-1], vehicle_t_us[-1])
    grid = np.arange(lo, hi + 1, SPEED_STEP_US)
    if len(grid) < 2:
        return []
    x, y = np.interp(grid, t_ego, ego["x"]), np.interp(grid, t_ego, ego["y"])
    speed = np.hypot(np.diff(x), np.diff(y)) / (SPEED_STEP_US * 1e-6)
    mid = grid[:-1] + SPEED_STEP_US // 2
    bad = np.abs(speed - np.interp(mid, vehicle_t_us, vehicle_speed_mps)) > diff_max_mps
    return [
        {"kind": "speed_mismatch", "start_us": s, "end_us": e}
        for s, e in _runs(mid, bad)
        if (e - s) * 1e-6 >= min_s
    ]


def overlaps(intervals: list[dict], start_us: int, end_us: int, cameras) -> bool:
    """Whether [start_us, end_us] touches a flagged interval; camera gaps count only for `cameras`."""
    cameras = set(cameras)
    for iv in intervals:
        if "camera" in iv and iv["camera"] not in cameras:
            continue
        if iv["start_us"] <= end_us and start_us <= iv["end_us"]:
            return True
    return False
