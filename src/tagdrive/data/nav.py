"""Ego motion from the VF NAV log (GNSS/INS, ~100 Hz CSV).

Columns used: Timestamp ("<sec>-<nsec>"), Latitude, Longitude (deg), Heading (compass deg:
0 = north, clockwise; equals the velocity course in the sample clip), V_2D (m/s).
Output: EgoMotion at 10 Hz in a local metric frame (x east, y north, heading in radians
counter-clockwise from east), time relative to `t0_epoch` (e.g. the first camera frame).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .clip import EgoMotion

EARTH_R = 6378137.0


def epoch_ns(ts: pd.Series) -> np.ndarray:
    """"<sec>-<nsec>" timestamps -> int64 nanoseconds since epoch."""
    parts = ts.astype(str).str.split("-", expand=True).astype("int64")
    return parts[0].to_numpy() * 1_000_000_000 + parts[1].to_numpy()


def _epoch(ts: pd.Series) -> np.ndarray:
    return epoch_ns(ts) * 1e-9


def load_nav_ego(nav_csv: str | Path, t0_epoch: float, t_end: float, rate_hz: float = 10.0) -> EgoMotion:
    """Ego motion on [0, t_end] seconds after t0_epoch, resampled to rate_hz."""
    d = pd.read_csv(nav_csv, dtype={"Timestamp": str}, usecols=["Timestamp", "Latitude", "Longitude", "Heading", "V_2D"])
    ep = _epoch(d["Timestamp"])
    order = np.argsort(ep)
    ep, d = ep[order], d.iloc[order]
    if ep[0] > t0_epoch or ep[-1] < t0_epoch + t_end:
        raise ValueError(f"NAV covers [{ep[0]:.2f}, {ep[-1]:.2f}], not the requested window")

    lat = np.radians(d["Latitude"].to_numpy(float))
    lon = np.radians(d["Longitude"].to_numpy(float))
    x = EARTH_R * np.cos(lat[0]) * (lon - lon[0])  # east
    y = EARTH_R * (lat - lat[0])  # north
    yaw = np.unwrap(np.radians(90.0 - d["Heading"].to_numpy(float)))

    t = np.arange(0.0, t_end + 1e-9, 1.0 / rate_hz)
    src = ep - t0_epoch
    return EgoMotion(
        t=t,
        x=np.interp(t, src, x),
        y=np.interp(t, src, y),
        heading=np.interp(t, src, yaw),
        speed=np.interp(t, src, d["V_2D"].to_numpy(float)),
    )
