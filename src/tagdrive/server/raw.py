"""The raw VF clip as recorded (before tagdrive.prep): sensor timing, NAV path, LiDAR sweeps, camera frame
times. Times are seconds on the clip axis (0 = earliest camera frame), from the host-clock `Timestamp`."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.lidar import read_laz, to_vehicle
from ..data.nav import EARTH_R, epoch_ns
from .catalog import Catalog
from .data import _r, prepared

CSV_SENSORS = ("NAV", "IMU", "VEHICLE_INFO", "VEHICLE_STEER")
LIDAR_DIR = Path("LIDAR") / "LIDAR_TOP"


def _stamp_ns(name: str) -> int:
    sec, nsec = Path(name).stem.split("-")
    return int(sec) * 1_000_000_000 + int(nsec)


def _csv(source: Path, sensor: str) -> Path | None:
    files = sorted((source / "OTHERS" / sensor).glob("*.csv"))
    return files[0] if files else None


@lru_cache(maxsize=32)
def _csv_times(path: str, t_origin_ns: int) -> np.ndarray:
    ts = pd.read_csv(path, usecols=["Timestamp"], dtype={"Timestamp": str})["Timestamp"]
    return (epoch_ns(ts) - t_origin_ns) / 1e9


def _lidar_files(source: Path, t_origin_ns: int) -> tuple[list[Path], np.ndarray]:
    files = sorted((source / LIDAR_DIR).glob("*.laz"))
    return files, np.array([(_stamp_ns(f.name) - t_origin_ns) / 1e9 for f in files])


def _summary(name: str, kind: str, t: np.ndarray) -> dict:
    """Mean rate (host-clock stamps arrive in bursts, so the median interval misleads), jitter = p95 of
    |interval - mean interval|, gaps = intervals > 1.5 x mean; only for cameras / LiDAR, whose stamps are
    regular (CSV host stamps jitter by about one interval, so every burst would count)."""
    t = np.sort(t)
    dt = np.diff(t)
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    mean = span / len(dt) if span > 0 else 0.0
    return {"name": name, "kind": kind, "n": int(len(t)), "start_s": round(float(t[0]), 4),
            "end_s": round(float(t[-1]), 4), "rate_hz": round(1 / mean, 2) if mean > 0 else None,
            "jitter_ms": round(float(np.percentile(np.abs(dt - mean), 95)) * 1e3, 1) if mean > 0 else None,
            "gaps": int((dt > 1.5 * mean).sum()) if mean > 0 and kind != "csv" else None}


def sensors(cat: Catalog, clip_id: str) -> dict:
    """Recording span and rate of every sensor; the CSVs usually run much longer than the cameras."""
    clip = prepared(cat, clip_id)
    origin = int(clip.meta["t_origin_epoch_ns"])
    out = [_summary(cam, "camera", clip.frame_t[cam] / 1e6) for cam in clip.cameras]
    _, lt = _lidar_files(clip.source, origin)
    if len(lt):
        out.append(_summary("LIDAR_TOP", "lidar", lt))
    for s in CSV_SENSORS:
        p = _csv(clip.source, s)
        if p is not None:
            out.append(_summary(s, "csv", _csv_times(str(p), origin)))
    spans = [clip.frame_t[c] for c in clip.cameras]
    return {"camera_span": [min(float(t[0]) for t in spans) / 1e6, max(float(t[-1]) for t in spans) / 1e6],
            "sensors": out}


def nav_path(cat: Catalog, clip_id: str, rate_hz: float = 10.0) -> dict:
    """Whole NAV log as recorded: east / north in metres from the first fix, speed, ~rate_hz."""
    clip = prepared(cat, clip_id)
    p = _csv(clip.source, "NAV")
    if p is None:
        return {"available": False}
    d = pd.read_csv(p, usecols=["Timestamp", "Latitude", "Longitude", "Ve", "Vn"], dtype={"Timestamp": str})
    t = (epoch_ns(d["Timestamp"]) - int(clip.meta["t_origin_epoch_ns"])) / 1e9
    order = np.argsort(t)
    d, t = d.iloc[order], t[order]
    keep = np.unique(np.searchsorted(t, np.arange(t[0], t[-1], 1 / rate_hz)))
    lat0, lon0 = np.radians(d["Latitude"].iloc[0]), np.radians(d["Longitude"].iloc[0])
    lat, lon = np.radians(d["Latitude"].to_numpy()[keep]), np.radians(d["Longitude"].to_numpy()[keep])
    return {"available": True, "t": _r(t[keep]), "east": _r((lon - lon0) * np.cos(lat0) * EARTH_R, 2),
            "north": _r((lat - lat0) * EARTH_R, 2), "speed": _r(np.hypot(d["Ve"], d["Vn"]).to_numpy()[keep], 2)}


@lru_cache(maxsize=16)
def _sweep(path: str, T: tuple) -> np.ndarray:
    return to_vehicle(read_laz(path), np.array(T, dtype=float).reshape(4, 4))


def lidar(cat: Catalog, clip_id: str, t: float, max_points: int = 30_000, radius_m: float = 50.0) -> dict:
    """LiDAR sweep nearest to t, in the vehicle frame (x forward, y left, z up), within radius_m."""
    clip = prepared(cat, clip_id)
    files, times = _lidar_files(clip.source, int(clip.meta["t_origin_epoch_ns"]))
    if not files:
        return {"available": False}
    i = int(np.argmin(np.abs(times - t)))
    calib = json.loads((clip.dir / "calibration.json").read_text())
    T = np.array(calib["extrinsics"]["LIDAR_TOP"], dtype=float)
    pts = _sweep(str(files[i]), tuple(T.ravel()))
    pts = pts[(np.abs(pts[:, 0]) < radius_m) & (np.abs(pts[:, 1]) < radius_m)]
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(int)]
    return {"available": True, "t": round(float(times[i]), 4), "file": files[i].name, "n_sweeps": len(files),
            "radius_m": radius_m, "points": _r(pts, 2)}


def cameras(cat: Catalog, clip_id: str) -> dict:
    """Frame times of every camera (to show all of them at one time t)."""
    clip = prepared(cat, clip_id)
    return {"frame_t": {cam: _r(clip.frame_t[cam] / 1e6, 4) for cam in clip.cameras}}
