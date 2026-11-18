"""Vehicle pose over time from the VF NAV log (GNSS/INS, ~100 Hz).

Frames:
- local ENU of the clip: x east, y north, z up (m), origin at the first NAV sample;
- NAV sensor: x right, y forward, z up; attitude = compass heading (deg, 0 north, clockwise),
  pitch (> 0 nose up), roll (> 0 right side down);
- vehicle: x forward, y left, z up (calibration convention); pose = NAV pose moved by the
  NAV extrinsic, read as sensor -> vehicle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from tagdrive.data.nav import epoch_ns

_WGS84_A = 6_378_137.0
_WGS84_E2 = 6.69437999014e-3

# GPS time runs ahead of UTC by 18 leap seconds (constant since 2017-01-01)
_GPS_UNIX_EPOCH_S = 315_964_800
_GPS_LEAP_S = 18

_NAV_COLUMNS = [
    "Timestamp", "GPSWeek", "GPSTime", "Latitude", "Longitude", "Altitude", "Heading", "Pitch", "Roll",
    "Ve", "Vn", "Vu", "Latitude_std", "Longitude_std", "Heading_std",
]
EGO_COLUMNS = ["t_us", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "pos_std", "heading_std"]


def _ecef(lat_deg, lon_deg, alt_m) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * np.sin(lat) ** 2)
    return np.stack(
        [
            (n + alt_m) * np.cos(lat) * np.cos(lon),
            (n + alt_m) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - _WGS84_E2) + alt_m) * np.sin(lat),
        ],
        axis=-1,
    )


def geodetic_to_enu(lat_deg, lon_deg, alt_m, origin: tuple[float, float, float]) -> np.ndarray:
    """WGS84 points -> (N, 3) east/north/up metres around origin = (lat, lon, alt)."""
    lat_deg, lon_deg, alt_m = (np.asarray(v, float) for v in (lat_deg, lon_deg, alt_m))
    d = _ecef(lat_deg, lon_deg, alt_m) - _ecef(*origin)
    lat0, lon0 = np.radians(origin[0]), np.radians(origin[1])
    R = np.array(
        [
            [-np.sin(lon0), np.cos(lon0), 0.0],
            [-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)],
            [np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)],
        ]
    )
    return d @ R.T


def nav_attitude(heading_deg, pitch_deg, roll_deg) -> Rotation:
    """Orientation of the NAV sensor frame in ENU (z-x-y intrinsic: heading, pitch, roll)."""
    angles = np.stack([-np.asarray(heading_deg, float), np.asarray(pitch_deg, float),
                       np.asarray(roll_deg, float)], axis=-1)
    return Rotation.from_euler("ZXY", angles, degrees=True)


def apply_mount(xyz: np.ndarray, rot: Rotation, T_vehicle_sensor: np.ndarray) -> tuple[np.ndarray, Rotation]:
    """Sensor poses in ENU -> vehicle-origin poses, given the sensor -> vehicle extrinsic."""
    R_vs = Rotation.from_matrix(T_vehicle_sensor[:3, :3])
    rot_vehicle = rot * R_vs.inv()
    xyz_vehicle = np.asarray(xyz, float) - rot_vehicle.apply(T_vehicle_sensor[:3, 3])
    return xyz_vehicle, rot_vehicle


def interpolate(t_us: np.ndarray, xyz: np.ndarray, rot: Rotation, t_query_us: np.ndarray):
    """Pose at query times as physical_ai_av interpolates egomotion: cubic spline position, slerp
    orientation, times relative to the first sample. Raises outside [t_us[0], t_us[-1]]."""
    t_query_us = np.asarray(t_query_us)
    if t_query_us.min() < t_us[0] or t_query_us.max() > t_us[-1]:
        raise ValueError(
            f"query [{t_query_us.min()}, {t_query_us.max()}] us outside egomotion [{t_us[0]}, {t_us[-1]}] us"
        )
    rel, q_rel = t_us - t_us[0], t_query_us - t_us[0]
    return CubicSpline(rel, xyz, extrapolate=False)(q_rel), Slerp(rel, rot)(q_rel)


def nav_time_ns(d: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Measurement times on the host clock (int64 ns) and the host - UTC offset (s).

    `Timestamp` is the host logging time and jitters by ~10 ms; GPSWeek/GPSTime tick exactly.
    GPS time -> UTC, then shift by the median host - UTC offset of the log so NAV stays on the
    clock the cameras are stamped with.
    """
    gps_week = d["GPSWeek"].to_numpy(np.int64)
    gps_ms = np.round(d["GPSTime"].to_numpy(float) * 1000).astype(np.int64)
    utc_ns = (_GPS_UNIX_EPOCH_S - _GPS_LEAP_S + gps_week * 604_800) * 1_000_000_000 + gps_ms * 1_000_000
    offset_ns = int(np.median(epoch_ns(d["Timestamp"]) - utc_ns))
    return utc_ns + offset_ns, offset_ns * 1e-9 - _GPS_LEAP_S


def load_nav_egomotion(
    nav_csv: str | Path, T_vehicle_nav: np.ndarray, t_origin_ns: int
) -> tuple[pd.DataFrame, dict]:
    """NAV CSV -> vehicle egomotion (EGO_COLUMNS) and info {local_origin, nav_clock_offset_s}.

    t_us counts from t_origin_ns (the first camera frame), so NAV rows before it are negative.
    nav_clock_offset_s = host clock - GPS time (about -18 s leap + logging latency).
    Velocity is the NAV velocity; the lever arm to the vehicle origin (0.58 m, vertical) is ignored.
    """
    d = pd.read_csv(nav_csv, dtype={"Timestamp": str}, usecols=_NAV_COLUMNS)
    ns, clock_offset_s = nav_time_ns(d)
    order = np.argsort(ns, kind="stable")
    d, ns = d.iloc[order].reset_index(drop=True), ns[order]

    origin = {"lat": float(d["Latitude"][0]), "lon": float(d["Longitude"][0]), "alt": float(d["Altitude"][0])}
    nav_xyz = geodetic_to_enu(d["Latitude"], d["Longitude"], d["Altitude"], (origin["lat"], origin["lon"], origin["alt"]))
    nav_rot = nav_attitude(d["Heading"], d["Pitch"], d["Roll"])
    xyz, rot = apply_mount(nav_xyz, nav_rot, T_vehicle_nav)
    q = rot.as_quat()  # x, y, z, w

    ego = pd.DataFrame(
        {
            "t_us": (ns - t_origin_ns) // 1000,
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3],
            "vx": d["Ve"], "vy": d["Vn"], "vz": d["Vu"],
            "pos_std": np.maximum(d["Latitude_std"], d["Longitude_std"]),
            "heading_std": d["Heading_std"],
        }
    )
    return ego[EGO_COLUMNS], {"local_origin": origin, "nav_clock_offset_s": clock_offset_s}
