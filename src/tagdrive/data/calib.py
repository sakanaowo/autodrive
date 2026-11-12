"""Camera calibration and image -> ground-plane projection.

Conventions of the VF calibration files (checked 2026-11-09):
- vehicle frame: x forward, y left, z up (meters);
- camera extrinsics are vehicle -> camera (4x4), camera axes follow OpenCV
  (x right, y down, z along the optical axis);
- only pinhole cameras CAM_P_* are supported (OpenCV radial-tangential distortion).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path

import cv2
import numpy as np

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)


@dataclass
class CameraCalib:
    name: str
    K: np.ndarray
    dist: np.ndarray
    T_cam_from_vehicle: np.ndarray
    image_size: tuple[int, int]  # (w, h)
    ground_z: float  # road height in the vehicle frame (m)
    time_offset_s: float = 0.0  # "sensor_offset" of the file, meaning of the sign not confirmed

    @property
    def center(self) -> np.ndarray:
        """Camera center in the vehicle frame."""
        R, t = self.T_cam_from_vehicle[:3, :3], self.T_cam_from_vehicle[:3, 3]
        return -R.T @ t


def image_to_ground(calib: CameraCalib, uv: np.ndarray) -> np.ndarray:
    """Pixels (N, 2) -> points (N, 2) [x_fwd, y_lat] on the plane z = ground_z.

    Pixels whose ray does not hit the ground in front of the camera give NaN.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    norm = cv2.undistortPoints(uv, calib.K, calib.dist, None, None, None, _UNDISTORT_CRITERIA)
    rays_cam = np.concatenate([norm.reshape(-1, 2), np.ones((len(norm), 1))], axis=1)
    R = calib.T_cam_from_vehicle[:3, :3]
    rays = rays_cam @ R  # == (R.T @ ray) for each row: camera -> vehicle rotation
    origin = calib.center
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (calib.ground_z - origin[2]) / rays[:, 2]
    pts = origin[:2] + s[:, None] * rays[:, :2]
    pts[~(s > 0)] = np.nan
    return pts


def _one(calib_dir: Path, pattern: str) -> Path:
    found = sorted(calib_dir.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {calib_dir}, found {len(found)}")
    return found[0]


def _extrinsics_period(calib_dir: Path, date: str | Date) -> tuple[dict, dict]:
    day = date if isinstance(date, Date) else Date.fromisoformat(date)
    extr_file = json.loads(_one(Path(calib_dir), "*_Extrinsics_By_Dates.json").read_text())
    for p in extr_file["periods"]:
        if Date.fromisoformat(p["valid_from"]) <= day < Date.fromisoformat(p["valid_to"]):
            return extr_file, p
    raise ValueError(f"no extrinsics period covers {day.isoformat()}")


def load_sensor_extrinsic(calib_dir, date: str | Date, sensor: str = "LIDAR_TOP") -> np.ndarray:
    """4x4 sensor -> vehicle (LiDAR convention of the VF files, opposite of the cameras)."""
    _, period = _extrinsics_period(Path(calib_dir), date)
    return np.array(period["extrinsics"][sensor], dtype=np.float64)


def load_calibration_period(calib_dir, date: str | Date) -> dict:
    """Intrinsics + the extrinsics period valid on `date`, as one JSON-ready dict."""
    calib_dir = Path(calib_dir)
    extr_file, period = _extrinsics_period(calib_dir, date)
    return {
        "vehicle": extr_file.get("vehicle"),
        "period_id": period.get("id"),
        "valid_from": period["valid_from"],
        "valid_to": period["valid_to"],
        "conventions": {
            "vehicle_frame": "x forward, y left, z up (m)",
            "camera_extrinsics": "4x4 vehicle -> camera, OpenCV camera axes",
            "other_extrinsics": "4x4 sensor -> vehicle (LIDAR_*, IMU, NAV)",
            "sensor_offset_ms": "copied as is, not applied to timestamps",
        },
        "sensor_offset_ms": extr_file.get("sensor_offset", {}),
        "extrinsics": period["extrinsics"],
        "intrinsics": json.loads(_one(calib_dir, "*_Intrinsics.json").read_text()),
    }


def camera_calib_from_period(calib: dict, camera: str, ground_z: float) -> CameraCalib:
    """CameraCalib from a load_calibration_period dict (also stored as a prepared clip's calibration.json)."""
    if not camera.startswith("CAM_P_"):
        raise ValueError(f"{camera}: only pinhole cameras CAM_P_* are supported")
    intr = calib["intrinsics"][camera]
    return CameraCalib(
        name=camera,
        K=np.array(intr["camera_matrix"], dtype=np.float64),
        dist=np.array(intr["distortion_coefficients"], dtype=np.float64),
        T_cam_from_vehicle=np.array(calib["extrinsics"][camera], dtype=np.float64),
        image_size=(int(intr["image_width"]), int(intr["image_height"])),
        ground_z=float(ground_z),
        time_offset_s=float(calib["sensor_offset_ms"].get(camera, 0.0)) / 1000.0,
    )


def load_camera_calib(calib_dir, camera: str, date: str | Date, ground_z: float) -> CameraCalib:
    """Load intrinsics + the extrinsics period valid on `date` ([valid_from, valid_to))."""
    if not camera.startswith("CAM_P_"):
        raise ValueError(f"{camera}: only pinhole cameras CAM_P_* are supported")
    return camera_calib_from_period(load_calibration_period(calib_dir, date), camera, ground_z)
