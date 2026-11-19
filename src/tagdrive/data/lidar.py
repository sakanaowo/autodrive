"""LiDAR helpers: read .laz, estimate road height, project points onto a camera image.

Used to estimate `ground_z` once per clip and to check the camera calibration;
the cut-in rule itself does not consume LiDAR.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calib import CameraCalib


def read_laz(path: str | Path) -> np.ndarray:
    """(N, 3) points in the sensor frame. Needs the [lidar] extra (laspy + lazrs)."""
    import laspy

    las = laspy.read(str(path))
    return np.column_stack([las.x, las.y, las.z]).astype(np.float64)


def to_vehicle(pts_sensor: np.ndarray, T_vehicle_from_sensor: np.ndarray) -> np.ndarray:
    return pts_sensor @ T_vehicle_from_sensor[:3, :3].T + T_vehicle_from_sensor[:3, 3]


def estimate_ground_z(
    pts_vehicle: np.ndarray,
    x_range: tuple[float, float] = (3.0, 15.0),
    max_abs_y: float = 3.0,
    cell_m: float = 1.0,
    min_pts: int = 5,
) -> float:
    """Road height in the vehicle frame.

    Takes the road strip in front of and behind the ego (|x| in x_range, |y| < max_abs_y),
    splits it into cells, keeps the lowest point of each cell (objects stand on the road)
    and returns the median over cells (robust to occluded cells and isolated low noise).
    """
    p = np.asarray(pts_vehicle)
    ax = np.abs(p[:, 0])
    q = p[(ax > x_range[0]) & (ax < x_range[1]) & (np.abs(p[:, 1]) < max_abs_y)]
    if len(q) == 0:
        raise ValueError("no LiDAR points in the road strip around the ego")
    ij = np.floor(q[:, :2] / cell_m).astype(np.int64)
    _, inverse, counts = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    mins = np.full(len(counts), np.inf)
    np.minimum.at(mins, inverse.ravel(), q[:, 2])
    mins = mins[counts >= min_pts]
    if len(mins) == 0:
        raise ValueError("road strip too sparse to estimate ground height")
    return float(np.median(mins))


def _fov_bounds(calib: CameraCalib) -> tuple[float, float]:
    """Max |x/z|, |y/z| of rays that land inside the image (after undistortion)."""
    w, h = calib.image_size
    border = np.array(
        [[0, 0], [w / 2, 0], [w - 1, 0], [0, h / 2], [w - 1, h / 2], [0, h - 1], [w / 2, h - 1], [w - 1, h - 1]],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    n = cv2.undistortPoints(border, calib.K, calib.dist).reshape(-1, 2)
    return float(np.abs(n[:, 0]).max()), float(np.abs(n[:, 1]).max())


def project_to_image(calib: CameraCalib, pts_vehicle: np.ndarray, min_depth: float = 0.5):
    """Project vehicle-frame points into the image.

    Returns (uv (M, 2), depth (M,), keep (N,) bool) where keep marks points in front of
    the camera and inside the image. Rays outside the lens field of view are dropped
    before distortion, otherwise strong barrel distortion folds them back into the image.
    """
    T = calib.T_cam_from_vehicle
    pc = np.asarray(pts_vehicle, np.float64) @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    keep = z > min_depth
    bx, by = _fov_bounds(calib)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep &= (np.abs(pc[:, 0] / z) <= bx) & (np.abs(pc[:, 1] / z) <= by)
    if not keep.any():
        return np.empty((0, 2)), np.empty(0), keep
    uv, _ = cv2.projectPoints(pc[keep], np.zeros(3), np.zeros(3), calib.K, calib.dist)
    uv = uv.reshape(-1, 2)
    w, h = calib.image_size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    idx = np.flatnonzero(keep)
    keep[idx[~inside]] = False
    return uv[inside], z[keep], keep
