"""Synthetic calibration / clip builders shared by tests (no mentor data)."""

import json

import cv2
import numpy as np

K = np.array([[1842.5, 0.0, 953.8], [0.0, 1842.3, 780.7], [0.0, 0.0, 1.0]])
DIST_CAM_P_F = np.array([-0.494617, 0.254457, -0.002633, -0.001096, -0.078763])
CENTER = np.array([1.0, 0.0, 1.8])  # vehicle frame: x forward, y left, z up
LIDAR_POS = np.array([0.9, 0.0, 1.9])


def forward_extrinsic(center=CENTER):
    """vehicle -> camera for a camera looking along +x (OpenCV camera axes)."""
    R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ center
    return T


def lidar_extrinsic(pos=LIDAR_POS):
    """sensor -> vehicle, no rotation."""
    T = np.eye(4)
    T[:3, 3] = pos
    return T


def project(calib, pts_vehicle):
    T = calib.T_cam_from_vehicle
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    uv, _ = cv2.projectPoints(np.asarray(pts_vehicle, np.float64), rvec, T[:3, 3], calib.K, calib.dist)
    return uv.reshape(-1, 2)


def write_calib_dir(d):
    d.mkdir(parents=True, exist_ok=True)
    intr = {
        "CAM_P_F": {
            "image_height": 1536,
            "image_width": 1920,
            "camera_matrix": K.tolist(),
            "distortion_coefficients": DIST_CAM_P_F.tolist(),
        }
    }
    extr = {
        "vehicle": "VF6_01",
        "date_format": "YYYY-MM-DD",
        "interval": "[valid_from, valid_to)",
        "sensor_offset": {"CAM_P_F": -33.33},
        "periods": [
            {"id": "old", "valid_from": "2026-01-01", "valid_to": "2026-02-28",
             "extrinsics": {"CAM_P_F": (np.eye(4) * 2).tolist(), "LIDAR_TOP": (np.eye(4) * 2).tolist()}},
            {"id": "new", "valid_from": "2026-02-28", "valid_to": "2026-03-20",
             "extrinsics": {"CAM_P_F": forward_extrinsic().tolist(), "LIDAR_TOP": lidar_extrinsic().tolist()}},
        ],
    }
    (d / "VF6_01_Intrinsics.json").write_text(json.dumps(intr))
    (d / "VF6_01_Extrinsics_By_Dates.json").write_text(json.dumps(extr))
    return d


def ground_scene(ground_z=-0.3, seed=0):
    """Vehicle-frame points: road plane, a car ahead, a wall and a few low outliers."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(-20, 20, 0.25), np.arange(-8, 8, 0.25))
    road = np.c_[gx.ravel(), gy.ravel(), ground_z + rng.normal(0, 0.01, gx.size)]
    car = np.c_[rng.uniform(8, 12, 3000), rng.uniform(-1, 1, 3000), rng.uniform(ground_z + 0.2, ground_z + 1.5, 3000)]
    wall = np.c_[rng.uniform(-20, 20, 3000), np.full(3000, 6.0), rng.uniform(ground_z, ground_z + 3, 3000)]
    low = np.c_[rng.uniform(4, 14, 5), rng.uniform(-2, 2, 5), np.full(5, ground_z - 0.8)]
    return np.vstack([road, car, wall, low])


def write_laz(path, pts_sensor):
    import laspy

    las = laspy.LasData(laspy.LasHeader(point_format=0, version="1.2"))
    las.header.scales = [0.001, 0.001, 0.001]
    las.header.offsets = [0.0, 0.0, 0.0]
    las.x, las.y, las.z = pts_sensor[:, 0], pts_sensor[:, 1], pts_sensor[:, 2]
    las.write(str(path))


def write_jpg(path, value=0, size=(8, 8)):
    cv2.imwrite(str(path), np.full((size[1], size[0], 3), value, np.uint8))
