"""Synthetic calibration / clip builders shared by tests (no mentor data)."""

import json

import cv2
import numpy as np
import pandas as pd

K = np.array([[1842.5, 0.0, 953.8], [0.0, 1842.3, 780.7], [0.0, 0.0, 1.0]])
DIST_CAM_P_F = np.array([-0.494617, 0.254457, -0.002633, -0.001096, -0.078763])
CENTER = np.array([1.0, 0.0, 1.8])  # vehicle frame: x forward, y left, z up
LIDAR_POS = np.array([0.9, 0.0, 1.9])

# NAV extrinsic of VF6_01 (sensor -> vehicle): NAV axes right-forward-up, 0.579 m above the origin
T_VEHICLE_NAV = np.array(
    [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.579], [0.0, 0.0, 0.0, 1.0]]
)

NAV_T_ORIGIN_NS = 1_772_503_935_000_000_000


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
             "extrinsics": {"CAM_P_F": forward_extrinsic().tolist(), "LIDAR_TOP": lidar_extrinsic().tolist(),
                            "NAV": T_VEHICLE_NAV.tolist()}},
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


def write_nav(path, heading_deg=90.0, speed=10.0, seconds=6.0, hz=100.0, start_s=-2.0,
              latency_s=0.028, jitter_s=0.0, seed=0):
    """Full-column NAV log of a level drive at constant compass heading.

    GPSWeek/GPSTime tick exactly at `hz`; Timestamp (host clock, UTC) = GPS time - 18 leap s
    + logging latency + optional uniform jitter.
    """
    t = start_s + np.arange(int(seconds * hz)) / hz
    d = speed * (t - t[0])
    north, east = d * np.cos(np.radians(heading_deg)), d * np.sin(np.radians(heading_deg))
    lat = 21.0 + np.degrees(north / 6_335_000.0)
    lon = 105.8 + np.degrees(east / (6_378_137.0 * np.cos(np.radians(21.0))))
    gps_s = NAV_T_ORIGIN_NS * 1e-9 + t + 18.0 - 315_964_800.0
    week = np.floor(gps_s / 604_800.0)
    jitter = np.random.default_rng(seed).uniform(-jitter_s, jitter_s, len(t))
    ns = NAV_T_ORIGIN_NS + np.round((t + latency_s + jitter) * 1e9).astype(np.int64)
    n = len(t)
    pd.DataFrame(
        {
            "Timestamp": [f"{v // 1_000_000_000}-{v % 1_000_000_000:09d}" for v in ns],
            "GPSWeek": week.astype(int), "GPSTime": np.round(gps_s - week * 604_800.0, 3),
            "Latitude": lat, "Longitude": lon, "Altitude": np.full(n, -19.0),
            "Heading": np.full(n, heading_deg), "Pitch": 0.0, "Roll": 0.0,
            "Ve": speed * np.sin(np.radians(heading_deg)), "Vn": speed * np.cos(np.radians(heading_deg)),
            "Vu": 0.0,
            "Latitude_std": 0.02, "Longitude_std": 0.03, "Heading_std": 0.1,
        }
    ).to_csv(path, index=False)
    return path


def frame_level(i: int) -> int:
    """Gray level of synthetic camera frame i (distinct for i < 100)."""
    return 20 + 2 * (i % 100)


def frame_level_image(i: int) -> np.ndarray:
    return np.full((48, 64, 3), frame_level(i), np.uint8)


CLIP_ID = "20260303_0900_TEST"


def _stamp(ns: int) -> str:
    return f"{ns // 1_000_000_000}-{ns % 1_000_000_000:09d}"


def make_raw_clip(root, cams=("CAM_P_F", "CAM_P_L"), seconds=3.0, drop=None, speed_kmh=36.0, nav_end_s=6.0):
    """Raw VF clip: 30 Hz cameras from t = 0 (frame i has gray level frame_level(i)), NAV and VEHICLE_INFO from -2 s to nav_end_s, driving east at 10 m/s."""
    raw = root / CLIP_ID
    write_calib_dir(raw / "Calibration_params")
    drop = drop or {}
    for cam in cams:
        d = raw / "CAMERA" / cam
        d.mkdir(parents=True)
        for i in range(int(seconds * 30)):
            if i not in drop.get(cam, ()):
                cv2.imwrite(str(d / f"{_stamp(NAV_T_ORIGIN_NS + int(i * 1e9 / 30))}.jpg"), frame_level_image(i))
    (raw / "OTHERS" / "NAV").mkdir(parents=True)
    write_nav(raw / "OTHERS" / "NAV" / "nav.csv", heading_deg=90.0, speed=10.0, seconds=nav_end_s + 2.0, start_s=-2.0)
    (raw / "OTHERS" / "VEHICLE_INFO").mkdir(parents=True)
    t = NAV_T_ORIGIN_NS + (np.arange(-2.0, nav_end_s, 0.02) * 1e9).astype(np.int64)
    pd.DataFrame({"Timestamp": [_stamp(v) for v in t], "vehicle_speed": speed_kmh}).to_csv(
        raw / "OTHERS" / "VEHICLE_INFO" / "vi.csv", index=False
    )
    return raw


# --- fake OpenAI SDK (responses.create), no network ------------------------------------------------

class FakeOpenAI:
    """Returns the given output texts in order (a str, or a dict with status/text/refusal/reason)."""

    def __init__(self, outputs):
        from types import SimpleNamespace

        self._ns = SimpleNamespace
        self.outputs = list(outputs)
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        ns = self._ns
        self.calls.append(kwargs)
        out = self.outputs.pop(0)
        out = {"text": out} if isinstance(out, str) else out
        if out.get("raise"):
            raise out["raise"]
        content = [ns(type="refusal", refusal=out["refusal"])] if out.get("refusal") else \
            [ns(type="output_text", text=out.get("text", ""))]
        usage = ns(input_tokens=1000, output_tokens=200, input_tokens_details=ns(cached_tokens=0),
                   output_tokens_details=ns(reasoning_tokens=150))
        return ns(id=f"resp_{len(self.calls)}", model="gpt-6.1-terra-test", status=out.get("status", "completed"),
                  incomplete_details=ns(reason=out.get("reason")) if out.get("reason") else None, error=None,
                  output=[ns(type="message", content=content)],
                  output_text="".join(c.text for c in content if c.type == "output_text"), usage=usage)
