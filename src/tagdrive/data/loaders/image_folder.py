"""Loader for a VF clip folder:

<clip_id>/                     # name starts with YYYYMMDD_
  CAMERA/<camera>/<sec>-<nsec>.jpg
  LIDAR/LIDAR_TOP/<sec>-<nsec>.laz
  Calibration_params/*_Intrinsics.json, *_Extrinsics_By_Dates.json
  OTHERS/NAV/<sec>-<nsec>.csv  (optional, ego motion)
"""

from __future__ import annotations

import re
from datetime import date as Date
from pathlib import Path

import numpy as np

from ..calib import load_camera_calib, load_sensor_extrinsic
from ..clip import Clip
from ..frames import FrameSource
from ..nav import load_nav_ego

_DATE = re.compile(r"^(\d{4})(\d{2})(\d{2})_")
_VEHICLE = re.compile(r"^\d{8}_\d{4}_([A-Za-z0-9]+(?:_\d{2})?)(?:_|$)")


def clip_date(clip_dir: Path) -> Date:
    m = _DATE.match(Path(clip_dir).name)
    if not m:
        raise ValueError(f"clip folder name must start with YYYYMMDD_: {Path(clip_dir).name}")
    return Date(int(m.group(1)), int(m.group(2)), int(m.group(3)))


def clip_vehicle(clip_id: str) -> str | None:
    match = _VEHICLE.match(clip_id)
    return match[1] if match else None


def estimate_clip_ground_z(clip_dir, day: Date, n_frames: int = 10, sensor: str = "LIDAR_TOP") -> float:
    """Median of per-frame ground estimates over up to n_frames evenly spaced LiDAR sweeps."""
    from ..lidar import estimate_ground_z, read_laz, to_vehicle

    clip_dir = Path(clip_dir)
    files = sorted((clip_dir / "LIDAR" / sensor).glob("*.laz"))
    if not files:
        raise FileNotFoundError(f"no .laz in {clip_dir / 'LIDAR' / sensor}; pass ground_z explicitly")
    T = load_sensor_extrinsic(clip_dir / "Calibration_params", day, sensor)
    pick = np.unique(np.linspace(0, len(files) - 1, min(n_frames, len(files))).round().astype(int))
    return float(np.median([estimate_ground_z(to_vehicle(read_laz(files[i]), T)) for i in pick]))


def load(clip_dir, camera: str = "CAM_P_F", ground_z: float | None = None) -> Clip:
    """Clip with frames, camera calibration and, if OTHERS/NAV exists, ego motion over the frames."""
    clip_dir = Path(clip_dir)
    day = clip_date(clip_dir)
    if ground_z is None:
        ground_z = estimate_clip_ground_z(clip_dir, day)
    calib = load_camera_calib(clip_dir / "Calibration_params", camera, day, ground_z)
    front = FrameSource(clip_dir / "CAMERA" / camera)
    ego = None
    nav_files = sorted((clip_dir / "OTHERS" / "NAV").glob("*.csv"))
    if nav_files:
        ego = load_nav_ego(nav_files[0], t0_epoch=front.t0_epoch, t_end=float(front.timestamps()[-1]))
    return Clip(clip_id=clip_dir.name, front=front, calib=calib, ego=ego)
