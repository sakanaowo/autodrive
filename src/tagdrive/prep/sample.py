"""Train samples at t0 from a standard clip, keyed like alpamayo2's load_physical_aiavdataset.

Times are clip microseconds (t_us, 0 = first camera frame). A sample at t0 holds:
- num_history_steps poses ending at t0 and num_future_steps poses after it, `time_step` apart,
  in the vehicle frame at t0 (x forward, y left, z up);
- num_frames images per camera at t0 - (num_frames - 1) * time_step ... t0: the latest raw JPG at or
  before each time, as physical_ai_av's VideoReader picks frames (cameras record at ~30 Hz; only
  these frames are read).

Time keys follow load_physical_aiavdataset: absolute_timestamps are frame times (clip us),
relative_timestamps are seconds from camera_tmin (the earliest selected frame). No batch dimensions.

A t0 is rejected (InvalidSample) when the trajectory window leaves the egomotion, an image time
falls outside a camera's frames, or a flagged quality interval touches the window: NAV and speed
intervals over the whole trajectory window, camera gaps over the image window of the requested cameras.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from tagdrive.data.clip import EgoMotion

from . import quality
from .egomotion import interpolate


class InvalidSample(ValueError):
    pass


def to_t0_frame(xyz: np.ndarray, rot: Rotation, i0: int) -> tuple[np.ndarray, np.ndarray]:
    """Poses relative to pose i0: xyz_local = R0^-1 (xyz - xyz0), rot_local = R0^-1 R (as matrices)."""
    r0_inv = rot[i0].inv()
    return r0_inv.apply(xyz - xyz[i0]), (r0_inv * rot).as_matrix()


class PreparedClip:
    """A standard clip folder written by tagdrive.prep.convert."""

    def __init__(self, clip_dir: str | Path):
        self.dir = Path(clip_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.intervals = json.loads((self.dir / "quality.json").read_text())["intervals"]
        ego = pd.read_parquet(self.dir / "egomotion.parquet")
        self.ego_t = ego["t_us"].to_numpy()
        self.ego_xyz = ego[["x", "y", "z"]].to_numpy()
        self.ego_rot = Rotation.from_quat(ego[["qx", "qy", "qz", "qw"]].to_numpy())
        self.ego_v = ego[["vx", "vy", "vz"]].to_numpy()  # ENU velocity (m/s)
        self.cameras: list[str] = self.meta["cameras"]
        self.source = Path(os.path.normpath(self.dir / self.meta["source_dir"]))  # relative to the clip folder
        stamps = {cam: pd.read_parquet(self.dir / "camera" / f"{cam}.timestamps.parquet") for cam in self.cameras}
        self.frame_t = {cam: ts["t_us"].to_numpy() for cam, ts in stamps.items()}
        self.frame_name = {cam: ts["src_name"].tolist() for cam, ts in stamps.items()}

    def read_image(self, camera: str, frame_idx: int) -> np.ndarray:
        """RGB image (H, W, 3) uint8 of one raw frame."""
        path = self.source / "CAMERA" / camera / self.frame_name[camera][frame_idx]
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"cannot read {path} (source_dir moved? re-run the converter)")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _times(t0_us, num_history_steps, num_future_steps, time_step, num_frames):
        step = int(round(time_step * 1_000_000))
        hist = t0_us + step * np.arange(-(num_history_steps - 1), 1)
        fut = t0_us + step * np.arange(1, num_future_steps + 1)
        img = t0_us + step * np.arange(-(num_frames - 1), 1)
        return hist, fut, img

    def check(self, t0_us: int, cameras: list[str], num_history_steps: int = 16, num_future_steps: int = 64,
              time_step: float = 0.1, num_frames: int = 4) -> None:
        """Raise InvalidSample with the reason when t0 cannot give a sample."""
        hist, fut, img = self._times(t0_us, num_history_steps, num_future_steps, time_step, num_frames)
        if hist[0] < self.ego_t[0] or fut[-1] > self.ego_t[-1]:
            raise InvalidSample(f"t0 {t0_us} us: trajectory window outside egomotion")
        for cam in cameras:
            ft = self.frame_t[cam]
            if img[0] < ft[0] or img[-1] > ft[-1]:
                raise InvalidSample(f"t0 {t0_us} us: image window outside {cam} camera frames")
        motion = [iv for iv in self.intervals if "camera" not in iv]
        gaps = [iv for iv in self.intervals if "camera" in iv]
        for ivs, start, end, cams in [(motion, hist[0], fut[-1], []), (gaps, img[0], img[-1], cameras)]:
            hit = [iv for iv in ivs if quality.overlaps([iv], start, end, cams)]
            if hit:
                raise InvalidSample(f"t0 {t0_us} us: window touches {hit[0]['kind']} {hit[0]}")

    def valid_t0s(self, step_us: int = 100_000, cameras: list[str] | None = None, **window) -> np.ndarray:
        cameras = cameras or self.cameras
        valid = []
        for t0 in range(0, int(self.meta["duration_us"]) + 1, step_us):
            try:
                self.check(t0, cameras, **window)
                valid.append(t0)
            except InvalidSample:
                pass
        return np.array(valid, dtype=np.int64)

    def sample(self, t0_us: int, cameras: list[str] | None = None, num_history_steps: int = 16,
               num_future_steps: int = 64, time_step: float = 0.1, num_frames: int = 4,
               with_images: bool = True) -> dict[str, Any]:
        """Sample at t0. `image_frame_idx` / `image_files` (relative to `source_dir`) always come with it;
        `with_images=False` skips reading the JPGs and leaves out `image_frames`."""
        cameras = cameras or self.cameras
        window = dict(num_history_steps=num_history_steps, num_future_steps=num_future_steps,
                      time_step=time_step, num_frames=num_frames)
        self.check(t0_us, cameras, **window)
        hist, fut, img = self._times(t0_us, **window)

        xyz, rot = interpolate(self.ego_t, self.ego_xyz, self.ego_rot, np.concatenate([hist, fut]))
        loc_xyz, loc_rot = to_t0_frame(xyz, rot, i0=num_history_steps - 1)

        frames, abs_t, frame_idx = [], [], []
        for cam in cameras:
            ft = self.frame_t[cam]
            idx = np.searchsorted(ft, img, side="right") - 1
            if with_images:
                frames.append(np.stack([self.read_image(cam, int(i)) for i in idx]).transpose(0, 3, 1, 2))
            abs_t.append(ft[idx])
            frame_idx.append(idx)
        abs_t = np.array(abs_t, dtype=np.int64)
        frame_idx = np.array(frame_idx, dtype=np.int64)
        files = [[f"CAMERA/{cam}/{self.frame_name[cam][int(i)]}" for i in row] for cam, row in zip(cameras, frame_idx)]
        camera_tmin = int(abs_t.min())

        h = num_history_steps
        out = {
            "image_frames": np.stack(frames) if with_images else None,
            "camera_names": list(cameras),
            "image_frame_idx": frame_idx,
            "image_files": files,
            "ego_t0_relative": (t0_us - camera_tmin) * 1e-6,
            "ego_t0_frame_idx": num_frames - 1,
            "ego_history_tvals": np.arange(-num_history_steps + 1, 1, dtype=np.float32) * np.float32(time_step),
            "ego_history_xyz": loc_xyz[:h],
            "ego_history_rot": loc_rot[:h],
            "ego_future_tvals": np.arange(1, num_future_steps + 1, dtype=np.float32) * np.float32(time_step),
            "ego_future_xyz": loc_xyz[h:],
            "ego_future_rot": loc_rot[h:],
            "relative_timestamps": ((abs_t - camera_tmin) * 1e-6).astype(np.float32),
            "absolute_timestamps": abs_t,
            "camera_tmin": camera_tmin,
            "t0_us": int(t0_us),
            "clip_id": self.meta["clip_id"],
        }
        if not with_images:
            del out["image_frames"]
        return out


def load_sample(clip_dir: str | Path, t0_us: int, cameras: list[str] | None = None, **window) -> dict[str, Any]:
    return PreparedClip(clip_dir).sample(t0_us, cameras, **window)


def valid_t0s(clip_dir: str | Path, step_us: int = 100_000, cameras: list[str] | None = None,
              **window) -> np.ndarray:
    return PreparedClip(clip_dir).valid_t0s(step_us, cameras, **window)


def ego_10hz(clip: PreparedClip, camera: str) -> EgoMotion:
    """Egomotion of the prepared clip at 10 Hz over the camera span, the input of meta-action
    (the autolabeler runs it on the clip). Times in seconds on the clip axis."""
    ft = clip.frame_t[camera]
    t_us = ft[0] + np.arange(0, ft[-1] - ft[0] + 1, 100_000)
    xyz, rot = interpolate(clip.ego_t, clip.ego_xyz, clip.ego_rot, t_us)
    fwd = rot.apply([1.0, 0.0, 0.0])
    heading = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    ego_v = np.hypot(clip.ego_v[:, 0], clip.ego_v[:, 1])
    speed = np.interp(t_us, clip.ego_t, ego_v)
    return EgoMotion(t=t_us * 1e-6, x=xyz[:, 0], y=xyz[:, 1], heading=heading, speed=speed)
