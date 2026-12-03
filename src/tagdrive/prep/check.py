"""Visual checks of a standard clip (pipeline step T1, `checks/`):

- `plot_sample`: a train sample at t0 drawn on the camera image (future path on the road), the trajectory seen
  from above, speed over the clip with the sample windows; and the input frames of that camera;
- `plot_calib`: LiDAR points (colored by depth) and the assumed ego-lane lines projected into the camera,
  to check the calibration by eye.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tagdrive.data.calib import camera_calib_from_period, load_sensor_extrinsic
from tagdrive.data.lidar import project_to_image, read_laz, to_vehicle
from tagdrive.data.loaders import image_folder
from tagdrive.viz import draw_lane

from .sample import PreparedClip

HALF_WIDTH_M = 0.9  # drawn band around the path, about half the car width


def _band(xyz: np.ndarray) -> list[np.ndarray]:
    """Centre line and left/right edges of the path, offset sideways along the heading."""
    d = np.gradient(xyz[:, :2], axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    edges = [xyz.copy(), xyz.copy(), xyz.copy()]
    edges[1][:, :2] += HALF_WIDTH_M * n
    edges[2][:, :2] -= HALF_WIDTH_M * n
    return edges


def draw_path(ax, calib, xyz, color, label):
    for k, line in enumerate(_band(xyz)):
        uv, _, _ = project_to_image(calib, line)
        if len(uv) > 1:
            ax.plot(uv[:, 0], uv[:, 1], color=color, lw=2.5 if k == 0 else 1.2,
                    ls="-" if k == 0 else "--", label=label if k == 0 else None)


def plot_sample(pc: PreparedClip, t0_us: int, camera: str, out_dir: Path) -> list[Path]:
    """-> [sample_<t0>s.png, frames_<t0>s.png]. Raises InvalidSample for an invalid t0."""
    calib = camera_calib_from_period(json.loads((pc.dir / "calibration.json").read_text()), camera, 0.0)
    s = pc.sample(t0_us, cameras=[camera])
    t0_s = t0_us / 1e6

    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
    ax_img, ax_bev, ax_v = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    ax_img.imshow(s["image_frames"][0, -1].transpose(1, 2, 0))
    draw_path(ax_img, calib, s["ego_future_xyz"], "tab:orange", "future 6.4 s (answer)")
    ax_img.set_title(f"{camera} at t0 = {t0_s:.1f} s")
    ax_img.legend(loc="upper right")
    ax_img.axis("off")

    h, f = s["ego_history_xyz"], s["ego_future_xyz"]
    ax_bev.plot(-h[:, 1], h[:, 0], ".-", color="tab:blue", label="past 1.5 s (input)")
    ax_bev.plot(-f[:, 1], f[:, 0], ".-", color="tab:orange", label="future 6.4 s (answer)")
    ax_bev.plot(0, 0, "k^", ms=10, label="ego at t0")
    ax_bev.set_xlabel("right (m)")
    ax_bev.set_ylabel("forward (m)")
    ax_bev.set_aspect("equal", adjustable="datalim")
    ax_bev.grid(alpha=0.3)
    ax_bev.legend(fontsize=8)
    ax_bev.set_title("trajectory in the vehicle frame at t0")

    ego = pd.read_parquet(pc.dir / "egomotion.parquet")
    t = ego["t_us"] / 1e6
    ax_v.plot(t, np.hypot(ego["vx"], ego["vy"]), color="k", lw=1)
    ax_v.axvspan(t0_s - 1.5, t0_s, color="tab:blue", alpha=0.25, label="past window")
    ax_v.axvspan(t0_s, t0_s + 6.4, color="tab:orange", alpha=0.25, label="future window")
    for ts in s["absolute_timestamps"][0] / 1e6:
        ax_v.axvline(ts, color="tab:green", lw=1)
    ax_v.axvspan(0, pc.meta["duration_us"] / 1e6, color="gray", alpha=0.08, label="camera coverage")
    ax_v.set_xlim(-1, pc.meta["duration_us"] / 1e6 + 7)
    ax_v.set_xlabel("clip time (s); green = image times")
    ax_v.set_ylabel("speed (m/s)")
    ax_v.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    sample_png = out_dir / f"sample_{t0_s:.1f}s.png"
    fig.savefig(sample_png, dpi=110, bbox_inches="tight")
    plt.close(fig)

    frames = s["image_frames"][0]
    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 3.4))
    for ax, img, ts in zip(axes, frames, s["absolute_timestamps"][0]):
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(f"t0 {(ts - t0_us) / 1e6:+.3f} s")
        ax.axis("off")
    fig.tight_layout()
    frames_png = out_dir / f"frames_{t0_s:.1f}s.png"
    fig.savefig(frames_png, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return [sample_png, frames_png]


def lidar_files(raw_dir: Path, sensor: str = "LIDAR_TOP") -> tuple[list[Path], np.ndarray]:
    """LiDAR sweeps of a raw clip and their epoch times (s)."""
    files = sorted((raw_dir / "LIDAR" / sensor).glob("*.laz"))
    stamps = []
    for f in files:
        s, ns = re.match(r"(\d+)-(\d+)", f.stem).groups()
        stamps.append(int(s) + int(ns) * 1e-9)
    return files, np.array(stamps)


def draw_lidar(img, uv, depth, max_depth=40.0):
    colors = cv2.applyColorMap(
        (255 * np.clip(depth / max_depth, 0, 1)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO
    ).reshape(-1, 3)
    for (u, v), c in zip(uv.astype(int), colors):
        cv2.circle(img, (int(u), int(v)), 2, tuple(int(x) for x in c), -1)


def plot_calib(raw_dir: Path, times_s, out_dir: Path, camera: str = "CAM_P_F",
               lane_half_width: float = 1.75) -> tuple[list[Path], dict]:
    """calib_<t>s.jpg per time (seconds from the first frame of `camera`) -> (files, facts for checks)."""
    clip = image_folder.load(raw_dir, camera)
    calib = clip.calib
    files, stamps = lidar_files(raw_dir)
    T_lidar = load_sensor_extrinsic(raw_dir / "Calibration_params", image_folder.clip_date(raw_dir))
    out, facts = [], {"camera": camera, "ground_z_lidar_m": round(float(calib.ground_z), 4), "times": []}
    for t_req in times_s:
        t, img = clip.front.nearest(t_req)
        epoch = clip.front.t0_epoch + t
        j = int(np.abs(stamps - epoch).argmin())
        uv, depth, _ = project_to_image(calib, to_vehicle(read_laz(files[j]), T_lidar))
        vis = img.copy()
        draw_lidar(vis, uv, depth)
        draw_lane(vis, calib, lane_half_width, -lane_half_width)
        path = out_dir / f"calib_{t:.1f}s.jpg"
        cv2.imwrite(str(path), vis)
        out.append(path)
        facts["times"].append({"t_s": round(float(t), 3), "lidar_dt_ms": round(1000 * (stamps[j] - epoch), 1),
                               "points_in_image": int(len(uv))})
    return out, facts
