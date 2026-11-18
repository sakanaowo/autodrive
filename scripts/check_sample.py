"""Visual check of train samples from a prepared clip (task 4.2 of vf-dataset-prep).

For each t0 writes <clip>/checks/sample_<t0>s.png:
- the camera image at t0 with the past (blue) and future (orange) trajectory drawn on the road;
- the trajectory seen from above, in the vehicle frame at t0;
- speed over the clip with the sample windows shaded;
and frames_<t0>s.png, the num_frames input images of that camera.
Also prints the number of valid t0 and the time one sample takes to load.

Usage: python scripts/check_sample.py PREPARED_CLIP_DIR --t0 3.0 6.0 10.0 [--camera CAM_P_F]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tagdrive.data.calib import camera_calib_from_period
from tagdrive.data.lidar import project_to_image
from tagdrive.prep.sample import InvalidSample, PreparedClip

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


def check(pc: PreparedClip, calib, t0_us: int, camera: str, out_dir: Path) -> float:
    start = time.perf_counter()
    s = pc.sample(t0_us, cameras=[camera])
    took = time.perf_counter() - start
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
    fig.savefig(out_dir / f"sample_{t0_s:.1f}s.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    frames = s["image_frames"][0]
    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 3.4))
    for ax, img, ts in zip(axes, frames, s["absolute_timestamps"][0]):
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(f"t0 {(ts - t0_us) / 1e6:+.3f} s")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / f"frames_{t0_s:.1f}s.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return took


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--t0", type=float, nargs="+", default=[3.0, 6.0, 10.0])
    ap.add_argument("--camera", default="CAM_P_F")
    args = ap.parse_args()

    pc = PreparedClip(args.clip_dir)
    calib = camera_calib_from_period(json.loads((pc.dir / "calibration.json").read_text()), args.camera, 0.0)
    out_dir = pc.dir / "checks"
    out_dir.mkdir(exist_ok=True)

    valid = pc.valid_t0s(cameras=[args.camera])
    valid_all = pc.valid_t0s()
    print(f"valid t0 (step 0.1 s): {len(valid)} with {args.camera}, {len(valid_all)} with all cameras; "
          f"range {valid[0] / 1e6:.1f}-{valid[-1] / 1e6:.1f} s")
    for t0 in args.t0:
        try:
            took = check(pc, calib, int(round(t0 * 1e6)), args.camera, out_dir)
            print(f"t0 {t0:.1f} s: {out_dir / f'sample_{t0:.1f}s.png'}  (load {took:.2f} s)")
        except InvalidSample as e:
            print(f"t0 {t0:.1f} s: invalid ({e})")
    start = time.perf_counter()
    pc.sample(int(valid_all[len(valid_all) // 2]))
    print(f"one sample with all {len(pc.cameras)} cameras: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
