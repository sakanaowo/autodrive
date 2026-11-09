"""Check camera calibration of one clip against LiDAR.

- prints the ground height estimated from LiDAR;
- saves, for each requested time, the image with LiDAR points (colored by depth) and
  the assumed ego-lane lines (|y| = lane_half_width) projected from the ground plane;
- with --detect: runs YOLO and compares, per vehicle, the forward distance given by the
  bottom of its box on the ground plane with the distance of LiDAR points inside the box.

Usage: python scripts/check_calib.py CLIP_DIR [--camera CAM_P_F] [--times 4 6 8] [--detect]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from tagdrive.data.calib import image_to_ground, load_lidar_extrinsic
from tagdrive.data.lidar import project_to_image, read_laz, to_vehicle
from tagdrive.data.loaders import image_folder

VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}


def lidar_files(clip_dir: Path) -> tuple[list[Path], np.ndarray]:
    files = sorted((clip_dir / "LIDAR" / "LIDAR_TOP").glob("*.laz"))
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


def draw_lane(img, calib, half_width, xs=np.arange(4.0, 30.0, 0.5)):
    for y in (-half_width, half_width):
        pts = np.c_[xs, np.full_like(xs, y), np.full_like(xs, calib.ground_z)]
        uv, _, _ = project_to_image(calib, pts)
        if len(uv) > 1:
            cv2.polylines(img, [uv.astype(np.int32)], False, (0, 255, 0), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--camera", default="CAM_P_F")
    ap.add_argument("--times", type=float, nargs="+", default=[4.0, 6.0, 8.0])
    ap.add_argument("--ground-z", type=float, default=None)
    ap.add_argument("--lane-half-width", type=float, default=1.75)
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--model", default="experiments/yolo11s.pt")
    ap.add_argument("--out", type=Path, default=Path("outputs/check_calib"))
    args = ap.parse_args()

    clip = image_folder.load(args.clip_dir, args.camera, args.ground_z)
    calib = clip.calib
    print(f"clip {clip.clip_id}\ncamera {calib.name} center (vehicle) {calib.center.round(3)}")
    print(f"ground_z {calib.ground_z:.3f} m ({'given' if args.ground_z is not None else 'LiDAR'})")

    files, stamps = lidar_files(args.clip_dir)
    T_lidar = load_lidar_extrinsic(args.clip_dir / "Calibration_params", image_folder.clip_date(args.clip_dir))
    out = args.out / clip.clip_id
    out.mkdir(parents=True, exist_ok=True)
    model = None
    if args.detect:
        from ultralytics import YOLO

        model = YOLO(args.model)

    for t_req in args.times:
        t, img = clip.front.nearest(t_req)
        epoch = clip.front.t0_epoch + t
        j = int(np.abs(stamps - epoch).argmin())
        pts = to_vehicle(read_laz(files[j]), T_lidar)
        uv, depth, keep = project_to_image(calib, pts)
        vis = img.copy()
        draw_lidar(vis, uv, depth)
        draw_lane(vis, calib, args.lane_half_width)
        print(f"\nt {t:.2f} s  lidar sweep dt {1000 * (stamps[j] - epoch):+.0f} ms  points in image {len(uv)}")

        if model is not None:
            res = model.predict(img, classes=list(VEHICLE_CLASSES), conf=0.4, verbose=False)[0]
            pts_in = pts[keep]
            print("  cls    box(x1,y1,x2,y2)          cam x_fwd  y_lat | lidar x_fwd  n   | err")
            for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
                g = image_to_ground(calib, [[(x1 + x2) / 2, y2]])[0]
                # shrink the box a bit so background through the edges counts less
                mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
                inb = (uv[:, 0] > x1 + mx) & (uv[:, 0] < x2 - mx) & (uv[:, 1] > y1 + my) & (uv[:, 1] < y2 - my)
                inb &= pts_in[:, 2] > calib.ground_z + 0.2  # drop road points seen through the box
                n = int(inb.sum())
                lid = float(np.percentile(pts_in[inb, 0], 20)) if n >= 5 else float("nan")
                err = (g[0] - lid) / lid if n >= 5 else float("nan")
                color = (0, 0, 255) if np.isfinite(err) and abs(err) > 0.15 else (255, 255, 255)
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(vis, f"cam {g[0]:.1f} lidar {lid:.1f}", (int(x1), int(y1) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                print(f"  {VEHICLE_CLASSES[c]:6s} ({x1:4.0f},{y1:4.0f},{x2:4.0f},{y2:4.0f})  "
                      f"{g[0]:7.2f} {g[1]:6.2f} | {lid:7.2f} {n:5d} | {100 * err:+5.0f}%")
        path = out / f"t{t:05.2f}.jpg"
        cv2.imwrite(str(path), vis)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
