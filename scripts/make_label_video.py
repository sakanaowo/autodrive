"""Raw camera video with a large clock, for labeling events by eye (no detections drawn,
so labels are not biased by the tagger). Also writes an empty label template.

Usage: python scripts/make_label_video.py CLIP_DIR [--camera CAM_P_F] [--out outputs/label_video]
                                          [--labels data/labels] [--scale 0.5]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from tagdrive.data import FrameSource

TEMPLATE = """\
# Human labels for one clip (times in seconds from the first CAM_P_F frame, as shown in the label video).
# Definitions (assumptions agreed 2026-11-09, mentor not asked yet):
#   cut_in   a car / bus / truck (not motorcycles, for now) ahead (within ~25 m) moves into the ego lane, from the next
#            lane or from a side road, and stays in it at least ~0.8 s.
#   start_s  when it starts moving sideways toward the ego lane (or turns the blinker on), Alpamayo-R1 Tab. 3.
#            Already moving when it first appears? use that time and add  start_observed: false
#   enter_s  (optional) when the middle of its bottom crosses the ego-lane border
#   end_s    when the whole vehicle is inside the ego lane
#   cls, side, note: optional (side = where it comes from: left / right)
clip_id: {clip_id}
labels: []
#  - {{tag: cut_in, start_s: 0.0, enter_s: 0.0, end_s: 0.0, cls: car, side: right, note: ""}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--camera", default="CAM_P_F")
    ap.add_argument("--out", type=Path, default=Path("outputs/label_video"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    clip_id = args.clip_dir.name
    src = FrameSource(args.clip_dir / "CAMERA" / args.camera)
    times = src.timestamps()
    fps = (len(times) - 1) / (times[-1] - times[0])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{clip_id}_{args.camera}.mp4"
    writer = None
    for t, img in src:
        h, w = img.shape[:2]
        size = (int(w * args.scale), int(h * args.scale))
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        small = cv2.resize(img, size)
        cv2.rectangle(small, (0, 0), (260, 60), (0, 0, 0), -1)
        cv2.putText(small, f"t={t:6.2f}s", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
        writer.write(small)
    writer.release()
    print(f"video {path}  ({len(times)} frames, {fps:.1f} fps)")

    args.labels.mkdir(parents=True, exist_ok=True)
    label_file = args.labels / f"{clip_id}.yaml"
    if label_file.exists():
        print(f"labels {label_file} already exists, not overwritten")
    else:
        label_file.write_text(TEMPLATE.format(clip_id=clip_id))
        print(f"template {label_file}")


if __name__ == "__main__":
    main()
