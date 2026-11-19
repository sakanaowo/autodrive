"""Ego meta-actions (Alpamayo CoC auto-labeling step 1) for one clip, from its NAV log.

Usage: python scripts/run_meta_action.py CLIP_DIR [--out outputs/meta_action] [--plot]
Writes OUT/<clip_id>/tags.jsonl, ego.csv (+ ego.png with --plot).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tagdrive.data.loaders import image_folder
from tagdrive.schema import write_jsonl
from tagdrive.taggers.meta_action import run_meta_action


def plot(ego, tags, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    a1.plot(ego.t, ego.speed, color="k")
    a1.set_ylabel("speed (m/s)")
    a2.plot(ego.t, np.degrees(ego.heading - ego.heading[0]), color="k")
    a2.set_ylabel("heading change (deg, left +)")
    a2.set_xlabel("t (s)")
    for g in tags:
        ax = a1 if ".long." in g.tag else a2
        ax.axvspan(g.start_s, g.end_s, alpha=0.15, color="C%d" % (hash(g.tag) % 10))
        ax.text((g.start_s + g.end_s) / 2, ax.get_ylim()[1], g.attributes["caption"], ha="center", va="top", fontsize=8)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/meta_action"))
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    clip = image_folder.load(args.clip_dir, ground_z=0.0)  # ground_z unused here
    if clip.ego is None:
        raise SystemExit("clip has no OTHERS/NAV log")
    ego = clip.ego
    tags = run_meta_action(ego, clip.clip_id)
    out = args.out / clip.clip_id
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(tags, out / "tags.jsonl")
    pd.DataFrame({"t": ego.t, "x": ego.x, "y": ego.y, "heading": ego.heading, "speed": ego.speed}).to_csv(
        out / "ego.csv", index=False)
    print(f"clip {clip.clip_id}: ego {len(ego.t)} samples @10Hz, speed {ego.speed.min():.1f}-{ego.speed.max():.1f} m/s")
    for g in tags:
        extra = ", ".join(f"{k} {v}" for k, v in g.attributes.items() if k != "caption")
        print(f"  {g.start_s:5.1f}-{g.end_s:5.1f} s  {g.tag:32s} {extra}")
    if args.plot:
        plot(ego, tags, out / "ego.png")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
