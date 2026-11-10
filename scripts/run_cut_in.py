"""Run the cut-in tagger on one clip folder.

Usage: python scripts/run_cut_in.py CLIP_DIR [--camera CAM_P_F] [--config configs/cut_in.yaml]
                                     [--ground-z Z] [--out outputs/cut_in] [--viz]
Writes OUT/<clip_id>/tags.jsonl, tracks.csv, lane.csv, run.yaml (+ lateral.png, annotated.mp4 with --viz).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from tagdrive.data.loaders import image_folder
from tagdrive.schema import write_jsonl
from tagdrive.taggers import CutInTagger


def _plain(v):
    """tuples -> lists so the run record stays plain YAML."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--camera", default="CAM_P_F")
    ap.add_argument("--config", type=Path, default=Path("configs/cut_in.yaml"))
    ap.add_argument("--ground-z", type=float, default=None, help="skip the LiDAR estimate")
    ap.add_argument("--out", type=Path, default=Path("outputs/cut_in"))
    ap.add_argument("--viz", action="store_true")
    args = ap.parse_args()

    clip = image_folder.load(args.clip_dir, args.camera, args.ground_z)
    tagger = CutInTagger.from_yaml(args.config)
    out = args.out / clip.clip_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"clip {clip.clip_id}  camera {args.camera}  frames {len(clip.front)}  ground_z {clip.calib.ground_z:.3f} m")

    t0 = time.time()
    tracks = tagger.track(clip)
    print(f"tracked {tracks['id'].nunique()} vehicles in {time.time() - t0:.1f} s")
    lane = tagger.lane(clip, tracks)
    if lane is not None:
        lane.to_csv(out / "lane.csv", index=False)
        print(f"lane ({lane['source'].iloc[0]}): left {lane['left_m'].median():+.2f} m, "
              f"right {lane['right_m'].median():+.2f} m, width {lane['width_m'].iloc[0]:.2f} m")
    tags = tagger.detect(tracks, clip.clip_id, lane)
    print(f"{len(tags)} tag(s)")

    tracks.to_csv(out / "tracks.csv", index=False)
    write_jsonl(tags, out / "tags.jsonl")
    run = {
        "tagger": tagger.source,
        "camera": args.camera,
        "ground_z": clip.calib.ground_z,
        "ground_z_source": "given" if args.ground_z is not None else "lidar",
        "config": _plain(asdict(tagger.config)),
    }
    (out / "run.yaml").write_text(yaml.safe_dump(run, sort_keys=False, allow_unicode=True))

    for g in tags:
        a = g.attributes
        print(f"  {g.tag} id {a['track_id']} ({a['cls']}, from {a['side']}): start {g.start_s:.2f}  "
              f"enter {a['enter_s']:.2f}  end {g.end_s:.2f}  conf {g.confidence:.2f}  min x {a['min_x_fwd_m']} m  "
              f"min TTC {a['min_ttc_s']} s  start seen {a['start_observed']}")

    if args.viz:
        from tagdrive.viz import plot_lateral, write_annotated

        plot_lateral(tracks, tags, tagger.config, out / "lateral.png", lane)
        write_annotated(clip, tracks, tags, tagger.config, out / "annotated.mp4", lane)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
