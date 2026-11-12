"""Raw VF clip -> standard clip (frame index per camera, egomotion, calibration, quality) for train samples.

Images are not copied: the loader reads the raw JPGs through the index.

Usage: python scripts/prep_clip.py RAW_CLIP_DIR [--out ../data/processed] [--config configs/prep.yaml]
                                   [--cameras CAM_P_F CAM_P_L] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("../data/processed"))
    ap.add_argument("--config", type=Path, default=Path("configs/prep.yaml"))
    ap.add_argument("--cameras", nargs="+")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    start = time.perf_counter()
    out = convert_clip(args.raw_dir, args.out, PrepConfig.from_yaml(args.config), args.cameras,
                       overwrite=args.overwrite)
    took = time.perf_counter() - start

    meta = json.loads((out / "meta.json").read_text())
    intervals = json.loads((out / "quality.json").read_text())["intervals"]
    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"{out}  ({took:.1f} s, {size_mb:.1f} MB)")
    print(f"cameras: {meta['frames']}")
    print(f"duration {meta['duration_us'] / 1e6:.2f} s, nav_clock_offset {meta['nav_clock_offset_s']:+.3f} s")
    print(f"quality intervals: {len(intervals)}")
    for iv in intervals:
        print(f"  {iv['kind']:<15} {iv.get('camera', ''):<9} {iv['start_us'] / 1e6:7.3f} - {iv['end_us'] / 1e6:7.3f} s")


if __name__ == "__main__":
    main()
