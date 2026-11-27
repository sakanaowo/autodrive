"""Write phase 1 train samples of prepared clips (tagdrive.train.export).

Usage: python scripts/export_phase1.py PREPARED_CLIP_DIR [...] --out ../data/samples/phase1 [--cameras CAM_P_F ...]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from tagdrive.train.export import export_phase1, read_samples
from tagdrive.train.tokens import DEFAULT_CONFIG


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", help="prepared clip folders (tagdrive.prep output)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", nargs="+", help="default: all cameras of each clip")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Alpamayo 2 checkpoint config.json")
    args = ap.parse_args()

    start = time.time()
    meta = export_phase1(args.clips, args.out, args.cameras, args.config)
    _, records = read_samples(args.out)
    err = np.array([r["checks"]["future_xy_err_max_m"] for r in records])
    sat = sum(r["checks"]["saturated_tokens"] for r in records)
    print(json.dumps({cid: c["num_samples"] for cid, c in meta["clips"].items()}, indent=1))
    print(f"{meta['num_samples']} samples in {time.time() - start:.1f} s -> {args.out}")
    if len(err):
        print(f"decoded future vs real (xy, max per sample): median {np.median(err):.3f} m, max {err.max():.3f} m; "
              f"saturated tokens: {sat}")


if __name__ == "__main__":
    main()
