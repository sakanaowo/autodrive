"""Write phase 2 train samples from the reviewed CoC traces of a CoC run (tagdrive.train.phase2).

Usage: python scripts/export_phase2.py --coc-run ../data/coc/<run> PREPARED_CLIP_DIR [...] --out ../data/samples/phase2
"""

from __future__ import annotations

import argparse
import json
import time

from tagdrive.train.export import read_samples
from tagdrive.train.phase2 import export_phase2
from tagdrive.train.tokens import DEFAULT_CONFIG


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", help="prepared clip folders (tagdrive.prep output)")
    ap.add_argument("--coc-run", required=True, help="CoC run folder with cot_*.yaml and review.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", nargs="+", help="default: all cameras of each clip")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Alpamayo 2 checkpoint config.json")
    args = ap.parse_args()

    start = time.time()
    meta = export_phase2(args.coc_run, args.clips, args.out, args.cameras, args.config)
    _, records = read_samples(args.out)
    for r in records:
        print(f"{r['clip_id'][:13]} {r['t0_us'] / 1e6:6.2f} s  {r['cot']}")
    for s in meta["skipped"]:
        print(f"{s['clip_id'][:13]} {s['t0_us'] / 1e6:6.2f} s  skipped: {s['reason']}")
    print(json.dumps({cid: c["num_samples"] for cid, c in meta["clips"].items()}, indent=1))
    print(f"{meta['num_samples']} samples, {len(meta['skipped'])} skipped, {time.time() - start:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
