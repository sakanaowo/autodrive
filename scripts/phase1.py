"""Block `phase1` (học lái) of the pipeline: P1.1 samples, ... Output: data/pipeline/<run>/phase1/.

Usage:
  python scripts/phase1.py all --run 2026-11-26_smoke [--overwrite]
  python scripts/phase1.py p1.1 --run 2026-11-26_smoke --pack-ids ../data/runs/stage1/samples.txt

Needs the preprocess block of the same run (T1; T4 in mode full). Steps refuse to write over existing output
unless --overwrite.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tagdrive.pipeline import default_data_root, open_run
from tagdrive.pipeline.phase1 import FUNCS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=[*FUNCS, "all"])
    ap.add_argument("--run", required=True, help="<YYYY-MM-DD>_<full|smoke>[_b..]")
    ap.add_argument("--data", type=Path, default=default_data_root(), help="VF/data (default: $TAGDRIVE_DATA)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--pack-ids", type=Path, help="p1.1: samples.txt of a reused train run; the pack holds those")
    args = ap.parse_args()

    run = open_run(args.data, args.run)
    print(f"run {run.run_id} (mode {run.mode}), {len(run.clips)} clip -> {run.path}")
    steps = list(FUNCS) if "all" in args.steps else args.steps
    for name in [s for s in FUNCS if s in steps]:  # always in pipeline order
        kw = {"overwrite": args.overwrite}
        if name == "p1.1":
            kw["pack_ids"] = args.pack_ids
        FUNCS[name](run, **kw)
    print(f"README: {run.path / 'README.md'}")


if __name__ == "__main__":
    main()
