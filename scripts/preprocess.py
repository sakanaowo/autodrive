"""Block `preprocess` (tiền xử lý) of the pipeline: T1 standard clip, T2 meta-action, T3 scenario tagger (cut-in),
T3e tagger eval, T4 split (mode full only). Output: data/pipeline/<run>/preprocess/.

Usage:
  python scripts/preprocess.py all --run 2026-11-26_smoke [--clips CLIP ...] [--overwrite]
  python scripts/preprocess.py t3e --run 2026-11-26_smoke --labels-from data/labels
  python scripts/preprocess.py t1 t2 --run ...

A new run is created on first use, with --clips or else every clip in data/raw/. `all` = t1 t2 t3 t3e t4.
Steps refuse to write over existing output unless --overwrite; human label files are never overwritten.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tagdrive.pipeline import default_data_root, open_run
from tagdrive.pipeline.preprocess import FUNCS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=[*FUNCS, "all"])
    ap.add_argument("--run", required=True, help="<YYYY-MM-DD>_<full|smoke>[_b..]")
    ap.add_argument("--data", type=Path, default=default_data_root(), help="VF/data (default: $TAGDRIVE_DATA)")
    ap.add_argument("--clips", nargs="+", help="clips of a new run (default: every folder in data/raw)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--labels-from", type=Path, help="t3e: folder of <clip>.yaml human labels to copy in")
    ap.add_argument("--no-video", action="store_true", help="t3, t3e: skip the mp4 files")
    args = ap.parse_args()

    run = open_run(args.data, args.run, args.clips)
    print(f"run {run.run_id} (mode {run.mode}), {len(run.clips)} clip -> {run.path}")

    steps = list(FUNCS) if "all" in args.steps else args.steps
    for name in [s for s in FUNCS if s in steps]:  # always in pipeline order
        kw = {"overwrite": args.overwrite}
        if name == "t3":
            kw["viz"] = not args.no_video
        if name == "t3e":
            kw.update(labels_from=args.labels_from, video=not args.no_video)
        FUNCS[name](run, **kw)
    print(f"README: {run.path / 'README.md'}")


if __name__ == "__main__":
    main()
