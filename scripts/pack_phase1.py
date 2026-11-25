"""Copy some phase 1 samples into a self-contained folder (records, arrays, JPGs, calibration) to train elsewhere
or hand over. The pack works as `--dataset` of the train and show scripts on any machine.

Usage: python scripts/pack_phase1.py [--num-samples 16 | --all] [--out ../data/packs/phase1_16]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from tagdrive.train.export import evenly_spaced, pack_phase1, read_samples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="../data/samples/phase1")
    ap.add_argument("--num-samples", type=int, default=16, help="evenly spaced, as the train script picks them")
    ap.add_argument("--all", action="store_true", help="every sample")
    ap.add_argument("--out", help="default: ../data/packs/phase1_<n>")
    args = ap.parse_args()

    _, records = read_samples(args.dataset)
    picked = records if args.all else evenly_spaced(records, args.num_samples)
    out = Path(args.out or f"../data/packs/phase1_{len(picked)}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    meta = pack_phase1(args.dataset, out, [r["id"] for r in picked])
    n_jpg = sum(1 for _ in out.glob("clips/*/CAMERA/*/*.jpg"))
    size = subprocess.run(["du", "-sh", str(out)], capture_output=True, text=True).stdout.split()[0]
    print(f"{out}: {meta['num_samples']} samples from {len(meta['clips'])} clips, {n_jpg} JPG, {size}")


if __name__ == "__main__":
    main()
