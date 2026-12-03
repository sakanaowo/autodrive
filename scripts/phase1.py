"""Block `phase1` (học lái) of the pipeline: P1.1 samples, P1.2 one sample as the model gets it, P1.3 stage 1
(VLM), P1.4 stage 2 (action expert), P1.5 result figures. Output: data/pipeline/<run>/phase1/.

Usage:
  python scripts/phase1.py all --run 2026-11-26_smoke [--overwrite]
  python scripts/phase1.py p1.3 --run 2026-11-26_smoke --reuse-vlm ../data/runs/stage1 --pack-ids ../data/runs/stage1/samples.txt
  python scripts/phase1.py p1.2 --run 2026-11-26_smoke [--sample 20260303:2.0]
  python scripts/phase1.py p1.3 p1.4 --run 2026-11-26_smoke --reuse-vlm ../data/runs/stage1 --reuse-expert ../data/runs/stage2
  python scripts/phase1.py p1.3 --run 2026-12-01_smoke --steps 160        # trains: GPU, QLoRA in mode smoke

Stage 1 defaults to --mode smoke (QLoRA on a small subset). --mode full fine-tunes the train split (needs
FSDP / ZeRO-3 for an 8B model, not wired up yet). Stage 2 uses the same mode as its stage 1 model.
--reuse-* copies a train output made elsewhere instead of training.

Needs the preprocess block of the same run (T1). Steps refuse to write over existing output
unless --overwrite.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tagdrive.pipeline import default_data_root, open_run
from tagdrive.pipeline.phase1 import FUNCS
from tagdrive.pipeline.steps import MODES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=[*FUNCS, "all"])
    ap.add_argument("--run", required=True, help="<YYYY-MM-DD>_<full|smoke>[_b..]")
    ap.add_argument("--data", type=Path, default=default_data_root(), help="VF/data (default: $TAGDRIVE_DATA)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mode", choices=MODES, default="smoke", help="p1.3, p1.4: training mode (default: smoke)")
    ap.add_argument("--pack-ids", type=Path, help="p1.3: exact sample IDs for smoke training or reuse")
    ap.add_argument("--reuse-vlm", type=Path, help="p1.3: stage 1 output folder to copy in instead of training")
    ap.add_argument("--reuse-expert", type=Path, help="p1.4: stage 2 output folder to copy in instead of training")
    ap.add_argument("--sample", help="p1.2: CLIP_ID:T0_S, the sample to show (default: chosen per run)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="p1.3, p1.4: VLM weights (HF id or folder)")
    ap.add_argument("--steps", dest="train_steps", type=int, default=160, help="p1.3, p1.4: train steps")
    args = ap.parse_args()

    run = open_run(args.data, args.run)
    print(f"run {run.run_id}, {len(run.clips)} clip -> {run.path}")
    steps = list(FUNCS) if "all" in args.steps else args.steps
    for name in [s for s in FUNCS if s in steps]:  # always in pipeline order
        kw = {"overwrite": args.overwrite}
        if name == "p1.3":
            kw["pack_ids"] = args.pack_ids
        if name == "p1.2" and args.sample:
            clip, _, t0 = args.sample.rpartition(":")
            try:
                kw["sample"] = (clip, float(t0))
            except ValueError:
                clip = ""
            if not clip:
                ap.error(f"--sample must be CLIP_ID:T0_S (e.g. 20260303:2.0), got {args.sample!r}")
        if name in ("p1.3", "p1.4"):
            kw.update(reuse=args.reuse_vlm if name == "p1.3" else args.reuse_expert, model_id=args.model,
                      steps=args.train_steps, mode=args.mode)
        FUNCS[name](run, **kw)
    print(f"README: {run.path / 'README.md'}")


if __name__ == "__main__":
    main()
