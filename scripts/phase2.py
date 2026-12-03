"""Block `phase2` (học giải thích) of the pipeline: P2.1 keyframes, P2.2 CoC by the VLM, P2.3 VLM validation,
P2.4 human review, P2.5 samples, P2.6 training, P2.7 result figures. Output: data/pipeline/<run>/phase2/.

Usage:
  python scripts/phase2.py p2.1 --run 2026-11-26_smoke
  python scripts/phase2.py p2.2 p2.3 p2.4 --run 2026-11-26_smoke --reuse-coc ../data/coc/terra-medium-structured
  python scripts/phase2.py p2.6 --run 2026-11-26_smoke --reuse-train ../data/runs/phase2 --pack-ids ../data/runs/phase2/samples.txt
  python scripts/phase2.py p2.6 p2.7 --run 2026-11-26_smoke --reuse-train ../data/runs/phase2
  python scripts/phase2.py p2.2 --run 2026-12-01_smoke --estimate          # cost of P2.2 + P2.3, no call
  python scripts/phase2.py p2.6 --run 2026-12-01_smoke --init-from <phase 1 adapter/ or checkpoint/>   # GPU
  python scripts/phase2.py p2.2 p2.3 p2.4 --run 2026-12-01_smoke --api      # PAID: OpenAI API

P2.2 and P2.3 call a paid API only with --api; --reuse-coc copies an earlier CoC run folder in instead (its CoC
labels, validation files, usage rows, run.yaml and review.yaml). P2.4 never overwrites an existing review.yaml.
P2.6 defaults to --mode smoke. Use --mode full with a phase 1 checkpoint for full fine-tuning.
Needs the preprocess block of the same run (T1, T2, T3).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tagdrive.pipeline import default_data_root, open_run
from tagdrive.pipeline.phase2 import FUNCS
from tagdrive.pipeline.steps import MODES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=[*FUNCS, "all"])
    ap.add_argument("--run", required=True, help="<YYYY-MM-DD>_<full|smoke>[_b..]")
    ap.add_argument("--data", type=Path, default=default_data_root(), help="VF/data (default: $TAGDRIVE_DATA)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mode", choices=MODES, default="smoke", help="p2.6: training mode (default: smoke)")
    ap.add_argument("--reuse-coc", type=Path, help="p2.2-p2.4: an earlier CoC run folder to copy in")
    ap.add_argument("--api", action="store_true", help="p2.2, p2.3: allow paid OpenAI API calls")
    ap.add_argument("--estimate", action="store_true", help="p2.2: print the cost of P2.2 + P2.3 and stop")
    ap.add_argument("--estimate-json", type=Path, help="p2.2: write the estimate (rows, total, keyframes hash) here; implies --estimate")
    ap.add_argument("--pack-ids", type=Path, help="p2.6: exact sample IDs for smoke training or reuse")
    ap.add_argument("--reuse-train", type=Path, help="p2.6: phase 2 train output folder to copy in instead")
    ap.add_argument("--init-from", type=Path, help="p2.6: phase 1 model, adapter/ or checkpoint/ (default: P1.3)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="p2.6: base VLM weights (HF id or folder)")
    ap.add_argument("--steps", dest="train_steps", type=int, default=80, help="p2.6: train steps")
    args = ap.parse_args()

    run = open_run(args.data, args.run)
    print(f"run {run.run_id}, {len(run.clips)} clip -> {run.path}")
    steps = list(FUNCS) if "all" in args.steps else args.steps
    for name in [s for s in FUNCS if s in steps]:  # always in pipeline order
        kw = {"overwrite": args.overwrite}
        if name in ("p2.2", "p2.3", "p2.4"):
            kw["reuse"] = args.reuse_coc
        if name in ("p2.2", "p2.3"):
            kw["api"] = args.api
        if name == "p2.2":
            kw["estimate"] = args.estimate or args.estimate_json is not None
            kw["estimate_json"] = args.estimate_json
        if name == "p2.6":
            kw["pack_ids"] = args.pack_ids
        if name == "p2.6":
            kw.update(reuse=args.reuse_train, init_from=args.init_from, model_id=args.model,
                      steps=args.train_steps, mode=args.mode)
        FUNCS[name](run, **kw)
    print(f"README: {run.path / 'README.md'}")


if __name__ == "__main__":
    main()
