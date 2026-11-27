"""CoC labeling + validation + raw C samples for prepared VF clips (OpenAI Responses API).

Usage:
  python scripts/run_coc_pipeline.py ../data/processed/<clip> [<clip> ...] --out ../data/coc/<run> --dry-run
  python scripts/run_coc_pipeline.py ../data/processed/<clip> --out ../data/coc/<run> --only 2.0
  python scripts/run_coc_pipeline.py ../data/processed/<clip> [...] --out ../data/coc/<run> --offline
  python scripts/run_coc_pipeline.py --out ../data/coc/<run> --init-review

Cut-in tags are read from <cut-in-dir>/<clip_id>/tags.jsonl (scripts/run_cut_in.py). The API key comes
from OPENAI_API_KEY (exported, or in the git-ignored tagdrive/.env). Re-running skips labels and validation stages that already exist.
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
from pathlib import Path

import yaml

from tagdrive.coc.config import CocConfig
from tagdrive.coc.openai_client import DEFAULT_ENV_FILE, MissingApiKey, ResponsesClient, load_env_file
from tagdrive.coc.pipeline import run_clip
from tagdrive.coc.review import load_review, review_template
from tagdrive.coc.schemas import coc_sentence, structured_part
from tagdrive.prep.sample import PreparedClip


def init_review(out: Path, reviewer: str | None) -> int:
    labels = []
    for y in sorted(out.glob("*/cot_*.yaml")):
        r = yaml.safe_load(y.read_text(encoding="utf-8"))
        labels.append((y.parent.name, int(r["event_start_timestamp"]),
                       coc_sentence(r["final_content"]), structured_part(r["final_content"])))
    path = out / "review.yaml"
    existing = load_review(path)
    if path.exists():
        shutil.copy2(path, path.with_suffix(".yaml.bak"))
    path.write_text(review_template(labels, existing, reviewer), encoding="utf-8")
    print(f"{path}: {len(labels)} label(s), {sum(1 for e in existing['labels'] if e.get('verdict'))} already reviewed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dirs", type=Path, nargs="*", help="prepared clips (scripts/prep_clip.py)")
    ap.add_argument("--out", type=Path, required=True, help="run folder, e.g. ../data/coc/terra-medium")
    ap.add_argument("--config", type=Path, default=Path("configs/coc.yaml"))
    ap.add_argument("--cut-in-dir", type=Path, default=Path("outputs/cut_in"))
    ap.add_argument("--model")
    ap.add_argument("--effort", help="reasoning effort")
    ap.add_argument("--max-output-tokens", type=int)
    ap.add_argument("--only", type=float, nargs="+", help="keyframe time(s) in seconds")
    ap.add_argument("--dry-run", action="store_true", help="list keyframes and estimated cost, no API call")
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="KEY=VALUE file (git-ignored)")
    ap.add_argument("--offline", action="store_true",
                    help="no API at all: rebuild C samples (review.yaml) from existing labels; missing ones are errors")
    ap.add_argument("--init-review", action="store_true",
                    help="write/update <out>/review.yaml listing every label (filled entries kept), then exit")
    ap.add_argument("--reviewer", help="name written in a new review.yaml")
    args = ap.parse_args()
    if args.init_review:
        return init_review(args.out, args.reviewer)
    if not args.clip_dirs:
        ap.error("give at least one prepared clip")

    cfg = CocConfig.from_yaml(args.config)
    overrides = {k: v for k, v in {"model": args.model, "reasoning_effort": args.effort,
                                   "max_output_tokens": args.max_output_tokens}.items() if v is not None}
    cfg = dataclasses.replace(cfg, **overrides)
    client = None
    if not args.dry_run and not args.offline:
        load_env_file(args.env_file)  # does not override an exported OPENAI_API_KEY
        try:
            client = ResponsesClient.from_config(cfg)
        except MissingApiKey as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    total_cost, errors = 0.0, 0
    print(f"model {cfg.model}  effort {cfg.reasoning_effort}  max_output_tokens {cfg.max_output_tokens}  "
          f"lateral meta-action {cfg.feed_lateral_meta_action}")
    for clip_dir in args.clip_dirs:
        cid = PreparedClip(clip_dir).meta["clip_id"]
        tags = args.cut_in_dir / cid / "tags.jsonl"
        if not tags.exists():
            print(f"error: no cut-in tags at {tags} (run scripts/run_cut_in.py first)", file=sys.stderr)
            return 2
        s = run_clip(clip_dir, args.out, tags, client, cfg, dry_run=args.dry_run, only_s=args.only)
        print(f"\n{cid}")
        est = {e["t_us"]: e for e in s.estimates}
        for k in s.keyframes:
            src = ", ".join(x.get("tag", x["kind"]) for x in k.sources)
            moved = f" (from {k.clamped_from_us / 1e6:.2f} s)" if k.clamped_from_us is not None else ""
            line = f"  {k.t_us / 1e6:6.2f} s  {k.status[:60]:<14} {src}{moved}"
            if k.t_us in est and k.ok:
                e = est[k.t_us]
                cost = f"${e['cost_usd']:.3f}" if e["cost_usd"] is not None else "?"
                line += f"  | {e['images']} images, ~{e['input_tokens'] / 1000:.0f}k in, ~{e['output_tokens'] / 1000:.1f}k out, ~{cost}"
            print(line)
        if args.dry_run:
            c = sum(e["cost_usd"] or 0 for e in s.estimates)
            total_cost += c
            print(f"  estimate: {len(s.estimates)} keyframe(s), ~${c:.2f}")
        else:
            total_cost += s.cost_usd
            errors += s.errors
            print(f"  labeled {s.labeled}, reused {s.reused}, errors {s.errors}, cost ${s.cost_usd:.3f}")
    print(f"\n{'estimated' if args.dry_run else 'spent'} total: ${total_cost:.2f}")
    if not args.dry_run:
        print(f"output: {args.out}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
