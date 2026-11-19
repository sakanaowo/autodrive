"""Evaluate predicted tags against human labels.

Usage: python scripts/eval_tags.py [--labels data/labels] [--pred outputs/cut_in] [--tag cut_in] [--min-tiou 0.1]
Each labels/<clip_id>.yaml is compared with pred/<clip_id>/tags.jsonl (missing -> no predictions).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tagdrive.evaluate import EvalResult, evaluate, load_labels
from tagdrive.schema import read_jsonl


def _fmt(v, nd=2):
    return "-" if v is None else f"{v:+.{nd}f}"


def _ratio(v):
    return "-" if v is None else f"{v:.2f}"


def _who(g):
    a = g.attributes
    bits = [str(a[k]) for k in ("track_id", "cls", "side", "note") if k in a]
    return " ".join(bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/cut_in"))
    ap.add_argument("--tag", default="cut_in")
    ap.add_argument("--min-tiou", type=float, default=0.1)
    args = ap.parse_args()

    files = sorted(args.labels.glob("*.yaml"))
    if not files:
        raise SystemExit(f"no label files in {args.labels}")
    total = EvalResult()
    for f in files:
        labels = [g for g in load_labels(f) if g.tag == args.tag]
        clip_id = f.stem
        pred_file = args.pred / clip_id / "tags.jsonl"
        preds = [p for p in read_jsonl(pred_file) if p.tag == args.tag] if pred_file.exists() else []
        r = evaluate(preds, labels, args.min_tiou)
        print(f"\n{clip_id}: labels {len(labels)}, predictions {len(preds)}"
              + ("" if pred_file.exists() else "  (no tags.jsonl)"))
        for m in sorted(r.matches, key=lambda m: m.label.start_s):
            print(f"  TP  label [{m.label.start_s:5.2f}, {m.label.end_s:5.2f}] {_who(m.label):24s} "
                  f"pred [{m.pred.start_s:5.2f}, {m.pred.end_s:5.2f}] {_who(m.pred):18s} "
                  f"tIoU {m.tiou:.2f}  d_start {_fmt(m.d_start)}  d_enter {_fmt(m.d_enter)}  d_end {_fmt(m.d_end)}")
        for p in r.false_positives:
            print(f"  FP  pred  [{p.start_s:5.2f}, {p.end_s:5.2f}] {_who(p)}")
        for g in r.false_negatives:
            print(f"  FN  label [{g.start_s:5.2f}, {g.end_s:5.2f}] {_who(g)}")
        total.matches += r.matches
        total.false_positives += r.false_positives
        total.false_negatives += r.false_negatives

    print(f"\nTOTAL ({len(files)} clip): TP {total.tp}  FP {total.fp}  FN {total.fn}  "
          f"precision {_ratio(total.precision)}  recall {_ratio(total.recall)}")
    for name in ("d_start", "d_enter", "d_end"):
        vals = [getattr(m, name) for m in total.matches if getattr(m, name) is not None]
        if vals:
            v = np.array(vals)
            print(f"  {name:8s} n {len(v)}  mean {v.mean():+.2f} s  mean |err| {np.abs(v).mean():.2f} s  max |err| {np.abs(v).max():.2f} s")


if __name__ == "__main__":
    main()
