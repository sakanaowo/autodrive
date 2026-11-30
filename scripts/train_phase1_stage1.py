"""Phase 1, stage 1 smoke run: QLoRA on Qwen3-VL-8B to predict the 128 future trajectory tokens of a few samples.

Proves the loop runs and the model learns (it is meant to memorise these samples, not to drive). Writes to
`--out`: `samples.txt` (the sample ids), `loss.csv` (one row per step; `sample` is the line in samples.txt,
from 0), `adapter/` (LoRA + new token rows). `--dataset` may be a pack (`phase1/01_samples/pack/` of a pipeline run).

Usage: python scripts/train_phase1_stage1.py [--num-samples 16] [--steps 160] [--out ../data/runs/phase1_smoke/stage1]
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch

from tagdrive.train.collate import Phase1Collator
from tagdrive.train.export import evenly_spaced
from tagdrive.train.vlm import load_vlm, save_adapter, to_device, trajectory_loss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="../data/samples/phase1")
    ap.add_argument("--processor", default="../data/hf/Qwen3-VL-8B-Instruct", help="local tokenizer/processor")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="weights (HF id or folder)")
    ap.add_argument("--out", default="../data/runs/phase1_smoke/stage1")
    ap.add_argument("--num-samples", type=int, default=16, help="evenly spaced over samples.jsonl")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA")
    ap.add_argument("--rows-lr", type=float, default=1e-3, help="new token rows")
    ap.add_argument("--cameras", nargs="+", help="default: all cameras of the sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    collator = Phase1Collator.from_pretrained(args.dataset, args.processor, args.cameras)
    records = evenly_spaced(collator.records, args.num_samples)
    (out / "samples.txt").write_text("".join(f"{r['id']}\n" for r in records))

    start = time.time()
    batches = [collator([r]) for r in records]
    for b in batches:
        b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
    print(f"{len(batches)} samples collated in {time.time() - start:.0f} s, seq {batches[0]['input_ids'].shape[1]}")

    tok = collator.tokenizer
    model, groups = load_vlm(args.model, first_new=collator.ids["history_id0"], vocab_size=len(tok))
    n_lora, n_rows = (sum(p.numel() for p in groups[k]) for k in ("lora", "rows"))
    print(f"trainable: LoRA {n_lora / 1e6:.1f} M, token rows {n_rows / 1e6:.1f} M; "
          f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")


    # 8-bit AdamW state: activations alone come close to 12 GB.

    opt = bnb.optim.AdamW8bit([{"params": groups["lora"], "lr": args.lr},
                                     {"params": groups["rows"], "lr": args.rows_lr}], weight_decay=0.0)
    params = groups["lora"] + groups["rows"]
    torch.cuda.reset_peak_memory_stats()

    with open(out / "loss.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "epoch", "sample", "loss", "acc", "seconds"])
        order: list[int] = []
        for step in range(1, args.steps + 1):
            if not order:
                order = list(rng.permutation(len(batches)))
            i = order.pop()
            t = time.time()
            loss, acc = trajectory_loss(model, to_device(batches[i]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            dt = time.time() - t
            epoch = (step - 1) // len(batches) + 1
            log.writerow([step, epoch, i, f"{loss.item():.4f}", f"{acc.item():.4f}", f"{dt:.1f}"])
            f.flush()
            print(f"step {step:4d}  epoch {epoch:3d}  sample {i:3d}  loss {loss.item():7.3f}  "
                  f"acc {acc.item():.3f}  {dt:.1f} s  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    save_adapter(model, out / "adapter")
    print(f"saved {out / 'adapter'}")


if __name__ == "__main__":
    main()
