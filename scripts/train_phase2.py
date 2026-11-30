"""Phase 2 smoke run: QLoRA from the phase 1 VLM (stage 1 adapter) on the CoC samples, then let the model write
its answer (CoC sentence, then 128 trajectory tokens) for each trained sample, before and after training.

Proves the phase 2 loop runs and the model learns to write the sentence before the trajectory (it is meant to
memorise these few samples, not to drive). Loss as alpamayo2 `forward`: trajectory CE + CE over the sentence.
Writes to `--out`: `samples.txt`, `loss.csv` (one row per step), `adapter/` (LoRA + token rows),
`generations.json` (per sample: real sentence, what the model wrote before / after, error at 6.4 s) and
`predictions.npz` (trajectories). `--dataset` may be a pack (`tagdrive.train.export.pack_phase1` of the phase 2 samples).

Usage: python scripts/train_phase2.py [--dataset ../data/packs/phase2_4] [--init ../data/runs/stage1/adapter]
                                      [--steps 80] [--out ../data/runs/phase2]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch

from tagdrive.train.collate import Phase1Collator
from tagdrive.train.expert import generate_answer
from tagdrive.train.tokens import TrajTokenizer
from tagdrive.train.vlm import load_vlm, phase2_loss, save_adapter, to_device

PARTS = ("loss", "traj_loss", "cot_loss", "traj_acc", "cot_acc")


def write_all(model, collator, records, batches, traj, max_text) -> list[dict]:
    """Greedy answer of the model for each sample: sentence, trajectory decoded, error at 6.4 s."""
    model.eval()
    tok, tid = collator.tokenizer, collator.ids
    out = []
    for r, b in zip(records, batches):
        t = time.time()
        g = generate_answer(model, to_device(b), tid, collator.cot_ids["cot_start"], collator.fut_vocab,
                            collator.num_fut, max_text)
        hx, hr = b["ego_history_xyz"][0].numpy(), b["ego_history_rot"][0].numpy()
        xyz = traj.decode_future(hx, hr, np.asarray(g["bins"]))[0]
        real = b["ego_future_xyz"][0].numpy()
        d = np.linalg.norm(xyz[:, :2] - real[:, :2], axis=-1)
        out.append({"text": tok.decode(g["text_ids"], skip_special_tokens=False),
                    "text_ids": g["text_ids"], "natural_future_start": g["natural_future_start"],
                    "bins": g["bins"], "xyz": xyz, "mean_error_m": float(d.mean()), "error_6_4s_m": float(d[-1]),
                    "token_acc": float((np.asarray(g["bins"]) == np.asarray(r["future_tokens"])).mean()),
                    "seconds": time.time() - t})
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="../data/packs/phase2_4")
    ap.add_argument("--processor", default="../data/hf/Qwen3-VL-8B-Instruct", help="local tokenizer/processor")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="weights (HF id or folder)")
    ap.add_argument("--init", default="../data/runs/stage1/adapter", help="phase 1 stage 1 adapter to start from")
    ap.add_argument("--out", default="../data/runs/phase2")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA")
    ap.add_argument("--rows-lr", type=float, default=1e-3, help="new token rows")
    ap.add_argument("--max-text", type=int, default=64, help="tokens the model may write before the trajectory")
    ap.add_argument("--cameras", nargs="+", help="default: all cameras of the sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    collator = Phase1Collator.from_pretrained(args.dataset, args.processor, args.cameras)
    records = collator.records
    if any(not r.get("cot") for r in records):
        raise SystemExit(f"{args.dataset} has samples without `cot`: not a phase 2 dataset")
    (out / "samples.txt").write_text("".join(f"{r['id']}\n" for r in records))
    batches = [collator([r]) for r in records]
    for b in batches:
        b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
    n_lab = [int((b["labels"] != -100).sum()) for b in batches]
    print(f"{len(batches)} samples, seq {[b['input_ids'].shape[1] for b in batches]}, labelled {n_lab}")

    tok, tid = collator.tokenizer, collator.ids
    traj = TrajTokenizer(collator.meta["traj_tokenizer"])
    model, groups = load_vlm(args.model, first_new=tid["history_id0"], vocab_size=len(tok), adapter_dir=args.init)
    n_lora, n_rows = (sum(p.numel() for p in groups[k]) for k in ("lora", "rows"))
    print(f"from {args.init}; trainable: LoRA {n_lora / 1e6:.1f} M, token rows {n_rows / 1e6:.1f} M; "
          f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    before = write_all(model, collator, records, batches, traj, args.max_text)
    for r, g in zip(records, before):
        print(f"before  t0 {r['t0_us'] / 1e6:5.2f} s  {g['error_6_4s_m']:5.1f} m  {g['text']!r}")

    opt = bnb.optim.AdamW8bit([{"params": groups["lora"], "lr": args.lr},
                               {"params": groups["rows"], "lr": args.rows_lr}], weight_decay=0.0)
    params = groups["lora"] + groups["rows"]
    torch.cuda.reset_peak_memory_stats()
    with open(out / "loss.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "epoch", "sample", *PARTS, "seconds"])
        order: list[int] = []
        for step in range(1, args.steps + 1):
            if not order:
                order = list(rng.permutation(len(batches)))
            i = order.pop()
            t = time.time()
            res = phase2_loss(model, to_device(batches[i]), tid, collator.fut_vocab)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            dt = time.time() - t
            epoch = (step - 1) // len(batches) + 1
            v = {k: res[k].item() for k in PARTS}
            log.writerow([step, epoch, i, *(f"{v[k]:.4f}" for k in PARTS), f"{dt:.1f}"])
            f.flush()
            print(f"step {step:4d}  epoch {epoch:3d}  sample {i}  loss {v['loss']:7.3f}  "
                  f"traj {v['traj_loss']:6.3f}/{v['traj_acc']:.2f}  cot {v['cot_loss']:6.3f}/{v['cot_acc']:.2f}  "
                  f"{dt:.1f} s  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    save_adapter(model, out / "adapter")
    print(f"saved {out / 'adapter'}")

    after = write_all(model, collator, records, batches, traj, args.max_text)
    gens = []
    for r, b, g0, g1 in zip(records, batches, before, after):
        gens.append({"id": r["id"], "t0_us": r["t0_us"], "real_cot": r["cot"],
                     **{f"{name}_{k}": g[k] for name, g in (("before", g0), ("after", g1))
                        for k in ("text", "natural_future_start", "mean_error_m", "error_6_4s_m", "token_acc")}})
        print(f"after   t0 {r['t0_us'] / 1e6:5.2f} s  {g1['error_6_4s_m']:5.1f} m  {g1['text']!r}\n"
              f"        real {r['cot']!r}")
    (out / "generations.json").write_text(json.dumps(gens, indent=2, ensure_ascii=False))
    np.savez_compressed(out / "predictions.npz", ids=np.array([r["id"] for r in records]),
                        ego_history_xyz=np.stack([b["ego_history_xyz"][0].numpy() for b in batches]),
                        ego_future_xyz=np.stack([b["ego_future_xyz"][0].numpy() for b in batches]),
                        before_xyz=np.stack([g["xyz"] for g in before]),
                        after_xyz=np.stack([g["xyz"] for g in after]),
                        future_tokens=np.stack([np.asarray(r["future_tokens"]) for r in records]),
                        after_tokens=np.stack([np.asarray(g["bins"]) for g in after]))
    exact = sum(tok.decode(g["text_ids"], skip_special_tokens=True).strip() == r["cot"]
                for r, g in zip(records, after))
    print(f"after: sentence identical to the real one in {exact}/{len(records)}; "
          f"mean error at 6.4 s {np.mean([g['error_6_4s_m'] for g in after]):.2f} m; saved {out}")


if __name__ == "__main__":
    main()
