"""Phase 1, stage 2 smoke run: train a small action expert by flow matching on the frozen stage 1 VLM, then
predict the future of the trained samples.

Uses the samples listed in `<stage1>/samples.txt`. Each step runs the VLM once (the prefix up to
<|traj_future_start|>) and then `--inner` expert updates on it, each with fresh noise and time.
Writes to `--out`: `loss.csv`, `expert/` (weights + settings), `predictions.npz` with, per sample, the real
future, the expert's (Euler, 10 steps) and the VLM's own 128 tokens decoded; prints the errors in metres.

Usage: python scripts/train_phase1_stage2.py [--stage1 ../data/runs/phase1_smoke/stage1] [--steps 160] [--inner 8]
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
from tagdrive.train.expert import DEFAULT_CONFIG, ActionExpert, Prefix, expert_settings, greedy_future_tokens
from tagdrive.train.tokens import TrajTokenizer
from tagdrive.train.vlm import load_vlm, to_device


def errors(pred: np.ndarray, real: np.ndarray) -> tuple[float, float]:
    """Mean and final distance on the road plane (m)."""
    d = np.linalg.norm(pred[..., :2] - real[..., :2], axis=-1)
    return float(d.mean()), float(d[..., -1].mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="../data/samples/phase1")
    ap.add_argument("--processor", default="../data/hf/Qwen3-VL-8B-Instruct", help="local tokenizer/processor")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="weights (HF id or folder)")
    ap.add_argument("--stage1", default="../data/runs/phase1_smoke/stage1", help="stage 1 output folder")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Alpamayo2-Super config.json (expert settings)")
    ap.add_argument("--out", default="../data/runs/phase1_smoke/stage2")
    ap.add_argument("--steps", type=int, default=160, help="VLM prefills")
    ap.add_argument("--inner", type=int, default=8, help="expert updates per prefill")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--intermediate", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=8, help="query heads, a multiple of the VLM's 8 KV heads")
    ap.add_argument("--cameras", nargs="+", help="default: all cameras of the sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    collator = Phase1Collator.from_pretrained(args.dataset, args.processor, args.cameras)
    by_id = {r["id"]: r for r in collator.records}
    ids = (Path(args.stage1) / "samples.txt").read_text().split()
    records = [by_id[i] for i in ids]
    (out / "samples.txt").write_text("".join(f"{i}\n" for i in ids))
    batches = [collator([r]) for r in records]
    for b in batches:
        b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
    print(f"{len(batches)} samples from {args.stage1}")

    tok, tid = collator.tokenizer, collator.ids
    model, _ = load_vlm(args.model, first_new=tid["history_id0"], vocab_size=len(tok),
                        adapter_dir=Path(args.stage1) / "adapter", trainable=False)
    expert = ActionExpert(model.get_base_model().config.text_config, expert_settings(args.config),
                          args.hidden, args.intermediate, args.heads).to(0)
    params = [p for p in expert.parameters() if p.requires_grad]
    print(f"expert {sum(p.numel() for p in params) / 1e6:.0f} M parameters; "
          f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    opt = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()

    expert.train()
    with open(out / "loss.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "update", "sample", "loss", "seconds"])
        order: list[int] = []
        update = 0
        for step in range(1, args.steps + 1):
            if not order:
                order = list(rng.permutation(len(batches)))
            i = order.pop()
            t = time.time()
            batch = to_device(batches[i])
            prefix = Prefix(model, batch, tid["future_start"])
            losses = []
            for _ in range(args.inner):
                loss = expert.loss(batch, prefix)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                update += 1
                losses.append(loss.item())
                log.writerow([step, update, i, f"{losses[-1]:.4f}", ""])
            dt = time.time() - t
            f.flush()
            del prefix
            print(f"step {step:4d}  sample {i:3d}  loss {np.mean(losses):7.4f}  {dt:.1f} s  "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    expert.save(out / "expert")

    # predictions on the trained samples

    expert.eval()
    traj = TrajTokenizer(collator.meta["traj_tokenizer"])
    keys = ("ego_history_xyz", "ego_future_xyz", "expert_xyz", "vlm_xyz", "vlm_tokens", "future_tokens")
    pred = {k: [] for k in keys}
    for r, b in zip(records, batches):
        batch = to_device(b)
        prefix = Prefix(model, batch, tid["future_start"])
        bins = greedy_future_tokens(model, prefix, tid["future_id0"], collator.fut_vocab, collator.num_fut)[0].cpu()
        xyz, _ = expert.sample(batch, prefix)
        hx, hr = b["ego_history_xyz"][0].numpy(), b["ego_history_rot"][0].numpy()
        pred["ego_history_xyz"].append(hx)
        pred["ego_future_xyz"].append(b["ego_future_xyz"][0].numpy())
        pred["expert_xyz"].append(xyz[0].float().cpu().numpy())
        pred["vlm_xyz"].append(traj.decode_future(hx, hr, bins.numpy())[0])
        pred["vlm_tokens"].append(bins.numpy())
        pred["future_tokens"].append(np.asarray(r["future_tokens"]))
        del prefix
    pred = {k: np.stack(v) for k, v in pred.items()}
    np.savez_compressed(out / "predictions.npz", ids=np.array(ids), **pred)

    real = pred["ego_future_xyz"]
    for name in ("expert", "vlm"):
        ade, fde = errors(pred[f"{name}_xyz"], real)
        print(f"{name:6s}  mean error {ade:.2f} m, error at 6.4 s {fde:.2f} m")
    print(f"vlm token accuracy {(pred['vlm_tokens'] == pred['future_tokens']).mean():.3f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
