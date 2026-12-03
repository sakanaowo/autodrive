"""Phase 2 training: from the phase 1 VLM, learn to write the CoC sentence before the 128 trajectory tokens
(paper Eq. 9; loss as alpamayo2 `forward`: trajectory CE + CE over the sentence). The model writes its answer for
each trained sample before and after training.

The phase 1 model comes in whichever form stage 1 saved it (`load_phase1`):
- `adapter/` (mode smoke): QLoRA goes on from the stage 1 LoRA and token rows; saves `adapter/`;
- `checkpoint/` (mode full): every weight trainable, the vision encoder at LR x 0.1; saves `checkpoint/`.

Writes `samples.txt`, `loss.csv` (one row per step), `adapter/` or `checkpoint/`, `generations.json` (per
sample: real sentence, what the model wrote before / after, errors) and `predictions.npz` (trajectories).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .expert import generate_answer
from .stage1 import full_param_groups, save_checkpoint
from .tokens import TrajTokenizer
from .vlm import base_model, load_phase1, phase2_loss, save_adapter, to_device

PARTS = ("loss", "traj_loss", "cot_loss", "traj_acc", "cot_acc")
KIND = {"smoke": "adapter", "full": "checkpoint"}


def write_all(model, collator, records, batches, traj, max_text, device=0, dtype=torch.bfloat16) -> list[dict]:
    """Greedy answer of the model for each sample: sentence, trajectory decoded, error at 6.4 s."""
    model.eval()
    tok, tid = collator.tokenizer, collator.ids
    out = []
    for r, b in zip(records, batches):
        t = time.time()
        g = generate_answer(model, to_device(b, device, dtype), tid, collator.cot_ids["cot_start"], collator.fut_vocab,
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


def train_phase2(collator, records: list[dict], init_from: Path, out: Path, mode: str, model_id: str,
                 steps: int = 80, lr: float | None = None, rows_lr: float = 1e-3, max_text: int = 64, seed: int = 0,
                 device=0) -> dict:
    """Train from `init_from` (phase 1 `adapter/` or `checkpoint/`, which must match `mode`) on `records`.
    Returns a summary: identical sentences after training, mean error at 6.4 s."""
    if any(not r.get("cot") for r in records):
        raise ValueError("samples without `cot`: not a phase 2 dataset")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    (out / "samples.txt").write_text("".join(f"{r['id']}\n" for r in records))
    batches = [collator([r]) for r in records]
    tok, tid = collator.tokenizer, collator.ids
    traj = TrajTokenizer(collator.meta["traj_tokenizer"])
    model, kind, groups = load_phase1(init_from, model_id, tid["history_id0"], len(tok), trainable=True,
                                      device=device)
    if kind != KIND[mode]:
        raise ValueError(f"mode {mode} trains from a phase 1 {KIND[mode]}/, {init_from} is a {kind}")
    dtype = next(base_model(model).parameters()).dtype
    if kind == "adapter":
        import bitsandbytes as bnb  # optional: only the QLoRA run needs it

        params = groups["lora"] + groups["rows"]
        opt = bnb.optim.AdamW8bit([{"params": groups["lora"], "lr": lr or 1e-4},
                                   {"params": groups["rows"], "lr": rows_lr}], weight_decay=0.0)
    else:
        param_groups = full_param_groups(model, lr or 1e-5)
        params = [p for g in param_groups for p in g["params"]]
        opt = torch.optim.AdamW(param_groups, weight_decay=0.0)

    before = write_all(model, collator, records, batches, traj, max_text, device, dtype)
    with open(out / "loss.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "epoch", "sample", *PARTS, "seconds"])
        order: list[int] = []
        for step in range(1, steps + 1):
            if not order:
                order = list(rng.permutation(len(batches)))
            i = order.pop()
            t = time.time()
            res = phase2_loss(model, to_device(batches[i], device, dtype), tid, collator.fut_vocab)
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
                  f"traj {v['traj_loss']:6.3f}/{v['traj_acc']:.2f}  cot {v['cot_loss']:6.3f}/{v['cot_acc']:.2f}  {dt:.1f} s")
    if kind == "adapter":
        save_adapter(model, out / "adapter")
    else:
        save_checkpoint(model, out / "checkpoint")

    after = write_all(model, collator, records, batches, traj, max_text, device, dtype)
    gens = []
    for r, g0, g1 in zip(records, before, after):
        gens.append({"id": r["id"], "t0_us": r["t0_us"], "real_cot": r["cot"],
                     **{f"{name}_{k}": g[k] for name, g in (("before", g0), ("after", g1))
                        for k in ("text", "natural_future_start", "mean_error_m", "error_6_4s_m", "token_acc")}})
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
    return {"identical_sentences": exact, "num_samples": len(records),
            "after_error_6_4s_m": float(np.mean([g["error_6_4s_m"] for g in after]))}
