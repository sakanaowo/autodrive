"""Phase 1, stage 1: the VLM learns to write the 128 future trajectory tokens (paper 5.1, alpamayo-recipes).

- mode `smoke`: QLoRA on a 4-bit base (LoRA on the language layers, new token rows trainable), a few samples,
  meant to memorise them: proves the loop runs and the model learns, on a 12 GB GPU.
- mode `full`: full fine-tune as the paper and the recipe: every VLM weight trainable, the vision encoder at
  LR × 0.1, bf16. Here in one process: an 8B model needs ~16 bytes per weight (~128 GB) for weights, gradients and
  Adam states, so it must run under FSDP / DeepSpeed ZeRO-3 across GPUs, which is not wired up yet.

Writes `samples.txt` (sample ids), `loss.csv` (one row per step; `sample` is the line in samples.txt, from 0) and
`adapter/` (smoke) or `checkpoint/` (full).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from .vlm import base_model, load_full, load_vlm, save_adapter, to_device, trajectory_loss

VISION_LR_SCALE = 0.1  # vision encoder learns at 0.1 x the main LR (recipe, full fine-tune)
MODES = ("full", "smoke")


def full_param_groups(model, lr: float) -> list[dict]:
    """Optimizer groups of a full fine-tune: the vision encoder (`model.visual`) at lr x 0.1, the rest at lr."""
    vision, rest = [], []
    for name, p in base_model(model).named_parameters():
        if p.requires_grad:
            (vision if ".visual." in f".{name}" else rest).append(p)
    return [{"params": rest, "lr": lr, "name": "language"},
            {"params": vision, "lr": lr * VISION_LR_SCALE, "name": "vision"}]


def save_checkpoint(model, out_dir: str | Path) -> None:
    """Every weight (bf16) and the config, loadable by `load_full` / `load_phase1`; optimizer state not kept."""
    base_model(model).save_pretrained(str(out_dir))


def train_loop(model, batches: list[dict], optimizer, params: list, steps: int, log_path: Path, device=0,
               dtype=torch.bfloat16, seed: int = 0) -> list[float]:
    """Shuffled passes over the batches, one sample per step; logs step, epoch, sample, loss, accuracy, seconds."""
    rng = np.random.default_rng(seed)
    losses = []
    with open(log_path, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "epoch", "sample", "loss", "acc", "seconds"])
        order: list[int] = []
        for step in range(1, steps + 1):
            if not order:
                order = list(rng.permutation(len(batches)))
            i = order.pop()
            t = time.time()
            loss, acc = trajectory_loss(model, to_device(batches[i], device, dtype))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            dt = time.time() - t
            epoch = (step - 1) // len(batches) + 1
            log.writerow([step, epoch, i, f"{loss.item():.4f}", f"{acc.item():.4f}", f"{dt:.1f}"])
            f.flush()
            losses.append(loss.item())
            print(f"step {step:4d}  epoch {epoch:3d}  sample {i:3d}  loss {loss.item():7.3f}  acc {acc.item():.3f}  "
                  f"{dt:.1f} s")
    return losses


def train_stage1(collator, records: list[dict], out: Path, mode: str, model_id: str, steps: int = 160,
                 lr: float | None = None, rows_lr: float = 1e-3, seed: int = 0, device=0, model=None) -> Path:
    """Train on `records` (one sample per step) and save the model. `model`: an already built Qwen3-VL for mode
    full (tests use a tiny one); default: load `model_id`. Returns the saved `adapter/` or `checkpoint/`."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    (out / "samples.txt").write_text("".join(f"{r['id']}\n" for r in records))
    batches = [collator([r]) for r in records]
    tok = collator.tokenizer
    first_new = collator.ids["history_id0"]

    if mode == "smoke":
        import bitsandbytes as bnb  # optional: only the QLoRA run needs it

        model, groups = load_vlm(model_id, first_new=first_new, vocab_size=len(tok))
        params = groups["lora"] + groups["rows"]
        # 8-bit AdamW state: activations alone come close to 12 GB
        opt = bnb.optim.AdamW8bit([{"params": groups["lora"], "lr": lr or 1e-4},
                                   {"params": groups["rows"], "lr": rows_lr}], weight_decay=0.0)
        train_loop(model, batches, opt, params, steps, out / "loss.csv", device, seed=seed)
        save_adapter(model, out / "adapter")
        return out / "adapter"

    if model is None:
        model = load_full(model_id, first_new, len(tok), device=device)
    dtype = next(base_model(model).parameters()).dtype
    groups = full_param_groups(model, lr or 1e-5)
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    train_loop(model, batches, opt, params, steps, out / "loss.csv", device, dtype=dtype, seed=seed)
    save_checkpoint(model, out / "checkpoint")
    return out / "checkpoint"
