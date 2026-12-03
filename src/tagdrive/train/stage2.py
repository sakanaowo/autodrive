"""Phase 1, stage 2: a small action expert learns by flow matching on the frozen stage 1 VLM, then predicts the
future of the trained samples. Same in both modes: the VLM is frozen whatever form stage 1 saved it in (`adapter/`
or `checkpoint/`), and the expert is new and small, so it always trains in full.

Each step runs the VLM once (the prefix up to <|traj_future_start|>) and then `inner` expert updates on it, each
with fresh noise and time. Writes `samples.txt`, `loss.csv`, `expert/` (weights + settings) and `predictions.npz`
with, per sample, the real future, the expert's (Euler, 10 steps) and the VLM's own 128 tokens decoded.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from .expert import DEFAULT_CONFIG, ActionExpert, Prefix, expert_settings, greedy_future_tokens
from .tokens import TrajTokenizer
from .vlm import base_model, load_phase1, to_device


def errors(pred: np.ndarray, real: np.ndarray) -> tuple[float, float]:
    """Mean and final distance on the road plane (m)."""
    d = np.linalg.norm(pred[..., :2] - real[..., :2], axis=-1)
    return float(d.mean()), float(d[..., -1].mean())


def train_stage2(collator, records: list[dict], vlm_dir: Path, out: Path, model_id: str,
                 config: str | Path = DEFAULT_CONFIG, steps: int = 160, inner: int = 8, lr: float = 3e-4,
                 hidden: int = 512, intermediate: int = 1024, heads: int = 8, seed: int = 0, device=0,
                 adam_8bit: bool = True, vlm=None) -> dict[str, float]:
    """Train the expert on `records` and predict them. `vlm`: an already loaded VLM (tests); default: load
    `vlm_dir` with `load_phase1`. `heads` must be a multiple of the VLM's KV heads. Returns the errors (m)."""
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = [r["id"] for r in records]
    (out / "samples.txt").write_text("".join(f"{i}\n" for i in ids))
    batches = [collator([r]) for r in records]
    tid = collator.ids
    if vlm is None:
        vlm, _, _ = load_phase1(vlm_dir, model_id, tid["history_id0"], len(collator.tokenizer), trainable=False,
                             device=device)
    dtype = next(base_model(vlm).parameters()).dtype
    expert = ActionExpert(base_model(vlm).config.text_config, expert_settings(config), hidden, intermediate,
                          heads).to(device)
    params = [p for p in expert.parameters() if p.requires_grad]
    if adam_8bit:
        import bitsandbytes as bnb  # optional: 8-bit Adam states to fit a 12 GB GPU

        opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    expert.train()
    with open(out / "loss.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "update", "sample", "loss", "seconds"])
        order: list[int] = []
        update = 0
        for step in range(1, steps + 1):
            if not order:
                order = list(rng.permutation(len(batches)))
            i = order.pop()
            t = time.time()
            batch = to_device(batches[i], device, dtype)
            prefix = Prefix(vlm, batch, tid["future_start"])
            losses = []
            for _ in range(inner):
                loss = expert.loss(batch, prefix)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                update += 1
                losses.append(loss.item())
                log.writerow([step, update, i, f"{losses[-1]:.4f}", ""])
            f.flush()
            del prefix
            print(f"step {step:4d}  sample {i:3d}  loss {np.mean(losses):7.4f}  {time.time() - t:.1f} s")
    expert.save(out / "expert")

    expert.eval()
    traj = TrajTokenizer(collator.meta["traj_tokenizer"])
    keys = ("ego_history_xyz", "ego_future_xyz", "expert_xyz", "vlm_xyz", "vlm_tokens", "future_tokens")
    pred = {k: [] for k in keys}
    for r, b in zip(records, batches):
        batch = to_device(b, device, dtype)
        prefix = Prefix(vlm, batch, tid["future_start"])
        bins = greedy_future_tokens(vlm, prefix, tid["future_id0"], collator.fut_vocab, collator.num_fut)[0].cpu()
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
    result = {}
    for name in ("expert", "vlm"):
        result[f"{name}_mean_m"], result[f"{name}_final_m"] = errors(pred[f"{name}_xyz"], real)
        print(f"{name:6s}  mean error {result[f'{name}_mean_m']:.2f} m, "
              f"error at 6.4 s {result[f'{name}_final_m']:.2f} m")
    result["vlm_token_acc"] = float((pred["vlm_tokens"] == pred["future_tokens"]).mean())
    return result
