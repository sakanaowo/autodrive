"""Plot a phase 2 smoke run (scripts/train_phase2.py): loss of both parts, and per trained sample the future from
above (real vs the trajectory the model wrote before / after training) with the sentences it wrote.

Usage: python scripts/plot_phase2_smoke.py [--run ../data/runs/phase2]   (writes <run>/loss.png, <run>/answers.png)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAST, REAL, BEFORE, AFTER = "tab:blue", "black", "tab:gray", "tab:green"


def plot_loss(run: Path) -> Path:
    s = pd.read_csv(run / "loss.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for col, color, lab in (("traj_loss", "tab:orange", "trajectory (130 targets)"),
                            ("cot_loss", "tab:purple", "CoC sentence (with its markers)")):
        ax.plot(s.step, s[col].clip(lower=1e-4), ".-", color=color, ms=3, lw=1, label=lab)
    ax.set_yscale("log")
    ax.axhline(1e-4, color="gray", lw=0.5, ls="--")
    ax.set(xlabel="step (batch 1)", ylabel="cross entropy", title="phase 2: the two parts of the loss (floored at 1e-4)")
    ax.legend()
    ax = axes[1]
    for col, color, lab in (("traj_acc", "tab:orange", "trajectory"), ("cot_acc", "tab:purple", "CoC sentence")):
        ax.plot(s.step, s[col], ".-", color=color, ms=3, lw=1, label=lab)
    ax.set(xlabel="step", ylabel="accuracy", ylim=(0, 1.02), title="token accuracy (teacher forcing)")
    ax.legend()
    fig.tight_layout()
    out = run / "loss.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def wrap(s: str, n: int = 52) -> str:
    return "\n".join(textwrap.wrap(s, n)) or "(nothing)"


def plot_answers(run: Path) -> Path:
    p = np.load(run / "predictions.npz")
    gens = json.loads((run / "generations.json").read_text())
    real = p["ego_future_xyz"]
    n = len(real)
    fig, axes = plt.subplots(2, n, figsize=(n * 4.2, 9.5), gridspec_kw={"height_ratios": [3, 1.4]})
    for k in range(n):
        ax, tx = axes[0, k], axes[1, k]
        hx = p["ego_history_xyz"][k]
        ax.plot(-hx[:, 1], hx[:, 0], "-", color=PAST, lw=2)
        ax.plot(-real[k, :, 1], real[k, :, 0], "-", color=REAL, lw=2)
        ax.plot(-p["before_xyz"][k, :, 1], p["before_xyz"][k, :, 0], "--", color=BEFORE, lw=1.5)
        ax.plot(-p["after_xyz"][k, :, 1], p["after_xyz"][k, :, 0], ":", color=AFTER, lw=2.5)
        ax.plot(0, 0, "k^", ms=7)
        g = gens[k]
        ax.set_title(f"t0 {g['t0_us'] / 1e6:.2f} s\nat 6.4 s: before {g['before_error_6_4s_m']:.1f} m, "
                     f"after {g['after_error_6_4s_m']:.1f} m", fontsize=9)
        span = max(10.0, float(np.abs(real[k, :, :2]).max()) + 4)
        ax.set_xlim(-span / 2, span / 2)
        ax.set_ylim(min(-6.0, float(hx[:, 0].min()) - 2), span)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
        tx.axis("off")
        clean = lambda s: s.replace("<|cot_start|>", "").replace("<|cot_end|>", "").strip()
        tx.text(0, 1, f"real:\n{wrap(g['real_cot'])}\n\nafter:\n{wrap(clean(g['after_text']))}\n\n"
                      f"before:\n{wrap(clean(g['before_text'])[:160])}", va="top", fontsize=7.5, family="monospace")
    fig.legend(handles=[plt.Line2D([], [], color=c, ls=ls, lw=2, label=lab) for c, ls, lab in [
        (PAST, "-", "past 1.5 s (input)"), (REAL, "-", "real future 6.4 s"),
        (BEFORE, "--", "written before phase 2 (phase 1 model)"), (AFTER, ":", "written after phase 2")]],
        loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle("phase 2 smoke run: the model writes a CoC sentence, then 128 trajectory tokens "
                 "(trained samples, memorised on purpose; m, x right, y forward)", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = run / "answers.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="../data/runs/phase2")
    args = ap.parse_args()
    run = Path(args.run)
    print(plot_loss(run))
    print(plot_answers(run))


if __name__ == "__main__":
    main()
