"""Plot a phase 1 smoke run: loss curves of both stages and, per trained sample, the future from above
(real vs the expert's sample vs the VLM's own tokens decoded). Reads the outputs of train_phase1_stage1/2.py.

Usage: python scripts/plot_phase1_smoke.py [--runs ../data/runs]   (writes <runs>/loss.png, <runs>/trajectories.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAST, REAL, EXPERT, VLM = "tab:blue", "black", "tab:orange", "tab:green"


def smooth(y: pd.Series, n: int) -> pd.Series:
    return y.rolling(n, min_periods=1, center=True).mean()


def plot_loss(runs: Path) -> Path:
    s1, s2 = pd.read_csv(runs / "stage1/loss.csv"), pd.read_csv(runs / "stage2/loss.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    ax = axes[0]
    ax.plot(s1.step, s1.loss, ".", color="gray", ms=3, label="per step")
    ax.plot(s1.step, smooth(s1.loss, 16), color="tab:red", label="mean over 16 steps")
    ax.set_yscale("log")
    ax.set(xlabel="step (batch 1)", ylabel="cross entropy", title="stage 1: VLM, next-token loss on 130 positions")
    ax.legend()

    ax = axes[1]
    ax.plot(s1.step, s1.acc, ".", color="gray", ms=3)
    ax.plot(s1.step, smooth(s1.acc, 16), color="tab:red")
    ax.set(xlabel="step", ylabel="accuracy", ylim=(0, 1), title="stage 1: token accuracy (teacher forcing)")

    ax = axes[2]
    ax.plot(s2["update"], s2.loss, ".", color="gray", ms=2, alpha=0.5, label="per update")
    ax.plot(s2["update"], smooth(s2.loss, 128), color="tab:red", label="mean over 128 updates")
    ax.set(xlabel="expert update (8 per VLM prefill)", ylabel="MSE", ylim=(0, 3),
           title="stage 2: action expert, flow matching loss")
    ax.legend()

    fig.tight_layout()
    out = runs / "loss.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def plot_trajectories(runs: Path) -> Path:
    p = np.load(runs / "stage2/predictions.npz")
    real = p["ego_future_xyz"]
    n = len(real)
    cols = 4
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(cols * 4, (n + cols - 1) // cols * 4.6))
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        hx = p["ego_history_xyz"][k]
        ax.plot(-hx[:, 1], hx[:, 0], "-", color=PAST, lw=2)
        ax.plot(-real[k, :, 1], real[k, :, 0], "-", color=REAL, lw=2)
        ax.plot(-p["expert_xyz"][k, :, 1], p["expert_xyz"][k, :, 0], "--", color=EXPERT, lw=2)
        ax.plot(-p["vlm_xyz"][k, :, 1], p["vlm_xyz"][k, :, 0], ":", color=VLM, lw=2.5)
        ax.plot(0, 0, "k^", ms=7)
        ex = np.linalg.norm(p["expert_xyz"][k, -1, :2] - real[k, -1, :2])
        ev = np.linalg.norm(p["vlm_xyz"][k, -1, :2] - real[k, -1, :2])
        clip, t0 = str(p["ids"][k]).split("/")
        ax.set_title(f"{clip[:13]}, t0 {int(t0) / 1e6:.1f} s\nat 6.4 s: expert {ex:.1f} m, VLM {ev:.1f} m", fontsize=9)
        span = max(10.0, float(np.abs(real[k, :, :2]).max()) + 4)
        ax.set_xlim(-span / 2, span / 2)
        ax.set_ylim(min(-6.0, float(hx[:, 0].min()) - 2), span)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    fig.legend(handles=[plt.Line2D([], [], color=c, ls=ls, lw=2, label=lab) for c, ls, lab in [
        (PAST, "-", "past 1.5 s (input)"), (REAL, "-", "real future 6.4 s"),
        (EXPERT, "--", "action expert (flow matching, 10 Euler steps)"),
        (VLM, ":", "VLM's own 128 tokens, decoded")]], loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle("phase 1 smoke run: the 16 trained samples from above (m, x right, y forward); "
                 "memorised on purpose, not a held-out test", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = runs / "trajectories.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../data/runs", help="folder with stage1/ and stage2/")
    args = ap.parse_args()
    runs = Path(args.runs)
    print(plot_loss(runs))
    print(plot_trajectories(runs))


if __name__ == "__main__":
    main()
