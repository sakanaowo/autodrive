"""Draw one phase 1 sample (tagdrive.train.export) as the model gets it, from the real collate batch.

Writes two PNGs to <dataset>/viz/:
- <name>_input.png: the 8 x 4 images at the size the processor feeds the model, in conversation order;
- <name>_answer.png: the token sequence (what is input, what the loss is computed on), the future path on the
  front camera, the trajectory from above (real vs decoded from the tokens), and acceleration / curvature.

Usage: python scripts/show_phase1_sample.py [--dataset ../data/samples/phase1] [--sample 0 | --t0 5.0 --clip 0303]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from tagdrive.data.calib import camera_calib_from_period
from tagdrive.data.lidar import project_to_image
from tagdrive.train.collate import Phase1Collator
from tagdrive.train.conversation import VF_CAMERAS
from tagdrive.train.export import resolve
from tagdrive.train.tokens import TrajTokenizer

PAST, FUTURE, DECODED = "tab:blue", "tab:orange", "tab:green"


def pick(records, sample: int | None, clip: str | None, t0: float | None) -> dict:
    if t0 is None:
        return records[sample or 0]
    hits = [r for r in records if r["t0_us"] == int(round(t0 * 1e6)) and (clip is None or clip in r["clip_id"])]
    if not hits:
        raise SystemExit(f"no sample at t0 {t0} s (clip {clip}); t0 must be a valid multiple of 0.1 s")
    return hits[0]


def image_size(batch, processor) -> tuple[int, int, int]:
    """(height, width, vision tokens) of the first image as the processor actually fed it."""
    ip = processor.image_processor
    t, gh, gw = (int(v) for v in batch["image_grid_thw"][0])
    return gh * ip.patch_size, gw * ip.patch_size, t * gh * gw // ip.merge_size ** 2


def draw_input(record, collator, batch, out: Path, title: str) -> None:
    cams = collator.cameras or record["cameras"]
    h, w, tokens = image_size(batch, collator.processor)
    root = collator.image_roots[record["clip_id"]]
    fig, axes = plt.subplots(len(cams), 4, figsize=(4 * 2.6, len(cams) * 2.15))
    for i, cam in enumerate(cams):
        times = record["image_times_us"][cam]
        for j, rel in enumerate(record["images"][cam]):
            ax = axes[i, j]
            ax.imshow(Image.open(root / rel).convert("RGB").resize((w, h), Image.BILINEAR))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"frame {j}: t0 {(times[j] - record['t0_us']) / 1e6:+.2f} s", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{VF_CAMERAS[cam][1]}\n{cam}", fontsize=8)
    fig.suptitle(f"{title}\nmodel input: {len(cams)} cameras x 4 frames, each {w} x {h} px = {tokens} vision tokens "
                 f"(original 1920 x 1536), in conversation order", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def token_strip(ax, ids, labels, collator) -> None:
    """One row per token kind along the sequence, plus the labels row."""
    tok = collator.tokenizer
    image_id = collator.processor.image_token_id
    h0, f0 = collator.ids["history_id0"], collator.ids["future_id0"]
    kinds = np.full(len(ids), 0)  # 0 text
    kinds[ids == image_id] = 1
    kinds[(ids >= h0) & (ids < h0 + collator.hist_vocab)] = 2
    kinds[(ids >= f0) & (ids < f0 + collator.fut_vocab)] = 3
    colors = np.array([[0.75, 0.75, 0.75], [0.55, 0.7, 0.9], matplotlib.colors.to_rgb(PAST),
                       matplotlib.colors.to_rgb(FUTURE)])
    loss = labels != -100
    rows = np.stack([colors[kinds], np.where(loss[:, None], [0.8, 0.1, 0.1], [0.95, 0.95, 0.95])])
    ax.imshow(rows, aspect="auto", interpolation="nearest", extent=(0, len(ids), 2, 0))
    ax.set_yticks([0.5, 1.5], ["token", "loss"])
    ax.set_xlabel("position in the sequence")
    counts = [int((kinds == k).sum()) for k in range(4)]
    ax.legend(handles=[Patch(color=colors[0], label=f"text {counts[0]}"),
                       Patch(color=colors[1], label=f"image {counts[1]}"),
                       Patch(color=colors[2], label=f"past trajectory {counts[2]}"),
                       Patch(color=colors[3], label=f"future trajectory {counts[3]}"),
                       Patch(color=(0.8, 0.1, 0.1), label=f"loss on {int(loss.sum())} positions, rest -100")],
              loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=5, fontsize=8, frameon=False)
    ax.set_title(f"token sequence: {len(ids)} tokens (system, then images per camera, past, prompt | answer)",
                 fontsize=10)
    del tok


def decoded_actions(tokens, settings) -> np.ndarray:
    """(64, 2) accel, curvature from the future bins: undo binning over [-10, 10] std, then mean/std."""
    cfg = settings["future_traj_tokenizer_cfg"]
    space = cfg["action_space_cfg"]
    lo, hi, n = np.array(cfg["dims_min"]), np.array(cfg["dims_max"]), cfg["num_bins"]
    norm = np.asarray(tokens, dtype=float).reshape(-1, 2) / (n - 1) * (hi - lo) + lo
    return norm * [space["accel_std"], space["curvature_std"]] + [space["accel_mean"], space["curvature_mean"]]


def draw_answer(record, collator, batch, tok: TrajTokenizer, arrays, meta, out: Path, title: str) -> None:
    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.32, 1.25, 0.8], width_ratios=[1.5, 1, 1], hspace=0.45)
    token_strip(fig.add_subplot(gs[0, :]), batch["input_ids"][0].numpy(), batch["labels"][0].numpy(), collator)

    hx, hr, fx = arrays["ego_history_xyz"], arrays["ego_history_rot"], arrays["ego_future_xyz"]
    past_dec = tok.decode_history(record["history_tokens"])
    fut_dec, _ = tok.decode_future(hx, hr, record["future_tokens"])

    # front camera at t0 with the paths on the road
    ax = fig.add_subplot(gs[1, 0])
    clip = meta["clips"][record["clip_id"]]
    calib = camera_calib_from_period(json.loads((resolve(collator.dir, clip["prepared_dir"]) / "calibration.json").read_text()),
                                     "CAM_P_F", 0.0)
    ax.imshow(Image.open(collator.image_roots[record["clip_id"]] / record["images"]["CAM_P_F"][-1]).convert("RGB"))
    for xyz, color, ls, label in [(fx, FUTURE, "-", "future, real (answer)"),
                                  (fut_dec, DECODED, "--", "future, decoded from the 128 tokens")]:
        uv, _, _ = project_to_image(calib, xyz)
        if len(uv) > 1:
            ax.plot(uv[:, 0], uv[:, 1], color=color, ls=ls, lw=2.5, label=label)
    ax.set_title("CAM_P_F at t0 (last input frame), future path on the road", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.axis("off")

    # from above, vehicle frame at t0
    ax = fig.add_subplot(gs[1, 1:])
    ax.plot(-hx[:, 1], hx[:, 0], "o-", color=PAST, ms=3, label="past 1.5 s, real (input)")
    ax.plot(-past_dec[:, 1], past_dec[:, 0], "x", color="navy", ms=5, label="past, decoded from the 45 tokens")
    ax.plot(-fx[:, 1], fx[:, 0], "o-", color=FUTURE, ms=3, label="future 6.4 s, real (answer)")
    ax.plot(-fut_dec[:, 1], fut_dec[:, 0], "--", color=DECODED, lw=2, label="future, decoded from the 128 tokens")
    ax.plot(0, 0, "k^", ms=10, label="ego at t0")
    ax.set_xlabel("right (m)")
    ax.set_ylabel("forward (m)")
    side = max(8.0, float(np.abs(np.r_[hx[:, 1], fx[:, 1]]).max()) + 3)
    ax.set_xlim(-side, side)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    chk = record["checks"]
    ax.set_title(f"trajectory from above (vehicle frame at t0); decoded vs real on the road: max "
                 f"{chk['future_xy_err_max_m'] * 100:.0f} cm, height change {chk['future_z_drop_m']:.2f} m (not encoded)",
                 fontsize=9)

    # actions
    t = arrays["ego_future_tvals"]
    act = arrays["action"]
    dec = decoded_actions(record["future_tokens"], meta["traj_tokenizer"])
    for k, (name, unit) in enumerate([("acceleration", "m/s²"), ("curvature", "1/m")]):
        ax = fig.add_subplot(gs[2, k])
        ax.plot(t, act[:, k], color=FUTURE, lw=2, label="from the real path (action expert target)")
        ax.step(t, dec[:, k], where="mid", color=DECODED, ls="--", label="from the tokens")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("time after t0 (s)")
        ax.set_ylabel(f"{name} ({unit})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(f"{name}: 64 steps, 2 tokens per step", fontsize=10)
    speed = np.linalg.norm(np.diff(np.vstack([hx[-2:], fx[:1]]), axis=0)[-1]) / 0.1
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    ax.text(0, 1, "\n".join([
        f"sample  {record['id'].split('/')[0][:13]} ... / t0 {record['t0_us'] / 1e6:.1f} s",
        f"speed at t0  {speed:.1f} m/s ({speed * 3.6:.0f} km/h)",
        f"cameras  {len(collator.cameras or record['cameras'])} x 4 frames",
        f"past tokens  {record['history_tokens'][:6]} ...",
        f"future tokens  {record['future_tokens'][:6]} ...",
        "  (pairs: accel bin, curvature bin)",
        f"split  {record['split']}",
    ]), va="top", family="monospace", fontsize=9)
    fig.suptitle(f"{title}\nwhat the model must answer (assistant turn) and how it is scored", fontsize=11)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="../data/samples/phase1")
    ap.add_argument("--processor", default="../data/hf/Qwen3-VL-8B-Instruct")
    ap.add_argument("--sample", type=int, help="record index in samples.jsonl (default 0)")
    ap.add_argument("--clip", help="part of the clip id, with --t0")
    ap.add_argument("--t0", type=float, help="t0 in seconds")
    ap.add_argument("--cameras", nargs="+")
    args = ap.parse_args()

    collator = Phase1Collator.from_pretrained(args.dataset, args.processor, args.cameras)
    record = pick(collator.records, args.sample, args.clip, args.t0)
    meta = collator.meta
    tok = TrajTokenizer(meta["traj_tokenizer"])
    arrays = np.load(collator.dir / record["arrays"])
    batch = collator([record])

    out_dir = collator.dir / "viz"
    out_dir.mkdir(exist_ok=True)
    name = f"{record['clip_id'][:13]}_t0_{record['t0_us'] / 1e6:.1f}s"
    title = f"phase 1 sample {record['clip_id'][:13]}, t0 = {record['t0_us'] / 1e6:.1f} s"
    draw_input(record, collator, batch, out_dir / f"{name}_input.png", title)
    draw_answer(record, collator, batch, tok, arrays, meta, out_dir / f"{name}_answer.png", title)
    print(out_dir / f"{name}_input.png")
    print(out_dir / f"{name}_answer.png")


if __name__ == "__main__":
    main()
