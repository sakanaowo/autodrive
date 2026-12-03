"""One train sample as the model gets it, from the real collate batch (pipeline step P1.2):

- `conversation_text`: the messages, then the string after the chat template (what the processor reads);
- `tokens_text`: the token sequence after the processor and the trajectory fill, by segment, and the loss positions;
- `draw_input`: the 8 x 4 images at the size the processor feeds them, in conversation order;
- `draw_answer`: the token sequence (input vs loss), the future path on the front camera, the trajectory from above
  (real vs decoded from the tokens), and acceleration / curvature.

And the results of a run: phase 1 (step P1.5) `plot_phase1_loss`, `plot_phase1_trajectories`; phase 2 (step P2.7)
`plot_phase2_loss`, `plot_phase2_answers`.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image

from tagdrive.data.lidar import project_to_image

from .conversation import VF_CAMERAS
from .tokens import TrajTokenizer

PAST, FUTURE, DECODED = "tab:blue", "tab:orange", "tab:green"
REAL, EXPERT, VLM_COLOR = "black", "tab:orange", "tab:green"
BEFORE_COLOR, AFTER_COLOR = "tab:gray", "tab:green"
KINDS = ("text", "image", "past trajectory", "future trajectory")
_REPEAT = re.compile(r"((<\|[a-z_]+\|>))\2+")


def collapse(text: str) -> str:
    """`<|traj_future|>` x 128 -> `<|traj_future|> ×128`."""
    return _REPEAT.sub(lambda m: f"{m.group(2)} ×{len(m.group(0)) // len(m.group(2))}", text)


def conversation_text(record: dict[str, Any], messages: list[dict[str, Any]], chat_text: str, base: Path) -> str:
    """Image paths are shown relative to `base` (VF/data)."""
    lines = [f"# Hội thoại của mẫu {record['id']}",
             f"# Phần 1: messages (tagdrive.train.conversation.build_messages); ảnh là JPG, đường dẫn tính từ {base.name}/",
             ""]
    for m in messages:
        lines.append(f"[{m['role']}]")
        for item in m["content"]:
            body = os.path.relpath(item["image"], base) if item["type"] == "image" else collapse(item["text"])
            lines.append(f"  {item['type']}: {body}")
        lines.append("")
    lines += ["# Phần 2: chuỗi sau chat template, đầu vào của processor (token lặp lại gộp thành ×N);",
              "# processor thay mỗi <|image_pad|> bằng các token ảnh, collate điền bin quỹ đạo vào <|traj_*|>", "",
              collapse(chat_text)]
    return "\n".join(lines) + "\n"


def token_kinds(ids: np.ndarray, collator) -> np.ndarray:
    """0 text, 1 image, 2 past trajectory bin, 3 future trajectory bin."""
    h0, f0 = collator.ids["history_id0"], collator.ids["future_id0"]
    kinds = np.zeros(len(ids), dtype=int)
    kinds[ids == collator.processor.image_token_id] = 1
    kinds[(ids >= h0) & (ids < h0 + collator.hist_vocab)] = 2
    kinds[(ids >= f0) & (ids < f0 + collator.fut_vocab)] = 3
    return kinds


def tokens_text(record: dict[str, Any], batch, collator) -> str:
    ids, labels = batch["input_ids"][0].numpy(), batch["labels"][0].numpy()
    kinds, loss = token_kinds(ids, collator), labels != -100
    tok = collator.tokenizer
    lines = [f"# Chuỗi token của mẫu {record['id']}: {len(ids)} token, {int(loss.sum())} vị trí tính loss "
             "(các vị trí khác có nhãn -100)", "",
             f"{'vị trí':>13}  {'số token':>8}  {'loại':<18} {'loss':<5} nội dung"]
    start = 0
    for i in range(1, len(ids) + 1):
        if i < len(ids) and kinds[i] == kinds[start] and loss[i] == loss[start]:
            continue
        seg = ids[start:i]
        if kinds[start] == 0:
            body = collapse(tok.decode(seg)).replace("\n", "\\n")
            body = body if len(body) <= 110 else body[:107] + "..."
        elif kinds[start] == 1:
            body = "<|image_pad|> (token ảnh)"
        else:
            id0 = collator.ids["history_id0" if kinds[start] == 2 else "future_id0"]
            body = f"bin {(seg[:6] - id0).tolist()}{' ...' if len(seg) > 6 else ''}"
        lines.append(f"{start:>6}-{i - 1:<6}  {len(seg):>8}  {KINDS[kinds[start]]:<18} {'có' if loss[start] else '':<5} {body}")
        start = i
    lines += ["", f"# {len(record['history_tokens'])} token quá khứ (bin, chưa cộng offset {collator.ids['history_id0']}):",
              str(record["history_tokens"]), "",
              f"# {len(record['future_tokens'])} token tương lai, từng cặp (bin gia tốc, bin độ cong), "
              f"chưa cộng offset {collator.ids['future_id0']}:",
              str(record["future_tokens"])]
    return "\n".join(lines) + "\n"


def image_size(batch, processor) -> tuple[int, int, int]:
    """(height, width, vision tokens) of the first image as the processor fed it; the token count is checked
    against the image tokens of the sequence."""
    ip = processor.image_processor
    t, gh, gw = (int(v) for v in batch["image_grid_thw"][0])
    tokens = t * gh * gw // ip.merge_size ** 2
    n_img = len(batch["image_grid_thw"])
    in_seq = int((batch["input_ids"][0] == processor.image_token_id).sum())
    if tokens * n_img != in_seq:
        raise ValueError(f"{n_img} images x {tokens} tokens != {in_seq} image tokens in the sequence")
    return gh * ip.patch_size, gw * ip.patch_size, tokens


def draw_input(record, arrays, collator, batch, out: Path, title: str) -> None:
    cams = collator.cameras or record["cameras"]
    h, w, tokens = image_size(batch, collator.processor)
    root = collator.image_roots[record["clip_id"]]
    first = Image.open(root / record["images"][cams[0]][0])
    fig, axes = plt.subplots(len(cams), 4, figsize=(4 * 2.6, len(cams) * 2.15), squeeze=False)
    for i, cam in enumerate(cams):
        times = arrays["absolute_timestamps"][record["cameras"].index(cam)]
        for j, rel in enumerate(record["images"][cam]):
            ax = axes[i, j]
            ax.imshow(Image.open(root / rel).convert("RGB").resize((w, h), Image.BILINEAR))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"frame {j}: t0 {(times[j] - record['t0_us']) / 1e6:+.2f} s", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{VF_CAMERAS[cam][1]}\n{cam}", fontsize=8)
    fig.suptitle(f"{title}\nmodel input: {len(cams)} cameras x 4 frames, each {w} x {h} px = {tokens} vision tokens "
                 f"(original {first.width} x {first.height}), in conversation order", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))  # room for the two-line title
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def _token_strip(ax, ids, labels, collator) -> None:
    kinds, loss = token_kinds(ids, collator), labels != -100
    colors = np.array([[0.75, 0.75, 0.75], [0.55, 0.7, 0.9], matplotlib.colors.to_rgb(PAST),
                       matplotlib.colors.to_rgb(FUTURE)])
    rows = np.stack([colors[kinds], np.where(loss[:, None], [0.8, 0.1, 0.1], [0.95, 0.95, 0.95])])
    ax.imshow(rows, aspect="auto", interpolation="nearest", extent=(0, len(ids), 2, 0))
    ax.set_yticks([0.5, 1.5], ["token", "loss"])
    ax.set_xlabel("position in the sequence")
    counts = [int((kinds == k).sum()) for k in range(4)]
    ax.legend(handles=[Patch(color=colors[k], label=f"{KINDS[k]} {counts[k]}") for k in range(4)]
              + [Patch(color=(0.8, 0.1, 0.1), label=f"loss on {int(loss.sum())} positions, rest -100")],
              loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=5, fontsize=8, frameon=False)
    ax.set_title(f"token sequence: {len(ids)} tokens (system, then images per camera, past, prompt | answer)",
                 fontsize=10)


def draw_answer(record, arrays, collator, batch, tok: TrajTokenizer, calib, checks: dict,
                out: Path, title: str) -> None:
    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.32, 1.25, 0.8], width_ratios=[1.5, 1, 1], hspace=0.45)
    _token_strip(fig.add_subplot(gs[0, :]), batch["input_ids"][0].numpy(), batch["labels"][0].numpy(), collator)

    hx, hr = arrays["ego_history_xyz"], arrays["ego_history_rot"]
    fx, fr = arrays["ego_future_xyz"], arrays["ego_future_rot"]
    past_dec = tok.decode_history(record["history_tokens"])
    fut_dec, _ = tok.decode_future(hx, hr, record["future_tokens"])

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(Image.open(collator.image_roots[record["clip_id"]] / record["images"]["CAM_P_F"][-1]).convert("RGB"))
    for xyz, color, ls, label in [(fx, FUTURE, "-", "future, real (answer)"),
                                  (fut_dec, DECODED, "--", "future, decoded from the 128 tokens")]:
        uv, _, _ = project_to_image(calib, xyz)
        if len(uv) > 1:
            ax.plot(uv[:, 0], uv[:, 1], color=color, ls=ls, lw=2.5, label=label)
    ax.set_title("CAM_P_F at t0 (last input frame), future path on the road", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.axis("off")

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
    ax.set_title(f"trajectory from above (vehicle frame at t0); decoded vs real on the road: max "
                 f"{checks['future_xy_err_max_m'] * 100:.0f} cm, height change {checks['future_z_drop_m']:.2f} m "
                 "(not encoded)", fontsize=9)

    t = arrays["ego_future_tvals"]
    real = tok.future_actions(hx, hr, fx, fr)
    dec = tok.actions_from_tokens(record["future_tokens"])
    for k, (name, unit) in enumerate([("acceleration", "m/s²"), ("curvature", "1/m")]):
        ax = fig.add_subplot(gs[2, k])
        ax.plot(t, real[:, k], color=FUTURE, lw=2, label="from the real path (action expert target)")
        ax.step(t, dec[:, k], where="mid", color=DECODED, ls="--", label="from the tokens")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("time after t0 (s)")
        ax.set_ylabel(f"{name} ({unit})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(f"{name}: 64 steps, 2 tokens per step", fontsize=10)
    speed = float(np.linalg.norm(fx[0, :2] - hx[-1, :2])) / 0.1
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    ax.text(0, 1, "\n".join([
        f"sample  {record['clip_id'][:13]} ... / t0 {record['t0_us'] / 1e6:.1f} s",
        f"speed at t0  {speed:.1f} m/s ({speed * 3.6:.0f} km/h)",
        f"cameras  {len(collator.cameras or record['cameras'])} x 4 frames",
        f"past tokens  {record['history_tokens'][:6]} ...",
        f"future tokens  {record['future_tokens'][:6]} ...",
        "  (pairs: accel bin, curvature bin)",
    ]), va="top", family="monospace", fontsize=9)
    fig.suptitle(f"{title}\nwhat the model must answer (assistant turn) and how it is scored", fontsize=11)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def smooth(y: pd.Series, n: int) -> pd.Series:
    return y.rolling(n, min_periods=1, center=True).mean()


def plot_phase1_loss(stage1_csv: Path, stage2_csv: Path, out: Path) -> Path:
    """Loss curves of both stages of phase 1: stage 1 cross entropy and token accuracy, stage 2 flow matching."""
    s1, s2 = pd.read_csv(stage1_csv), pd.read_csv(stage2_csv)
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
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def plot_phase1_trajectories(predictions: Path, out: Path, mode: str = "smoke") -> Path:
    """Per trained sample, the future from above: real vs the expert's sample vs the VLM's own tokens decoded."""
    p = np.load(predictions)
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
        ax.plot(-p["vlm_xyz"][k, :, 1], p["vlm_xyz"][k, :, 0], ":", color=VLM_COLOR, lw=2.5)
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
        (VLM_COLOR, ":", "VLM's own 128 tokens, decoded")]], loc="lower center", ncol=4, fontsize=10, frameon=False)
    note = "memorised on purpose, not a held-out test" if mode == "smoke" else "trained samples, not a held-out test"
    mode_label = f" {mode}" if mode else ""
    fig.suptitle(f"phase 1{mode_label} run: the {n} trained samples from above (m, x right, y forward); {note}",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def plot_phase2_loss(loss_csv: Path, out: Path) -> Path:
    """Phase 2: the two parts of the loss (trajectory, CoC sentence) and their token accuracy."""
    s = pd.read_csv(loss_csv)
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
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def wrap(s: str, n: int = 52) -> str:
    return "\n".join(textwrap.wrap(s, n)) or "(nothing)"


def plot_phase2_answers(predictions: Path, generations: Path, out: Path, mode: str = "smoke") -> Path:
    """Per trained sample: the future from above (real, written before / after phase 2) and the sentences."""
    p = np.load(predictions)
    gens = json.loads(Path(generations).read_text())
    real = p["ego_future_xyz"]
    n = len(real)
    fig, axes = plt.subplots(2, n, figsize=(n * 4.2, 9.5), gridspec_kw={"height_ratios": [3, 1.4]}, squeeze=False)
    for k in range(n):
        ax, tx = axes[0, k], axes[1, k]
        hx = p["ego_history_xyz"][k]
        ax.plot(-hx[:, 1], hx[:, 0], "-", color=PAST, lw=2)
        ax.plot(-real[k, :, 1], real[k, :, 0], "-", color=REAL, lw=2)
        ax.plot(-p["before_xyz"][k, :, 1], p["before_xyz"][k, :, 0], "--", color=BEFORE_COLOR, lw=1.5)
        ax.plot(-p["after_xyz"][k, :, 1], p["after_xyz"][k, :, 0], ":", color=AFTER_COLOR, lw=2.5)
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
        (BEFORE_COLOR, "--", "written before phase 2 (phase 1 model)"), (AFTER_COLOR, ":", "written after phase 2")]],
        loc="lower center", ncol=4, fontsize=10, frameon=False)
    note = "trained samples, memorised on purpose" if mode == "smoke" else "trained samples"
    mode_label = f" {mode}" if mode else ""
    fig.suptitle(f"phase 2{mode_label} run: the model writes a CoC sentence, then 128 trajectory tokens "
                 f"({note}; m, x right, y forward)", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out
