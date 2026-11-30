"""Visual checks: lateral offset over time, annotated video, lane lines on the image, ego meta-actions,
label video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data.lidar import project_to_image


def draw_lane(img, calib, left: float, right: float, xs=np.arange(4.0, 30.0, 0.5), color=(0, 255, 0), thickness=3):
    """Ego-lane borders y = left / y = right, projected from the ground plane."""
    for y in (left, right):
        pts = np.c_[xs, np.full_like(xs, y), np.full_like(xs, calib.ground_z)]
        uv, _, _ = project_to_image(calib, pts)
        if len(uv) > 1:
            cv2.polylines(img, [uv.astype(np.int32)], False, color, thickness)


NEAR_LANE_M = 3.5  # plot only tracks that come within one lane width of the ego


def _relevant_ids(tracks: pd.DataFrame, config) -> list:
    near = tracks[(tracks["x_fwd"] >= config.min_fwd_m) & (tracks["x_fwd"] <= config.max_fwd_m)
                  & (tracks["y_lat"].abs() < NEAR_LANE_M)]
    return sorted(near["id"].unique())


def plot_lateral(tracks: pd.DataFrame, tags, config, path: str | Path, lane: pd.DataFrame | None = None) -> None:
    """y_lat over time for tracks that come near the ego lane; tagged tracks highlighted."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tagged = {g.attributes["track_id"]: g for g in tags}
    fig, ax = plt.subplots(figsize=(12, 5))
    if lane is None:
        ax.axhspan(-config.lane_half_width_m, config.lane_half_width_m, color="green", alpha=0.12, label="ego lane")
    else:
        ax.fill_between(lane["t"], lane["right_m"], lane["left_m"], color="green", alpha=0.12, label="ego lane (paint)")
        ax.axhspan(-config.lane_half_width_m, config.lane_half_width_m, fill=False, ls="--", ec="gray", label="ego-centered lane")
    for tid in _relevant_ids(tracks, config):
        tr = tracks[tracks["id"] == tid].sort_values("t")
        ahead = (tr["x_fwd"] >= config.min_fwd_m) & (tr["x_fwd"] <= config.max_fwd_m)
        y = tr["y_lat"].where(ahead)
        if tid in tagged:
            ax.plot(tr["t"], y, lw=2.5, color="red", label=f"id {tid} (cut_in)")
            g = tagged[tid]
            for t, ls in ((g.start_s, ":"), (g.attributes["enter_s"], "--"), (g.end_s, "-")):
                ax.axvline(t, color="red", ls=ls, lw=1)
        else:
            ax.plot(tr["t"], y, lw=1, alpha=0.6, label=f"id {tid}")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("lateral offset y (m, left +)")
    ax.set_ylim(-2 * NEAR_LANE_M, 2 * NEAR_LANE_M)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_annotated(clip, tracks: pd.DataFrame, tags, config, path: str | Path, lane: pd.DataFrame | None = None,
                    scale: float = 0.5) -> None:
    """Video with boxes, ids, metric position and lane lines; red while a tag is active."""
    times = clip.front.timestamps()
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 30.0
    w, h = clip.calib.image_size
    size = (int(w * scale), int(h * scale))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    active = [(g.attributes["track_id"], g.start_s, g.end_s) for g in tags]
    try:
        for frame, (t, img) in enumerate(clip.front):
            if lane is None:
                left, right = config.lane_half_width_m, -config.lane_half_width_m
            else:
                left = float(np.interp(t, lane["t"], lane["left_m"]))
                right = float(np.interp(t, lane["t"], lane["right_m"]))
            draw_lane(img, clip.calib, left, right)
            for r in by_frame.get(frame, pd.DataFrame()).itertuples():
                hot = any(r.id == i and s <= t <= e for i, s, e in active)
                color = (0, 0, 255) if hot else (255, 255, 255)
                cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 3)
                label = f"{r.id} {r.x_fwd:.1f}m y{r.y_lat:+.1f}" if np.isfinite(r.x_fwd) else f"{r.id}"
                cv2.putText(img, label, (int(r.x1), int(r.y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(img, f"t={t:5.2f}s", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 255), 4)
            writer.write(cv2.resize(img, size))
    finally:
        writer.release()


def plot_ego(ego, tags, path: str | Path) -> None:
    """Speed and heading change of the ego over time, with the meta-action segments shaded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    a1.plot(ego.t, ego.speed, color="k")
    a1.set_ylabel("speed (m/s)")
    a2.plot(ego.t, np.degrees(ego.heading - ego.heading[0]), color="k")
    a2.set_ylabel("heading change (deg, left +)")
    a2.set_xlabel("clip time (s)")
    for i, g in enumerate(tags):
        ax = a1 if ".long." in g.tag else a2
        ax.axvspan(g.start_s, g.end_s, alpha=0.15, color=f"C{i % 10}")
        ax.text((g.start_s + g.end_s) / 2, ax.get_ylim()[1], g.attributes["caption"], ha="center", va="top",
                fontsize=8)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_label_video(camera_dir: str | Path, path: str | Path, scale: float = 0.5) -> tuple[int, float]:
    """Raw camera video with a large clock (seconds from the first frame), for labeling events by eye: no
    detections drawn, so labels are not biased by the tagger. -> (frames, fps)."""
    from .data.frames import FrameSource

    src = FrameSource(camera_dir)
    times = src.timestamps()
    fps = (len(times) - 1) / (times[-1] - times[0])
    writer = None
    for t, img in src:
        h, w = img.shape[:2]
        size = (int(w * scale), int(h * scale))
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        small = cv2.resize(img, size)
        cv2.rectangle(small, (0, 0), (260, 60), (0, 0, 0), -1)
        cv2.putText(small, f"t={t:6.2f}s", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
        writer.write(small)
    writer.release()
    return len(times), fps


def plot_keyframes(sel, front_t0_us: int, title: str, path: str | Path) -> None:
    """Timeline of the keyframe choice of one clip (pipeline step P2.1): meta-action segments (longitudinal,
    lateral), cut-in tags, the window where a keyframe has 2 s before and 6 s after, and the keyframes (kept or
    skipped, with why)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {"ego.long": 2, "ego.lat": 1, "cut_in": 0}
    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.axvspan(sel.lo_us / 1e6, sel.hi_us / 1e6, color="tab:green", alpha=0.08, label="keyframe window")
    for i, g in enumerate(sel.meta_tags):
        y = rows["ego.long" if ".long." in g.tag else "ego.lat"]
        ax.broken_barh([(g.start_s, g.end_s - g.start_s)], (y - 0.35, 0.7), color=f"C{i % 10}", alpha=0.5)
        ax.text((g.start_s + g.end_s) / 2, y, g.tag.split(".")[-1], ha="center", va="center", fontsize=7)
    for g in sel.cut_in_tags:
        s = front_t0_us / 1e6 + g.start_s
        ax.broken_barh([(s, g.end_s - g.start_s)], (-0.35, 0.7), color="tab:red", alpha=0.5)
        ax.text(s + (g.end_s - g.start_s) / 2, 0, f"cut-in id {g.attributes.get('track_id')}", ha="center",
                va="center", fontsize=7)
    for k in sel.keyframes:
        ok = k.status == "ok"
        ax.axvline(k.t_us / 1e6, color="black" if ok else "gray", ls="-" if ok else ":", lw=1.5 if ok else 1)
        ax.text(k.t_us / 1e6, 2.62, f"{k.t_us / 1e6:.2f}" + ("" if ok else f"\n{k.status[:18]}"), ha="center",
                va="bottom", fontsize=7, color="black" if ok else "gray")
    ax.set_yticks([0, 1, 2], ["cut-in (T3)", "lateral (T2)", "longitudinal (T2)"])
    ax.set_ylim(-0.6, 3.1)
    ax.set_xlabel("clip time (s); black = keyframe kept, gray dotted = skipped")
    n_ok = sum(k.status == "ok" for k in sel.keyframes)
    ax.set_title(f"{title}: {n_ok} keyframe(s) kept of {len(sel.keyframes)}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
