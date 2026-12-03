"""VLM input of one keyframe: 2 Hz front frames (original JPG bytes) and the prompt text."""

from __future__ import annotations

import numpy as np

from ..prep.egomotion import interpolate
from ..prep.sample import PreparedClip
from ..schema import Tag
from . import prompts as P
from .config import CocConfig
from .openai_client import Image


class FrameGap(ValueError):
    pass


def latest_frame_idx(frame_t: np.ndarray, times_us: np.ndarray, max_age_us: int | None = None) -> np.ndarray:
    """Index of the latest frame at or before each time (the loader B rule). Raises FrameGap when a time
    has no frame before it, lies after the last frame, or its frame is older than max_age_us."""
    times_us = np.asarray(times_us)
    idx = np.searchsorted(frame_t, times_us, side="right") - 1
    if (idx < 0).any():
        raise FrameGap(f"no frame at or before {int(times_us[idx < 0][0])} us")
    if times_us.max() > frame_t[-1]:
        raise FrameGap(f"{int(times_us.max())} us after the last frame {int(frame_t[-1])} us")
    if max_age_us is not None:
        age = times_us - frame_t[idx]
        if (age > max_age_us).any():
            k = int(np.argmax(age))
            raise FrameGap(f"frame for {int(times_us[k])} us is {age[k] / 1000:.0f} ms old (> {max_age_us / 1000:.0f} ms)")
    return idx


# --- frames ---------------------------------------------------------------------------------------

def frame_times_us(kf_us: int, cfg: CocConfig) -> np.ndarray:
    """The 16 sample times of the labeling window: keyframe -2.0 s ... +5.5 s every 0.5 s."""
    return kf_us + np.round(cfg.rel_s() * 1e6).astype(np.int64)


def select_frames(clip: PreparedClip, cfg: CocConfig, kf_us: int, max_age_us: int = 100_000):
    """(frame index, frame time, JPG path relative to source_dir) of the front frames of a keyframe."""
    ft = clip.frame_t[cfg.camera]
    idx = latest_frame_idx(ft, frame_times_us(kf_us, cfg), max_age_us)
    files = [f"CAMERA/{cfg.camera}/{clip.frame_name[cfg.camera][int(i)]}" for i in idx]
    return idx, ft[idx], files


# --- meta-action text (MetaActionLoader.process_meta_action, add_ts_prefix: true) -----------------

# meta_action_loader._ACTION_DISPLAY_TEXT (alpamayo-coc-autolabeler@4dda809), the actions our tags can carry
DISPLAY = {
    "gentle_acceleration": "Gentle Acceleration", "strong_acceleration": "Strong Acceleration",
    "gentle_deceleration": "Gentle Deceleration", "strong_deceleration": "Strong Deceleration",
    "maintain_speed": "Maintain Speed", "stop": "Stop", "reverse": "Reverse",
    "reverse_right": "Reverse Right", "reverse_left": "Reverse Left",
    "steer_right": "Steer Right", "steer_left": "Steer Left",
    "sharp_steer_right": "Sharp Steer Right", "sharp_steer_left": "Sharp Steer Left", "go_straight": "Go Straight",
}
NA = "Not Available"
FPS = 10  # meta-action frames


def _action_at(tags: list[Tag], prefix: str, t_s: float) -> str:
    """Label of the 10 Hz frame at t_s; segments fill frames [start, end) like load_rule_meta_actions."""
    f = int(round(t_s * FPS))
    for g in tags:
        if g.tag.startswith(prefix) and int(round(g.start_s * FPS)) <= f < int(round(g.end_s * FPS)):
            return DISPLAY.get(g.tag.split(".")[-1], NA)
    return NA


def meta_action_text(tags: list[Tag], kf_s: float, rel_s: np.ndarray, feed_lateral: bool = False) -> str:
    """One line per sampled frame. Lateral stays "Not Available" by default: the repo does not feed it to
    the VLM (assignment commented out in MetaActionLoader). Lane: no HD map, always "Not Available"."""
    lines = []
    for r in rel_s:
        lon = _action_at(tags, "ego.long.", kf_s + r)
        lat = _action_at(tags, "ego.lat.", kf_s + r) if feed_lateral else NA
        lines.append(f"(t={r:+.1f}s) longitudinal: {lon}, lateral: {lat}, lane: {NA}")
    return "\nMeta-actions by sampled timestamp (relative to event, unit: seconds):\n" + "\n".join(lines)


# --- ego speed text (VectorLoader.convert_speed_to_text) -------------------------------------------

def speed_rel_s(cfg: CocConfig) -> np.ndarray:
    """History -2.0 ... 0.0 s (5 samples, current included) and future +0.5 ... +6.0 s (12): 17 samples."""
    n_hist = int(round(cfg.history_s / cfg.step_s))
    n_fut = int(round(cfg.future_s / cfg.step_s))
    return np.r_[np.arange(-n_hist, 1), np.arange(1, n_fut + 1)] * cfg.step_s


def project_speed(v_xy: np.ndarray, heading: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(longitudinal, lateral) speed; lateral positive to the right, as the prompt text says."""
    c, s = np.cos(heading), np.sin(heading)
    lon = v_xy[:, 0] * c + v_xy[:, 1] * s
    left = -v_xy[:, 0] * s + v_xy[:, 1] * c
    return lon, -left


def ego_speed_text(clip: PreparedClip, kf_us: int, cfg: CocConfig) -> str:
    rel = speed_rel_s(cfg)
    t_us = kf_us + np.round(rel * 1e6).astype(np.int64)
    _, rot = interpolate(clip.ego_t, clip.ego_xyz, clip.ego_rot, t_us)
    fwd = rot.apply([1.0, 0.0, 0.0])
    v_xy = np.stack([np.interp(t_us, clip.ego_t, clip.ego_v[:, k]) for k in (0, 1)], axis=1)
    lon, lat = project_speed(v_xy, np.arctan2(fwd[:, 1], fwd[:, 0]))

    def series(values, name):
        return "[" + ", ".join(f"(t={r:.1f}s, {name}={float(v):.3f} m/s)" for r, v in zip(rel, values)) + "]"

    return (
        "Ego speed time series (relative to event time t=0.0s):\n"
        f"- Longitudinal (m/s): {series(lon, 'v_long')}\n"
        f"- Lateral (m/s): {series(lat, 'v_lat')}\n"
        "Positive lateral speed means rightward motion, negative means leftward motion."
    )


# --- messages (CoCAgent._build_input_message_with_prompt) -----------------------------------------

def coc_messages(clip: PreparedClip, kf, meta_tags: list[Tag], cfg: CocConfig):
    """The 8 messages of the CoC call and the frames used ([{file, t_us, frame_idx}])."""
    idx, t_us, files = select_frames(clip, cfg, kf.t_us)
    images = [Image((clip.source / f).read_bytes(), detail=cfg.image_detail, ref=f"{f}@{int(t)}")
              for f, t in zip(files, t_us)]
    frames = [{"file": f, "t_us": int(t), "frame_idx": int(i)} for f, t, i in zip(files, t_us, idx)]
    kf_s = kf.t_us * 1e-6
    pm = P.coc_prompt(cfg.structured)
    messages = [
        {"role": "system", "content": [pm.system]},
        {"role": "user", "content": [pm.images_prompt]},
        {"role": "user", "content": images},
        {"role": "user", "content": [pm.meta_action_prompt]},
        {"role": "user", "content": [meta_action_text(meta_tags, kf_s, cfg.rel_s(), cfg.feed_lateral_meta_action)]},
        {"role": "user", "content": [pm.ego_state_prompt]},
        {"role": "user", "content": [ego_speed_text(clip, kf.t_us, cfg)]},
        {"role": "user", "content": [pm.output_prompts]},
    ]
    return messages, frames
