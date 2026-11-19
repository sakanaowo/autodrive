"""Keyframes to label: meta-action changes (autolabeler steps 1-2) and cut-in starts (paper Tab. 3).

Times are on the prepared-clip axis (`t_us`, from the earliest camera frame). A keyframe is the
`event_start_timestamp` of the CoC label and the t0 of the C sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.clip import EgoMotion
from ..prep.egomotion import interpolate
from ..prep.sample import InvalidSample, PreparedClip
from ..schema import Tag
from ..taggers.meta_action import run_meta_action
from .config import CocConfig
from .vlm_input import FrameGap, latest_frame_idx

MIN_DURATION_S = 1.0  # keyframe_auto_select DEFAULT_MIN_DURATION = 10 frames at 10 Hz
MAX_FRAME_AGE_US = 100_000  # a sampled frame may be at most 0.1 s older than its 2 Hz time


@dataclass
class Keyframe:
    t_us: int
    sources: list[dict]
    clamped_from_us: int | None = None
    status: str = "ok"  # "ok" or why it is skipped (no API call)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict:
        return {"t_us": self.t_us, "sources": self.sources, "clamped_from_us": self.clamped_from_us,
                "status": self.status}


@dataclass
class KeyframeSelection:
    keyframes: list[Keyframe]
    meta_tags: list[Tag]  # meta-action tags (seconds on the clip axis), reused for the prompt text
    ego: EgoMotion
    lo_us: int
    hi_us: int
    cut_in_tags: list[Tag] = field(default_factory=list)


def window_us(clip: PreparedClip, cfg: CocConfig) -> tuple[int, int]:
    """Earliest and latest keyframe with `history_s` of frames before and `future_s` after."""
    ft = clip.frame_t[cfg.camera]
    return int(ft[0] + round(cfg.history_s * 1e6)), int(ft[-1] - round(cfg.future_s * 1e6))


def ego_10hz(clip: PreparedClip, camera: str) -> EgoMotion:
    """Egomotion of the prepared clip at 10 Hz over the camera span (the repo runs meta-action on the clip)."""
    ft = clip.frame_t[camera]
    t_us = ft[0] + np.arange(0, ft[-1] - ft[0] + 1, 100_000)
    xyz, rot = interpolate(clip.ego_t, clip.ego_xyz, clip.ego_rot, t_us)
    fwd = rot.apply([1.0, 0.0, 0.0])
    heading = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    ego_v = np.hypot(clip.ego_v[:, 0], clip.ego_v[:, 1])
    speed = np.interp(t_us, clip.ego_t, ego_v)
    return EgoMotion(t=t_us * 1e-6, x=xyz[:, 0], y=xyz[:, 1], heading=heading, speed=speed)


def _in_window(t_us: int, lo: int, hi: int) -> bool:
    return lo <= t_us <= hi


def meta_action_keyframes(tags: list[Tag], lo_us: int, hi_us: int,
                          min_duration_s: float = MIN_DURATION_S) -> list[Keyframe]:
    """One keyframe at the start of every meta-action segment lasting >= min_duration_s (all actions, as
    keyframe_auto_select does by default). Segments starting outside [lo, hi] are kept as skipped."""
    out = []
    for g in tags:
        if not g.tag.startswith("ego.") or g.end_s - g.start_s < min_duration_s - 1e-6:
            continue
        t = int(round(g.start_s * 1e6))
        src = {"kind": "meta_action", "tag": g.tag, "start_s": g.start_s, "end_s": g.end_s}
        out.append(Keyframe(t, [src], status="ok" if _in_window(t, lo_us, hi_us) else "outside_window"))
    return out


def cut_in_keyframes(tags: list[Tag], lo_us: int, hi_us: int, front_t0_us: int) -> list[Keyframe]:
    """Keyframe at each cut-in start. CutInTagger times count from the first front-camera frame
    (`front_t0_us` on the clip axis). A start before `lo` is moved to `lo` (the cut-in is under way
    there); a start after `hi` is skipped."""
    out = []
    for g in tags:
        if g.tag != "cut_in":
            continue
        start = front_t0_us + int(round(g.start_s * 1e6))
        a = g.attributes
        src = {"kind": "cut_in", "source": g.source, "track_id": a.get("track_id"), "cls": a.get("cls"),
               "side": a.get("side"), "start_s": g.start_s, "enter_s": a.get("enter_s"), "end_s": g.end_s,
               "start_observed": a.get("start_observed")}
        if start < lo_us:
            out.append(Keyframe(lo_us, [src], clamped_from_us=start))
        else:
            out.append(Keyframe(start, [src], status="ok" if start <= hi_us else "outside_window"))
    return out


def merge_keyframes(kfs: list[Keyframe], tol_us: int) -> list[Keyframe]:
    """Join usable keyframes starting < tol_us after a group's first keyframe; the first time is kept and the
    sources are concatenated. Close keyframes see almost the same 8 s window and gave the same CoC sentence."""
    ok = sorted((k for k in kfs if k.ok), key=lambda k: k.t_us)
    merged: list[Keyframe] = []
    for k in ok:
        if merged and k.t_us - merged[-1].t_us < tol_us:
            m = merged[-1]
            m.sources += k.sources
            m.clamped_from_us = m.clamped_from_us if m.clamped_from_us is not None else k.clamped_from_us
        else:
            merged.append(Keyframe(k.t_us, list(k.sources), k.clamped_from_us, k.status))
    skipped = [k for k in kfs if not k.ok]
    return sorted(merged + skipped, key=lambda k: (k.t_us, not k.ok))


def check_keyframe(clip: PreparedClip, kf: Keyframe, cfg: CocConfig) -> str:
    """'ok', or why the keyframe cannot be labeled: no valid B sample at t0 (all cameras), or a 2 Hz
    frame time with no front frame at most 0.1 s older."""
    try:
        clip.check(kf.t_us, clip.cameras)
    except InvalidSample as e:
        return f"invalid_sample: {e}"
    times = kf.t_us + np.round(cfg.rel_s() * 1e6).astype(np.int64)
    try:
        latest_frame_idx(clip.frame_t[cfg.camera], times, MAX_FRAME_AGE_US)
    except FrameGap as e:
        return f"frames: {cfg.camera} {e}"
    return "ok"


def select_keyframes(clip: PreparedClip, cut_in_tags: list[Tag], cfg: CocConfig) -> KeyframeSelection:
    lo, hi = window_us(clip, cfg)
    ego = ego_10hz(clip, cfg.camera)
    meta = run_meta_action(ego, clip.meta["clip_id"])
    kfs = meta_action_keyframes(meta, lo, hi) + cut_in_keyframes(cut_in_tags, lo, hi, int(clip.frame_t[cfg.camera][0]))
    kfs = merge_keyframes(kfs, int(round(cfg.merge_keyframes_s * 1e6)))
    for k in kfs:
        if k.ok:
            k.status = check_keyframe(clip, k, cfg)
    return KeyframeSelection(kfs, meta, ego, lo, hi, [g for g in cut_in_tags if g.tag == "cut_in"])
