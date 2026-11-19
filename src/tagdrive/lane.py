"""Ego-lane borders from painted lane lines, seen in a bird's-eye view (BEV) of the front camera.

The near left line is usually painted; the right side is often a curb with no paint, so
the right border is the left line minus the lane width, measured in the same clip as the
spacing between the near left line and the next one. Not enough paint -> ego-centered lane.
Assumes the ego does not change lane within a short clip.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import cv2
import numpy as np
import pandas as pd

from .data.calib import CameraCalib
from .data.lidar import project_to_image


@dataclass
class LaneConfig:
    enabled: bool = True
    x_range_m: tuple[float, float] = (6.0, 20.0)  # road ahead used to look for lines
    y_half_m: float = 6.0
    res_m: float = 0.04  # meters per BEV pixel
    paint_contrast: float = 25.0  # brighter than the road around it (gray levels)
    min_paint: float = 0.15  # fraction of BEV rows with paint to accept a line
    left_search_m: tuple[float, float] = (0.3, 3.0)  # where the near left line can be
    next_gap_m: tuple[float, float] = (2.5, 4.5)  # next left line, relative to the near one
    frame_step_s: float = 0.2
    smooth_s: float = 2.0
    min_frames: int = 10

    def __post_init__(self):
        self.x_range_m = tuple(self.x_range_m)
        self.left_search_m = tuple(self.left_search_m)
        self.next_gap_m = tuple(self.next_gap_m)

    @classmethod
    def from_dict(cls, raw: dict) -> "LaneConfig":
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown lane config keys: {sorted(unknown)}")
        return cls(**raw)


class BevMapper:
    """Ground grid (rows: x far -> near, cols: y left -> right) sampled from the camera image."""

    def __init__(self, calib: CameraCalib, config: LaneConfig):
        c = config
        self.res = c.res_m
        self.x_max = c.x_range_m[1]
        self.y_half = c.y_half_m
        self.xs = np.arange(c.x_range_m[1], c.x_range_m[0], -c.res_m)
        self.ys = np.arange(c.y_half_m, -c.y_half_m, -c.res_m)
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, calib.ground_z)]
        uv, _, keep = project_to_image(calib, pts)
        mx = np.full(X.size, -1.0, np.float32)
        my = np.full(X.size, -1.0, np.float32)
        mx[keep], my[keep] = uv[:, 0], uv[:, 1]
        self.shape = X.shape
        self.mx, self.my = mx.reshape(X.shape), my.reshape(X.shape)
        self.in_image = self.mx >= 0

    def col(self, y: float) -> int:
        return int(round((self.y_half - y) / self.res))

    def row(self, x: float) -> int:
        return int(round((self.x_max - x) / self.res))

    def warp(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def valid_mask(self, boxes) -> np.ndarray:
        """BEV pixels seen by the camera and not inside any vehicle box (x1, y1, x2, y2)."""
        valid = self.in_image.copy()
        for x1, y1, x2, y2 in boxes:
            valid &= ~((self.mx >= x1) & (self.mx <= x2) & (self.my >= y1) & (self.my <= y2))
        return valid


def paint_profile(bev: np.ndarray, valid: np.ndarray, config: LaneConfig) -> np.ndarray:
    """Per lateral column, fraction of visible rows where the pixel is brighter than the road around it."""
    g = bev if bev.ndim == 2 else cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    tophat = g - cv2.blur(g, (31, 1))
    paint = (tophat > config.paint_contrast) & valid
    seen = valid.sum(0)
    prof = paint.sum(0) / np.maximum(seen, 1)
    prof[seen < 0.3 * valid.shape[0]] = 0.0  # column mostly hidden
    return prof


def _peak(ys, prof, lo, hi) -> tuple[float, float]:
    idx = np.flatnonzero((ys > lo) & (ys < hi))
    if len(idx) == 0:
        return float("nan"), 0.0
    i = idx[prof[idx].argmax()]
    peak = prof[i]
    if peak <= 0:
        return float(ys[i]), 0.0
    a, b = i, i  # contiguous columns around the peak, centroid = line center (lines span several px)
    while a > idx[0] and prof[a - 1] >= 0.5 * peak:
        a -= 1
    while b < idx[-1] and prof[b + 1] >= 0.5 * peak:
        b += 1
    w = prof[a : b + 1]
    return float((ys[a : b + 1] * w).sum() / w.sum()), float(peak)


def lane_lines(ys, prof, config: LaneConfig) -> tuple[float, float, float, float]:
    """(near left line y, score, next left line y, score)."""
    left, s_left = _peak(ys, prof, *config.left_search_m)
    if not np.isfinite(left):
        return left, s_left, float("nan"), 0.0
    nxt, s_next = _peak(ys, prof, left + config.next_gap_m[0], left + config.next_gap_m[1])
    return left, s_left, nxt, s_next


def smooth_lane(raw: pd.DataFrame, config: LaneConfig, default_half_width: float) -> pd.DataFrame:
    """raw: t, left, left_score, next, next_score -> t, left_m, right_m, width_m, source."""
    t = raw["t"].to_numpy(float)
    good = (raw["left_score"] >= config.min_paint).to_numpy() & np.isfinite(raw["left"].to_numpy(float))
    if good.sum() < config.min_frames:
        return pd.DataFrame({"t": t, "left_m": default_half_width, "right_m": -default_half_width,
                             "width_m": 2 * default_half_width, "source": "default"})
    tg = t[good]
    s = pd.Series(raw["left"].to_numpy(float)[good], index=pd.to_timedelta(tg, unit="s"))
    left_s = s.rolling(pd.Timedelta(seconds=config.smooth_s), center=True, min_periods=1).median().to_numpy()
    left = np.interp(t, tg, left_s)
    pair = good & (raw["next_score"] >= config.min_paint).to_numpy()
    width = float(np.median(raw["next"][pair] - raw["left"][pair])) if pair.any() else 2 * default_half_width
    return pd.DataFrame({"t": t, "left_m": left, "right_m": left - width, "width_m": width, "source": "paint"})


def estimate_lane(clip, tracks: pd.DataFrame, config: LaneConfig, default_half_width: float = 1.75) -> pd.DataFrame:
    """Lane borders over the clip; vehicle boxes from `tracks` are masked out of the BEV."""
    mapper = BevMapper(clip.calib, config)
    boxes = {f: g[["x1", "y1", "x2", "y2"]].to_numpy() for f, g in tracks.groupby("frame")} if len(tracks) else {}
    rows, next_t = [], -np.inf
    for frame, (t, img) in enumerate(clip.front):
        if t < next_t:
            continue
        next_t = t + config.frame_step_s
        bev = mapper.warp(img)
        prof = paint_profile(bev, mapper.valid_mask(boxes.get(frame, [])), config)
        rows.append((t, *lane_lines(mapper.ys, prof, config)))
    raw = pd.DataFrame(rows, columns=["t", "left", "left_score", "next", "next_score"])
    return smooth_lane(raw, config, default_half_width)
