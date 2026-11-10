"""Cut-in tagger: detection + tracking, then a rule in metric space.

`track` (YOLO + ByteTrack, ground projection) needs the [track] extra; `detect` only
needs a table of metric tracks and is what the unit tests cover.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data.calib import image_to_ground
from ..data.clip import Clip
from ..lane import LaneConfig, estimate_lane
from ..schema import Tag

OUTSIDE, NONE, INSIDE = 0, 1, 2


@dataclass
class CutInConfig:
    """Physical thresholds, set once (not tuned per video)."""

    lane_half_width_m: float = 1.75  # lane ~3.5 m, ego assumed at the lane center
    min_fwd_m: float = 0.0
    max_fwd_m: float = 25.0
    min_out_s: float = 0.8  # in front of the ego but outside its lane before entering
    min_in_s: float = 0.8  # then continuously inside (same 0.8 s minimum as meta-actions)
    start_lat_speed_mps: float = 0.2  # start = when it begins moving toward the ego lane (paper, Tab. 3)
    smooth_s: float = 0.3  # rolling median on box-bottom positions (they jitter)
    speed_smooth_s: float = 0.3  # window of the lateral speed estimate
    ttc_smooth_s: float = 1.0  # window of the closing speed estimate (longitudinal is noisier)
    min_closing_mps: float = 0.5  # below this, no time-to-collision
    model: str = "yolo11s.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.25
    classes: tuple[str, ...] = ("car", "bus", "truck")  # motorcycles not counted for now
    lane: LaneConfig = field(default_factory=LaneConfig)  # ego-lane borders from paint

    def __post_init__(self):
        self.classes = tuple(self.classes)
        if isinstance(self.lane, dict):
            self.lane = LaneConfig.from_dict(self.lane)


def _runs(state: np.ndarray):
    """(state, start, stop) for each run of equal values."""
    if len(state) == 0:
        return []
    cut = np.flatnonzero(np.diff(state)) + 1
    starts = np.r_[0, cut]
    stops = np.r_[cut, len(state)]
    return [(int(state[a]), int(a), int(b)) for a, b in zip(starts, stops)]


def _rolling(t: np.ndarray, values: np.ndarray, window_s: float, how: str) -> np.ndarray:
    if window_s <= 0 or len(t) < 3:
        return values
    s = pd.Series(values, index=pd.to_timedelta(t, unit="s"))
    return getattr(s.rolling(pd.Timedelta(seconds=window_s), center=True, min_periods=1), how)().to_numpy()


def _smooth(t, values, window_s):
    return _rolling(t, values, window_s, "median")


def _speed(t, values, window_s):
    """d(values)/dt averaged over a centered time window."""
    return _rolling(t, np.gradient(values, t), window_s, "mean")


class CutInTagger:
    NAME = "cut_in_tracker"
    VERSION = "0.2.0"

    def __init__(self, config: CutInConfig | None = None, model=None):
        """`model`: an object with the ultralytics YOLO `track` API; loaded lazily if None."""
        self.config = config or CutInConfig()
        self.model = model

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CutInTagger":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(CutInConfig)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown cut-in config keys: {sorted(unknown)}")
        return cls(CutInConfig(**raw))

    @property
    def source(self) -> str:
        return f"{self.NAME}@{self.VERSION}"

    def _fresh_model(self):
        if self.model is not None:
            return self.model
        from ultralytics import YOLO  # [track] extra, AGPL-3.0

        return YOLO(self.config.model)  # new instance per clip: tracker state starts empty

    def track(self, clip: Clip) -> pd.DataFrame:
        """Run detection + tracking on clip.front and project box bottoms onto the ground."""
        c = self.config
        model = self._fresh_model()
        name_to_id = {n: i for i, n in model.names.items()}
        missing = [n for n in c.classes if n not in name_to_id]
        if missing:
            raise ValueError(f"classes not known by the model: {missing}")
        class_ids = [name_to_id[n] for n in c.classes]

        rows = []
        for frame, (t, img) in enumerate(clip.front):
            res = model.track(img, persist=True, tracker=c.tracker, classes=class_ids, conf=c.conf, verbose=False)[0]
            b = res.boxes
            if b is None or b.id is None:
                continue
            xyxy, ids, cls, conf = (_np(v) for v in (b.xyxy, b.id, b.cls, b.conf))
            for (x1, y1, x2, y2), i, k, p in zip(xyxy, ids, cls, conf):
                rows.append((frame, t, int(i), model.names[int(k)], float(p), x1, y1, x2, y2))
        cols = ["frame", "t", "id", "cls", "conf", "x1", "y1", "x2", "y2"]
        df = pd.DataFrame(rows, columns=cols)
        return add_ground_columns(df, clip.calib)

    def lane(self, clip: Clip, tracks: pd.DataFrame) -> pd.DataFrame | None:
        c = self.config
        return estimate_lane(clip, tracks, c.lane, c.lane_half_width_m) if c.lane.enabled else None

    def __call__(self, clip: Clip) -> list[Tag]:
        tracks = self.track(clip)
        return self.detect(tracks, clip.clip_id, self.lane(clip, tracks))

    def detect(self, tracks: pd.DataFrame, clip_id: str, lane: pd.DataFrame | None = None) -> list[Tag]:
        """Tags from metric tracks (columns t, id, cls, conf, x_fwd, y_lat, y_lat_l, y_lat_r).

        `lane` (t, left_m, right_m) gives the ego-lane borders over time; None -> +/- lane_half_width_m.
        """
        tags = []
        if len(tracks) == 0:
            return tags
        for tid, tr in tracks.sort_values("t").groupby("id", sort=True):
            tag = self._detect_track(tr, clip_id, tid, lane)
            if tag is not None:
                tags.append(tag)
        return sorted(tags, key=lambda g: g.start_s)

    def _borders(self, t: np.ndarray, lane: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
        if lane is None:
            h = self.config.lane_half_width_m
            return np.full_like(t, h), np.full_like(t, -h)
        lt = lane["t"].to_numpy(float)
        return np.interp(t, lt, lane["left_m"].to_numpy(float)), np.interp(t, lt, lane["right_m"].to_numpy(float))

    def _detect_track(self, tr: pd.DataFrame, clip_id: str, tid, lane=None) -> Tag | None:
        c = self.config
        t = tr["t"].to_numpy(float)
        if len(t) < 2:
            return None
        dt = float(np.median(np.diff(t)))
        y = _smooth(t, tr["y_lat"].to_numpy(float), c.smooth_s)
        yl = _smooth(t, tr["y_lat_l"].to_numpy(float), c.smooth_s)
        yr = _smooth(t, tr["y_lat_r"].to_numpy(float), c.smooth_s)
        x_raw = tr["x_fwd"].to_numpy(float)
        x = _smooth(t, x_raw, c.smooth_s)
        left, right = self._borders(t, lane)
        with np.errstate(invalid="ignore"):
            ahead = (x >= c.min_fwd_m) & (x <= c.max_fwd_m)
            inside = ahead & (y > right) & (y < left)
            fully = inside & (yl > right) & (yl < left) & (yr > right) & (yr < left)
        state = np.where(inside, INSIDE, np.where(ahead, OUTSIDE, NONE))

        seen_out = False
        for s_val, a, b in _runs(state):
            duration = t[b - 1] - t[a] + dt
            if s_val == OUTSIDE and duration >= c.min_out_s:
                seen_out = True
            elif s_val == INSIDE and seen_out and duration >= c.min_in_s:
                return self._make_tag(tr, clip_id, tid, t, y, x, x_raw, inside, fully, left, right, a, b)
        return None

    def _make_tag(self, tr, clip_id, tid, t, y, x, x_raw, inside, fully, left, right, j, k) -> Tag:
        c = self.config
        # start: walk back from the entry while the vehicle keeps moving toward the ego lane
        toward = -_speed(t, y, c.speed_smooth_s) * np.sign(y - (left + right) / 2)
        s = j
        while s > 0 and not inside[s - 1] and toward[s - 1] > c.start_lat_speed_mps:
            s -= 1
        with np.errstate(invalid="ignore", divide="ignore"):
            # speed from raw positions: the median filter flattens the ends of a track
            closing = -_speed(t, x_raw, c.ttc_smooth_s)
            ttc = np.where(closing[s:k] > c.min_closing_mps, x[s:k] / closing[s:k], np.inf)
        min_ttc = float(np.nanmin(ttc)) if np.isfinite(ttc).any() else None
        full_idx = np.flatnonzero(fully[j:k])
        end = t[j + full_idx[0]] if len(full_idx) else t[k - 1]
        p = j - 1 if j > 0 else j
        before = y[p] - (left[p] + right[p]) / 2
        return Tag(
            clip_id=clip_id,
            tag="cut_in",
            start_s=float(t[s]),
            end_s=float(end),
            confidence=round(float(tr["conf"].to_numpy(float)[s:k].mean()), 3),
            source=self.source,
            attributes={
                "track_id": int(tid),
                "cls": str(tr["cls"].iloc[j]),
                "side": "left" if before > 0 else "right",
                "enter_s": float(t[j]),
                "start_observed": bool(s > 0),  # False: already moving toward the lane when first seen
                "min_ttc_s": None if min_ttc is None else round(min_ttc, 2),
                "fully_inside": bool(len(full_idx)),
                "min_x_fwd_m": round(float(np.nanmin(x[s:k])), 2),
                "lane_left_m": round(float(left[j]), 2),
                "lane_right_m": round(float(right[j]), 2),
            },
        )


def _np(v) -> np.ndarray:
    if hasattr(v, "cpu"):
        v = v.cpu().numpy()
    return np.asarray(v)


def add_ground_columns(tracks: pd.DataFrame, calib, border_px: float = 2.0) -> pd.DataFrame:
    """x_fwd, y_lat from the box bottom center; y_lat_l, y_lat_r from the bottom corners.

    A box whose bottom touches the lower image border is cut by the image (or is the ego
    hood): its bottom edge is not where the vehicle touches the road, so no ground position.
    """
    out = tracks.copy()
    if len(out) == 0:
        for col in ("x_fwd", "y_lat", "y_lat_l", "y_lat_r"):
            out[col] = pd.Series(dtype=float)
        out["cut_bottom"] = pd.Series(dtype=bool)
        return out
    x1, x2, y2 = (out[k].to_numpy(float) for k in ("x1", "x2", "y2"))
    mid = image_to_ground(calib, np.c_[(x1 + x2) / 2, y2])
    left = image_to_ground(calib, np.c_[x1, y2])  # image left = vehicle +y
    right = image_to_ground(calib, np.c_[x2, y2])
    out["x_fwd"], out["y_lat"] = mid[:, 0], mid[:, 1]
    out["y_lat_l"], out["y_lat_r"] = left[:, 1], right[:, 1]
    cut = y2 >= calib.image_size[1] - 1 - border_px
    out["cut_bottom"] = cut
    out.loc[cut, ["x_fwd", "y_lat", "y_lat_l", "y_lat_r"]] = np.nan
    return out
