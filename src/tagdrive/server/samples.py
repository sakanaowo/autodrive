"""A -> B on one clip: which t0 give a driving sample and why the others do not, and the B sample at one t0
(trajectory, target and actual times, keys with shapes) without reading the images."""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache

import numpy as np

from ..prep.sample import InvalidSample, PreparedClip
from .catalog import Catalog
from .data import _r, prepared

STEP_US = 100_000  # candidate t0 every 0.1 s (PreparedClip.valid_t0s)
WINDOW = {"num_history_steps": 16, "num_future_steps": 64, "time_step": 0.1, "num_frames": 4}

# keys of the sample (alpamayo2 load_physical_aiavdataset, plus tagdrive extras), what each holds
KEYS = {
    "image_frames": "ảnh RGB của từng camera; đọc từ JPG gốc lúc tạo mẫu",
    "camera_names": "thứ tự camera trong các mảng",
    "ego_history_xyz": "vị trí 1.5 s trước tới t0, hệ xe lúc t0 (m)",
    "ego_history_rot": "hướng tại các mốc đó, ma trận quay",
    "ego_history_tvals": "thời điểm các mốc quá khứ: −1.5 … 0 s",
    "ego_future_xyz": "vị trí 0.1 … 6.4 s sau t0, hệ xe lúc t0 (m)",
    "ego_future_rot": "hướng tại các mốc tương lai",
    "ego_future_tvals": "thời điểm các mốc tương lai: 0.1 … 6.4 s",
    "absolute_timestamps": "thời điểm thật của từng ảnh (µs, trục clip)",
    "relative_timestamps": "giây từ camera_tmin",
    "camera_tmin": "frame sớm nhất đã chọn (µs)",
    "ego_t0_relative": "t0 tính từ camera_tmin (s)",
    "ego_t0_frame_idx": "ảnh thứ mấy là lúc t0",
    "image_frame_idx": "chỉ số frame đã chọn (tagdrive thêm)",
    "image_files": "file JPG gốc đã chọn (tagdrive thêm)",
    "t0_us": "t0 trên trục clip",
    "clip_id": "clip",
}


@lru_cache(maxsize=8)
def _t0s(clip_dir: str, mtime: float) -> dict:
    clip = PreparedClip(clip_dir)
    t0, status, camera = [], [], []
    for t in range(0, int(clip.meta["duration_us"]) + 1, STEP_US):
        try:
            clip.check(t, clip.cameras, **WINDOW)
            kind, cam = "ok", None
        except InvalidSample as e:
            kind, cam = e.kind or "other", e.camera
        t0.append(t)
        status.append(kind)
        camera.append(cam)
    # where the trajectory and the images can come from: egomotion (from the NAV file) usually starts and ends
    # well outside the camera span, so a t0 near 0 still has its 1.5 s of history
    cams = [clip.frame_t[c] for c in clip.cameras]
    return {"step_us": STEP_US, "window": WINDOW, "t0_us": t0, "status": status, "camera": camera,
            "counts": dict(Counter(status)),
            "ego_span_s": [round(float(clip.ego_t[0]) / 1e6, 3), round(float(clip.ego_t[-1]) / 1e6, 3)],
            "camera_span_s": [round(max(float(f[0]) for f in cams) / 1e6, 3),
                              round(min(float(f[-1]) for f in cams) / 1e6, 3)]}


def t0s(cat: Catalog, clip_id: str) -> dict:
    """Every candidate t0 of the clip with "ok" or the reason it gives no sample."""
    d = cat.clip_dir(clip_id)
    return _t0s(str(d), (d / "meta.json").stat().st_mtime)


def _scalar(v):
    if isinstance(v, str):
        return v
    v = v.item() if hasattr(v, "item") else v
    return v if isinstance(v, int) else round(float(v), 6)


def _shape(v) -> list[int]:
    return list(np.shape(v))


def sample_b(cat: Catalog, clip_id: str, t0_us: int) -> dict:
    """B sample at t0 without images: trajectory in the t0 frame, the target times of trajectory and images,
    the raw egomotion rows around them, the frames actually picked, and every key with its shape."""
    clip = prepared(cat, clip_id)
    t0_us = int(t0_us)
    try:
        s = clip.sample(t0_us, with_images=False, **WINDOW)
    except InvalidSample as e:
        return {"valid": False, "t0_us": t0_us, "reason": str(e), "kind": e.kind, "camera": e.camera}
    hist_us, fut_us, img_us = clip._times(t0_us, **WINDOW)
    lo, hi = hist_us[0] - 200_000, fut_us[-1] + 200_000
    ego_t = clip.ego_t[(clip.ego_t >= lo) & (clip.ego_t <= hi)]
    intr = _intrinsics(clip).get(s["camera_names"][0], {})
    keys = []
    for k, desc in KEYS.items():
        if k == "image_frames":
            shape = [len(s["camera_names"]), WINDOW["num_frames"], 3, intr.get("image_height"), intr.get("image_width")]
            keys.append({"name": k, "shape": shape, "value": None, "desc": desc})
            continue
        v = s[k]
        scalar = np.ndim(v) == 0 or isinstance(v, str)
        keys.append({"name": k, "shape": [] if scalar else _shape(v), "value": _scalar(v) if scalar else None,
                     "desc": desc})
    return {
        "valid": True, "t0_us": t0_us, "camera_names": s["camera_names"],
        "image_frame_idx": s["image_frame_idx"].tolist(), "image_files": s["image_files"],
        "history_xyz": _r(s["ego_history_xyz"]), "future_xyz": _r(s["ego_future_xyz"]),
        "history_t": _r(s["ego_history_tvals"]), "future_t": _r(s["ego_future_tvals"]),
        "history_yaw_deg": _r(_yaw(s["ego_history_rot"])), "future_yaw_deg": _r(_yaw(s["ego_future_rot"])),
        "times_us": {"history": hist_us.tolist(), "future": fut_us.tolist(), "images": img_us.tolist()},
        "ego_t_us": ego_t.tolist(),
        "absolute_timestamps": s["absolute_timestamps"].tolist(),
        "relative_timestamps": _r(s["relative_timestamps"], 4),
        "camera_tmin": s["camera_tmin"], "ego_t0_relative": round(float(s["ego_t0_relative"]), 6),
        "keys": keys,
    }


def _yaw(rot: np.ndarray) -> np.ndarray:
    """Heading of each 3x3 rotation in the t0 frame, degrees (0 = forward, + left)."""
    return np.degrees(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))


def _intrinsics(clip: PreparedClip) -> dict:
    return json.loads((clip.dir / "calibration.json").read_text()).get("intrinsics", {})
