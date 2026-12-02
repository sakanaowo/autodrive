"""Camera frames (resized JPEG, cached) and the per-clip timeline JSON the React lanes are drawn from."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from tagdrive.fileio import write_atomic
from tagdrive.evaluate import is_labeled, load_labels
from tagdrive.pipeline import Run
from tagdrive.prep.sample import PreparedClip
from tagdrive.schema import read_jsonl

from .paths import get_run

router = APIRouter(prefix="/api/runs/{run_id}/clips/{clip}")

FRONT = "CAM_P_F"
LAST_FRAME_SLACK_US = 100_000  # a time up to 0.1 s after the last frame still maps to it
JPEG_QUALITY = 85


@lru_cache(maxsize=8)
def _prepared(clip_dir: str, meta_mtime_ns: int) -> PreparedClip:
    return PreparedClip(Path(clip_dir))


def _clip(request: Request, run_id: str, clip: str) -> tuple[Run, PreparedClip]:
    run = get_run(request, run_id)
    if clip not in run.clips:
        raise HTTPException(404, "clip not found")
    clip_dir = run.step_dir("T1", clip)
    if not (clip_dir / "meta.json").is_file():
        raise HTTPException(404, "clip not prepared")
    return run, _prepared(str(clip_dir), (clip_dir / "meta.json").stat().st_mtime_ns)


def _camera(pc: PreparedClip, camera: str) -> np.ndarray:
    if camera not in pc.frame_t:
        raise HTTPException(404, "camera not found")
    return pc.frame_t[camera]


def _frame_response(run: Run, pc: PreparedClip, clip: str, camera: str, idx: int, w: int) -> FileResponse:
    w = max(64, min(1920, w))
    cache = run.path / ".web" / "cache" / "frames" / clip / f"{camera}_{idx}_{w}.jpg"
    if cache.is_file():
        return FileResponse(cache, media_type="image/jpeg")
    try:
        rgb = pc.read_image(camera, idx)
    except FileNotFoundError:
        raise HTTPException(404, "frame file missing") from None
    h = max(1, round(rgb.shape[0] * w / rgb.shape[1]))
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise HTTPException(500, "jpeg encode failed")
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(cache, buf.tobytes())
    return FileResponse(cache, media_type="image/jpeg")


@router.get("/frame")
def frame(request: Request, run_id: str, clip: str, camera: str = FRONT, t: float = Query(...),
          w: int = 480) -> FileResponse:
    run, pc = _clip(request, run_id, clip)
    ft = _camera(pc, camera)
    t_us = int(round(t * 1e6))
    if t_us < ft[0] or t_us > ft[-1] + LAST_FRAME_SLACK_US:
        raise HTTPException(404, "time outside the clip")
    idx = int(np.searchsorted(ft, t_us, side="right") - 1)  # latest frame not after t
    return _frame_response(run, pc, clip, camera, idx, w)


@router.get("/frame_by_idx")
def frame_by_idx(request: Request, run_id: str, clip: str, camera: str, idx: int, w: int = 480) -> FileResponse:
    run, pc = _clip(request, run_id, clip)
    ft = _camera(pc, camera)
    if not 0 <= idx < len(ft):
        raise HTTPException(404, "frame index out of range")
    return _frame_response(run, pc, clip, camera, idx, w)


def _segments(path: Path, prefix: str | None = None, name: str | None = None) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for g in read_jsonl(path):
        if prefix is not None and not g.tag.startswith(prefix):
            continue
        if name is not None and g.tag != name:
            continue
        label = g.tag[len(prefix):] if prefix else g.tag
        tid = g.attributes.get("track_id")
        if name and tid is not None:
            label = f"{label} #{tid}"
        out.append({"start_s": g.start_s, "end_s": g.end_s, "label": label})
    return out


def _ego(pc: PreparedClip, duration_s: float) -> dict:
    t = np.round(np.arange(0.0, duration_s + 1e-9, 0.1), 3)
    ego_s = (pc.ego_t - pc.frame_t[FRONT if FRONT in pc.frame_t else pc.cameras[0]][0]) / 1e6
    speed = np.hypot(pc.ego_v[:, 0], pc.ego_v[:, 1])
    yaw = np.degrees(np.unwrap(np.radians(pc.ego_rot.as_euler("zyx", degrees=True)[:, 0])))
    return {"t_s": t.tolist(),
            "speed_mps": np.round(np.interp(t, ego_s, speed), 3).tolist(),
            "yaw_deg": np.round(np.interp(t, ego_s, yaw), 3).tolist()}


@router.get("/timeline")
def timeline(request: Request, run_id: str, clip: str) -> dict:
    run, pc = _clip(request, run_id, clip)
    ref = FRONT if FRONT in pc.frame_t else pc.cameras[0]
    ft = pc.frame_t[ref]
    duration = float(round((ft[-1] - ft[0]) / 1e6, 3))
    meta = run.step_dir("T2", clip) / "tags.jsonl"
    human = run.step_dir("T3e") / "human_labels" / f"{clip}.yaml"
    keyframes_path = run.step_dir("P2.1", clip) / "keyframes.json"
    candidates = []
    if keyframes_path.is_file():
        candidates = [{"t_s": k["t_us"] / 1e6, "status": k["status"], "sources": k["sources"],
                       "clamped_from_s": None if k.get("clamped_from_us") is None else k["clamped_from_us"] / 1e6}
                      for k in json.loads(keyframes_path.read_text())]
    keyframes = [{k: c[k] for k in ("t_s", "status", "sources")} for c in candidates if c["status"] == "ok"]
    human_lane, human_error, human_error_code = [], None, None
    try:
        if is_labeled(human):
            human_lane = [{"start_s": g.start_s, "end_s": g.end_s, "label": g.tag}
                          for g in load_labels(human) if g.tag == "cut_in"]
    except Exception as e:  # a hand-edited file with a YAML error must not break the whole timeline
        human_lane, human_error = [], f"file nhãn tay không đọc được: {str(e).splitlines()[0] if str(e) else type(e).__name__}"
        human_error_code = type(e).__name__
    return {
        "duration_s": duration,
        "cameras": pc.cameras,
        "ego": _ego(pc, duration),
        "human_error": human_error,
        "human_error_code": human_error_code,
        "lanes": {
            "meta_long": _segments(meta, prefix="ego.long."),
            "meta_lat": _segments(meta, prefix="ego.lat."),
            "cut_in": _segments(run.step_dir("T3", clip) / "tags.jsonl", name="cut_in"),
            "human_cut_in": human_lane,
            "keyframes": keyframes,
            "keyframe_candidates": candidates,
        },
    }
