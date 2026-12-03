"""Phase 1 / phase 2 train samples (P1.1, P2.5): the list of a run and one sample's real trajectory, tokens and frames."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request

from tagdrive.pipeline.exports import SAMPLE_STEPS
from tagdrive.train.export import read_samples
from tagdrive.train.tokens import CONFIG_KEYS, TrajTokenizer

from .media import FRONT, _clip
from .paths import get_run, safe_join

router = APIRouter(prefix="/api/runs/{run_id}/samples")
log = logging.getLogger(__name__)

@lru_cache(maxsize=4)
def _load(directory: str, mtime_ns: int) -> tuple[dict, dict[str, dict], dict]:
    meta, records = read_samples(directory)
    checks_path = Path(directory) / "checks.json"
    checks = json.loads(checks_path.read_text()) if checks_path.is_file() else {}
    return meta, {r["id"]: r for r in records}, checks


def _dataset(request: Request, run_id: str, phase: int):
    run = get_run(request, run_id)
    if phase not in SAMPLE_STEPS:
        raise HTTPException(404, "phase must be 1 or 2")
    directory = run.step_dir(SAMPLE_STEPS[phase])
    stamp = directory / "samples.jsonl"
    if not stamp.is_file() or not (directory / "dataset.json").is_file():
        raise HTTPException(404, "samples not built")
    return run, directory, *_load(str(directory), stamp.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _tokenizer(settings_json: str) -> tuple[TrajTokenizer | None, str | None]:
    try:
        return TrajTokenizer(json.loads(settings_json)), None
    except Exception as e:  # missing hydra / torch / alpamayo2: the plot then shows the real future only
        log.warning("trajectory tokenizer unavailable, decoded future skipped", exc_info=True)
        return None, f"không tải được tokenizer quỹ đạo ({type(e).__name__}: {e})"


def _decode_future(meta: dict, arrays, tokens: list[int]) -> tuple[list | None, str | None]:
    """(future xyz decoded from the tokens, None) or (None, why it could not be decoded)."""
    cfg = meta.get("traj_tokenizer") or {}
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing:
        log.warning("dataset.json traj_tokenizer lacks %s, decoded future skipped", missing)
        return None, f"dataset.json thiếu {', '.join(missing)}"
    tok, err = _tokenizer(json.dumps({k: cfg[k] for k in CONFIG_KEYS}, sort_keys=True))
    if tok is None:
        return None, err
    try:
        xyz, _ = tok.decode_future(arrays["ego_history_xyz"], arrays["ego_history_rot"], tokens)
    except Exception as e:
        log.warning("decoding the future tokens failed", exc_info=True)
        return None, f"{type(e).__name__}: {e}"
    return np.round(xyz, 3).tolist(), None


@router.get("")
def list_samples(request: Request, run_id: str, phase: int = Query(1)) -> dict:
    _, _, meta, records, checks = _dataset(request, run_id, phase)
    cot_source = {(u["clip_id"], u["t0_us"]): u["cot_source"] for u in meta.get("used", [])}
    items = []
    for r in records.values():
        item = {"id": r["id"], "clip_id": r["clip_id"], "t0_s": r["t0_us"] / 1e6}
        if phase == 2:
            item["cot"] = r.get("cot")
            item["cot_source"] = cot_source.get((r["clip_id"], r["t0_us"]))
        items.append(item)
    summary = {k: v for k, v in checks.items() if k not in ("per_sample", "skipped")}
    out = {"count": len(items), "checks_summary": summary, "items": items}
    if phase == 2:
        out["skipped"] = [{**s, "t0_s": s["t0_us"] / 1e6} for s in meta.get("skipped", [])]
    return out


@router.get("/{phase}/{sample_id:path}")
def sample_detail(request: Request, run_id: str, phase: int, sample_id: str) -> dict:
    run, directory, meta, records, checks = _dataset(request, run_id, phase)
    rec = records.get(sample_id)
    if rec is None:
        raise HTTPException(404, "sample not found")
    npz = safe_join(directory, rec["arrays"])
    if not npz.is_file():
        raise HTTPException(404, "sample arrays missing")
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    _, pc = _clip(request, run_id, rec["clip_id"])
    origin = pc.frame_t[FRONT if FRONT in pc.frame_t else pc.cameras[0]][0]
    frames = {}
    for cam, idxs in zip(rec["cameras"], arrays["image_frame_idx"]):
        ft = pc.frame_t[cam]
        frames[cam] = [{"idx": int(i), "t_s": round(float((ft[int(i)] - origin) / 1e6), 3)} for i in idxs]
    decoded, decoded_error = _decode_future(meta, arrays, rec["future_tokens"])
    out = {
        "id": rec["id"], "clip_id": rec["clip_id"], "t0_s": rec["t0_us"] / 1e6, "cameras": rec["cameras"],
        "frames": frames,
        "history_xyz": np.round(arrays["ego_history_xyz"], 3).tolist(),
        "future_xyz": np.round(arrays["ego_future_xyz"], 3).tolist(),
        "decoded_future_xyz": decoded, "decoded_error": decoded_error,
        "history_tokens": rec["history_tokens"], "future_tokens": rec["future_tokens"],
        "checks": checks.get("per_sample", {}).get(sample_id, {}),
    }
    if "cot" in rec:
        out["cot"] = rec["cot"]
    return out
