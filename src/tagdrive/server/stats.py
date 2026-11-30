"""Numbers shown on each graph node and process step for one (clip, run). Missing files give
`status = missing`, never an error."""

from __future__ import annotations

import json
from pathlib import Path
from functools import lru_cache

from ..coc.validate import STAGES
from ..prep.sample import PreparedClip
from .catalog import Catalog, NotFound, read_rows
from .data import CAMERA, _eval_rows, bundle, coc_config, cut_in_tags, review_entry
from .graph import NODES


def _stat(status="done", lines=None, steps=None, badge=None, callout=None, badge_kind="warn",
          callout_step=None) -> dict:
    """badge_kind: "warn" = the machine asks a person to look; "info" = a fact a person recorded.
    callout_step: the step the callout is about; it shows only there (None = on the node itself)."""
    return {"status": status, "lines": lines or [], "steps": steps or {}, "badge": badge, "badge_kind": badge_kind,
            "callout": callout, "callout_step": callout_step}


def _step(text: str, bad: bool = False, warn: bool = False) -> dict:
    """bad = something failed; warn = waiting for a person to look."""
    return {"text": text, "bad": bad, "warn": warn}


@lru_cache(maxsize=8)
def _n_valid_t0(clip_dir: str, mtime: float) -> int:
    clip = PreparedClip(clip_dir)
    return len(clip.valid_t0s(cameras=clip.cameras))


def _range(values) -> str:
    lo, hi = min(values), max(values)
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def _scores(evaluation: dict) -> list[float]:
    return [v for k, v in evaluation.items() if k != "explanation" and "hallucination" not in k
            and isinstance(v, (int, float))]


def _clip_side(cat: Catalog, clip_id: str) -> dict:
    clip, ego, meta = bundle(cat, clip_id)
    frames = clip.meta.get("frames") or {c: len(t) for c, t in clip.frame_t.items()}
    n_cam = len(clip.cameras)
    n_bad = len(clip.intervals)
    gaps = sum(1 for iv in clip.intervals if iv.get("camera") == CAMERA)
    d = cat.clip_dir(clip_id)
    n_b = _n_valid_t0(str(d), (d / "meta.json").stat().st_mtime)
    dur = clip.meta["duration_us"] / 1e6
    n_cand = int(clip.meta["duration_us"] // 100_000) + 1
    ego_hz = (len(clip.ego_t) - 1) / max(1e-9, (clip.ego_t[-1] - clip.ego_t[0]) / 1e6)
    calib = d / "calibration.json"
    calib_from = None
    if calib.is_file():
        y, m, day = json.loads(calib.read_text())["valid_from"].split("-")
        calib_from = f"{day}/{m}/{y}"
    return {
        "raw": _stat(lines=[f"{n_cam} camera, {_range(frames.values())} ảnh mỗi camera",
                            f"dài {clip.meta['duration_us'] / 1e6:.1f} s"]),
        "prep": _stat(lines=[f"{n_bad} đoạn lỗi"], steps={
            "1": _step(f"clip dài {dur:.1f} s, {n_cam} camera"),
            "2": _step(f"bộ có hiệu lực từ {calib_from}" if calib_from else "không có calibration.json", not calib_from),
            "3": _step(f"{len(clip.ego_t)} mốc, ~{ego_hz:.0f} Hz"), "4": _step(f"{n_bad} đoạn lỗi")}),
        "clip": _stat(lines=[f"quỹ đạo xe 10 Hz, {len(ego.t)} mốc", f"{CAMERA} mất {gaps} frame lẻ"]),
        "sampling": _stat(lines=[f"{n_b} mẫu lái"], steps={
            "1": _step(f"{n_cand} t0"), "2": _step("80 + 4 mốc / mẫu"), "3": _step(f"{n_b} hợp lệ"),
            "4": _step("80 mốc, gốc tại xe lúc t0"), "5": _step(f"{n_cam} × 4 ảnh / mẫu"),
            "6": _step("45 token / mẫu"), "7": _step("128 token / mẫu"), "8": _step("3 tin nhắn / mẫu"),
            "9": _step(f"{n_b} mẫu")}),
        "sample_b": _stat(lines=[f"{n_b} mẫu hợp lệ (đủ {n_cam} camera)"]),
    }


def _phase2_count(cat: Catalog, clip_id: str, run: str) -> str:
    """Train-ready samples of this clip and run in <data>/samples/phase2 (scripts/export_phase2.py)."""
    d = cat.cfg.processed_dir.parent / "samples" / "phase2"
    try:
        meta = json.loads((d / "dataset.json").read_text())
    except (OSError, ValueError):
        return "chưa xuất"
    if Path(meta.get("coc_run", "")).name != run:
        return f"chưa xuất (đang có của lần chạy {Path(meta.get('coc_run', '')).name})"
    return f"{(meta['clips'].get(clip_id) or {}).get('num_samples', 0)} mẫu trong samples/phase2"


def _phase2(cat: Catalog, clip_id: str, run: str | None) -> dict[str, dict]:
    """Stats of the phase 2 nodes: keyframes, CoC labeling, CoC trace, CoC sampling and C."""
    clip, ego, meta = bundle(cat, clip_id)
    has_tracker = cat.cfg.cut_in_dir.is_dir() and (cat.cfg.cut_in_dir / clip_id / "tags.jsonl").is_file()
    n_cut = sum(1 for g in cut_in_tags(cat, clip_id) if g.tag == "cut_in")
    kf_steps = {"1": _step(f"{len(meta)} đoạn"),
                "3": _step(f"{n_cut} cut-in") if has_tracker else _step("chưa chạy tracker", True)}
    cfg = coc_config()
    n_img = int(round((cfg.history_s + cfg.future_s) / cfg.step_s))
    try:
        kfs = cat.keyframes(run, clip_id)["items"] if run else None
    except NotFound:
        kfs = None
    if kfs is None:
        from ..coc.keyframes import select_keyframes

        sel = select_keyframes(clip, cut_in_tags(cat, clip_id), cfg).keyframes
        kf_steps["6"] = _step(f"{len(sel)} mốc, {sum(k.ok for k in sel)} dùng")
        missing = _stat("missing", ["chưa có lần chạy CoC cho clip này"])
        return {"kf_select": _stat(lines=[f"{sum(k.ok for k in sel)} keyframe"], steps=kf_steps),
                "coc_label": missing, "coc_trace": missing, "coc_sample": missing, "sample_c": missing}

    run_dir = cat.run_dir(run)
    n_ok = sum(k["status"] == "ok" for k in kfs)
    labeled = [k for k in kfs if k["has_label"]]
    usage = [u for u in read_rows(run_dir / "usage.jsonl") if u.get("clip_id") == clip_id]
    cost = {s: sum((u.get("usage") or {}).get("cost_usd") or 0.0 for u in usage if u["step"].startswith(s))
            for s in ("coc", "stage")}
    errors = sum(1 for u in usage if u.get("error"))
    rows = [r for s in STAGES for r in _eval_rows(run_dir, s) if r.get("clip_id") == clip_id]
    scores = [x for r in rows if r.get("ok") for x in _scores(r.get("evaluation") or {})]
    reviews = [review_entry(run_dir, clip_id, k["t_us"]) for k in labeled]
    verdicts = [(e or {}).get("verdict") for e in reviews]
    n_lab, n_rev, n_wrong = len(labeled), sum(v is not None for v in verdicts), verdicts.count("wrong")

    kf_steps["6"] = _step(f"{len(kfs)} mốc, {n_ok} dùng")
    steps = {"1": _step(f"{n_ok} × {n_img} ảnh"), "2": _step(f"{n_lab} câu, ${cost['coc']:.3f}")}
    low = f", thấp nhất {min(scores):.2f}" if scores else ""
    steps["3"] = _step(f"{len(rows)} lượt{low}", any(not r.get("ok") for r in rows))
    # the machine cannot tell right from wrong: it only asks for a look (not reviewed, unsure, VLM vs tracker);
    # "sai" is always the reviewer's verdict and is said so
    from .results import disagreements, labels, settled

    open_dis = [d for d in disagreements(cat, clip_id, labels(cat, run, clip_id)["items"]) if not settled(d)]
    n_open = sum(v in (None, "unsure") for v in verdicts)
    said = f"người duyệt chấm {n_wrong} sai" if n_wrong else ""
    steps["4"] = _step(f"{n_rev}/{n_lab} đã duyệt" + (f"; {said}" if said else ""),
                       warn=n_open > 0 or bool(open_dis))
    callout = None
    if open_dis:
        callout = (f"{len(open_dis)} chỗ câu CoC và tracker nói khác nhau về cut-in mà chưa có kết quả duyệt. "
                   "Máy không biết bên nào đúng: cần người xem ở bước 4.")
    elif n_wrong and scores and all(r.get("ok") for r in rows):
        callout = (f"Ghi nhận: {said}/{n_lab} câu, trong khi điểm VLM tự chấm đều ≥ {min(scores):.2f}. "
                   "Điểm tự chấm không thay được người duyệt.")
    need = n_open + len([d for d in open_dis if d["kind"] == "tagger_only"])
    label = _stat("error" if errors else "done", [f"{n_ok} keyframe → {n_lab} câu CoC, ${cost['coc'] + cost['stage']:.3f}"],
                  steps, f"{need} cần người xem" if need else (f"người duyệt: {n_wrong} sai" if n_wrong else None),
                  callout, badge_kind="warn" if need else "info", callout_step="4")
    trace = _stat("done" if n_lab else "missing",
                  [f"{n_lab} CoC trace", f"người duyệt: {n_rev - n_wrong} đúng, {n_wrong} sai; {n_lab - n_rev} chưa duyệt"],
                  badge=f"{n_open} chưa duyệt" if n_open else None)

    sdir = run_dir / clip_id / "samples"
    n_c = len(list(sdir.glob("*.json"))) if sdir.is_dir() else 0
    # the rule of Lấy mẫu CoC step 1: a person's corrected sentence, or the VLM one judged right
    n_use = sum(1 for e in reviews if e and (e.get("corrected_coc") or e.get("verdict") == "ok"))
    sampling = _stat("done" if n_c else "missing", [f"{n_use}/{n_lab} CoC trace dùng được → {n_c} mẫu C"],
                     {"1": _step(f"{n_use}/{n_lab} dùng được", warn=n_use < n_lab), "2": _step(f"{n_c} mẫu"),
                      "3": _step(f"{n_c} mẫu C thô"), "4": _step(_phase2_count(cat, clip_id, run))})
    c = _stat("done" if n_c else "missing", [f"{n_c} mẫu C"])
    return {"kf_select": _stat(lines=[f"{n_ok} keyframe"], steps=kf_steps), "coc_label": label, "coc_trace": trace,
            "coc_sample": sampling, "sample_c": c}


def node_stats(cat: Catalog, clip_id: str, run: str | None = None) -> dict[str, dict]:
    out = _clip_side(cat, clip_id)
    out.update(_phase2(cat, clip_id, run))
    for n in NODES:
        out.setdefault(n.id, _stat("todo"))
    return out

