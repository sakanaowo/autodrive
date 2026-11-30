"""Every CoC label of a run in one list: sentence, the 3 validation passes, the human verdict, and whether the
C sample on disk already carries that verdict (if not, the C samples need a rebuild)."""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import yaml

from ..coc.label import label_path
from ..coc.review import load_review, review_for
from ..coc.sample import sample_paths
from .catalog import Catalog, NotFound, read_rows
from .data import CAMERA, _eval_rows, _r, coc_config, cut_in_tags, label_parts, prepared


def _stage(row: dict | None) -> dict | None:
    """Lowest score, highest hallucination score and the explanation of one pass; None if it did not run."""
    if not row:
        return None
    ev = row.get("evaluation") if row.get("ok") else None
    if not ev:
        return {"ok": False, "min": None, "hallucination": None, "explanation": row.get("error") or row.get("parse_error")}
    nums = {k: v for k, v in ev.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    good = [v for k, v in nums.items() if "hallucination" not in k]
    bad = [v for k, v in nums.items() if "hallucination" in k]
    return {"ok": True, "min": min(good) if good else None, "hallucination": max(bad) if bad else None,
            "explanation": ev.get("explanation")}


def labels(cat: Catalog, run: str, clip_id: str | None = None) -> dict:
    run_dir = cat.run_dir(run)
    try:
        review = load_review(run_dir / "review.yaml")
        review_error = None
    except ValueError as e:
        review, review_error = {"reviewer": None, "labels": []}, str(e)
    rows = {s: {r.get("row_key"): r for r in _eval_rows(run_dir, s)} for s in (1, 2, 3)}
    items = []
    for cid in [clip_id] if clip_id else cat.run_clips(run):
        for k in cat.keyframes(run, cid)["items"]:
            ypath = label_path(run_dir, cid, k["t_us"])
            if not ypath.is_file():
                continue
            rec = yaml.safe_load(ypath.read_text(encoding="utf-8"))
            human = review_for(review, cid, k["t_us"])
            entry = next((e for e in review["labels"] if e.get("clip_id") == cid
                          and abs(round(float(e["t_s"]) * 1e6) - k["t_us"]) < 50_000), None)
            _, js = sample_paths(run_dir, cid, k["t_us"])
            sample = None
            if js.is_file():
                meta = json.loads(js.read_text(encoding="utf-8"))
                in_sample = meta.get("human_review")
                sample = {"human_review": in_sample,
                          "stale": (in_sample or {}).get("verdict") != (human or {}).get("verdict")}
            coc, structured = label_parts(rec["final_content"])
            items.append({
                "clip_id": cid, "t_us": k["t_us"], "sources": k["sources"],
                "coc": coc, "structured": structured,
                "cost_usd": (rec.get("model_usage") or {}).get("cost_usd"),
                "stages": {str(s): _stage(rows[s].get(f"{cid}_{k['t_us']}")) for s in (1, 2, 3)},
                "verdict": entry.get("verdict") if entry else None,
                "note": (entry or {}).get("note") or "",
                "corrected_coc": (entry or {}).get("corrected_coc") or "",
                "sample": sample,
            })
    return {"run": run, "reviewer": review["reviewer"], "review_error": review_error, "items": items,
            "needs_rebuild": sum(1 for i in items if i["sample"] is None or i["sample"]["stale"])}


def sample_c(cat: Catalog, run: str, clip_id: str, t_us: int) -> dict:
    """One C sample as written to disk: the JSON part, and from the .npz the arrays a reader checks by eye
    (trajectory, 64 x (accel, curvature)) plus the shape of every array. `stale`: the verdict in review.yaml
    differs from the one in the sample, so a rebuild is due."""
    run_dir = cat.run_dir(run)
    npz, js = sample_paths(run_dir, clip_id, int(t_us))
    if not js.is_file() or not npz.is_file():
        raise NotFound(f"mẫu C {clip_id} @ {t_us}")
    meta = json.loads(js.read_text(encoding="utf-8"))
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    try:
        human = review_for(load_review(run_dir / "review.yaml"), clip_id, int(t_us))
    except ValueError:
        human = None
    act = arrays.get("action")
    return {
        "clip_id": clip_id, "t_us": int(t_us),
        "files": {"npz": npz.name, "json": js.name, "npz_bytes": npz.stat().st_size, "json_bytes": js.stat().st_size},
        "meta": {k: v for k, v in meta.items() if k != "image_files"},
        "n_image_files": len(meta.get("image_files") or []),
        "arrays": [{"name": k, "shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()],
        "future_t": _r(arrays["ego_future_tvals"]) if "ego_future_tvals" in arrays else None,
        "history_xyz": _r(arrays["ego_history_xyz"]) if "ego_history_xyz" in arrays else None,
        "future_xyz": _r(arrays["ego_future_xyz"]) if "ego_future_xyz" in arrays else None,
        "action": None if act is None else {"accel_mps2": _r(act[:, 0], 4), "curvature_1pm": _r(act[:, 1], 5)},
        "stale": (meta.get("human_review") or {}).get("verdict") != (human or {}).get("verdict"),
    }


# the CoC sentence speaks of a cut-in: "cut in", "cuts in", "cutting into", "cut-in"
CUT_RE = re.compile(r"\bcut(?:s|ting)?[- ]in", re.IGNORECASE)


def _front_idx(cat: Catalog, clip_id: str, t_s: float) -> int:
    """CAM_P_F frame nearest to t (clip axis, s), for a thumbnail."""
    ft = prepared(cat, clip_id).frame_t[CAMERA]
    return int(np.clip(np.searchsorted(ft, t_s * 1e6), 0, len(ft) - 1))


def disagreements(cat: Catalog, clip_id: str, items: list[dict]) -> list[dict]:
    """Where the CoC sentences and CutInTagger disagree on a cut-in inside the window the VLM saw.
    `items`: the clip's entries of `labels()`. A signal for the reviewer, never a verdict."""
    cfg = coc_config()
    front0 = float(prepared(cat, clip_id).frame_t[CAMERA][0]) / 1e6
    tags = [{"start_s": front0 + g.start_s, "end_s": front0 + g.end_s, "track_id": g.attributes.get("track_id"),
             "enter_s": None if g.attributes.get("enter_s") is None else front0 + g.attributes["enter_s"]}
            for g in cut_in_tags(cat, clip_id)]

    def window(i):
        return i["t_us"] / 1e6 - cfg.history_s, i["t_us"] / 1e6 + cfg.future_s

    out = []
    for i in items:
        lo, hi = window(i)
        if CUT_RE.search(i["coc"]) and not any(g["start_s"] < hi and g["end_s"] > lo for g in tags):
            out.append({"kind": "vlm_only", "clip_id": clip_id, "t_us": i["t_us"], "coc": i["coc"],
                        "verdict": i["verdict"], "note": i["note"], "tag": None,
                        "frame_idx": _front_idx(cat, clip_id, i["t_us"] / 1e6)})
    for g in tags:
        seen = [i for i in items if window(i)[0] < g["end_s"] and window(i)[1] > g["start_s"]]
        if not any(CUT_RE.search(i["coc"]) for i in seen):
            t = g["enter_s"] if g["enter_s"] is not None else g["start_s"]
            out.append({"kind": "tagger_only", "clip_id": clip_id, "t_us": int(round(t * 1e6)), "coc": None,
                        "verdict": None, "note": "",
                        "tag": {k: None if v is None else round(v, 3) if isinstance(v, float) else v
                                for k, v in g.items()},
                        "labels_seen": [i["t_us"] for i in seen], "frame_idx": _front_idx(cat, clip_id, t)})
    return out


def settled(d: dict) -> bool:
    """The reviewer judged the label behind this disagreement (ok / wrong), so it needs no more looking."""
    return d["kind"] == "vlm_only" and d["verdict"] in ("ok", "wrong")


def summary(cat: Catalog, run: str) -> dict:
    """Results page of a run: cost per clip and step, every label (scores, verdicts), counts by verdict, and
    where the VLM and CutInTagger disagree on a cut-in inside the 8 s window the VLM saw. The disagreements
    are hints for the reviewer, not conclusions."""
    run_dir = cat.run_dir(run)
    lab = labels(cat, run)
    cfg = coc_config()
    clips = cat.run_clips(run)
    usage = read_rows(run_dir / "usage.jsonl")
    steps = ("coc", "stage1", "stage2", "stage3")
    cost = []
    for cid in clips:
        rows = [u for u in usage if u.get("clip_id") == cid]
        by = {s: round(sum((u.get("usage") or {}).get("cost_usd") or 0.0 for u in rows if u.get("step") == s), 6)
              for s in steps}
        cost.append({"clip_id": cid, **by, "calls": len(rows), "errors": sum(1 for u in rows if u.get("error"))})

    disagree = [d for cid in clips for d in disagreements(cat, cid, [i for i in lab["items"] if i["clip_id"] == cid])]
    counts = Counter(i["verdict"] or "none" for i in lab["items"])
    return {"run": cat._run_item(run), "window_s": [cfg.history_s, cfg.future_s], "cost": cost,
            "verdicts": {k: counts.get(k, 0) for k in ("ok", "wrong", "unsure", "none")},
            "labels": lab, "disagree": disagree}
