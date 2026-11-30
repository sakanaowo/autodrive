"""Readers behind the detail panels: timeline, tracker output, one keyframe's label / checks / C sample,
vault notes. Times are seconds on the clip axis unless the key ends in `_us`."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..coc.config import CocConfig
from ..coc.keyframes import ego_10hz, select_keyframes, window_us
from ..coc.label import label_path
from ..coc.review import MATCH_US, load_review
from ..coc.validate import STAGES
from ..prep.sample import PreparedClip
from ..schema import Tag, read_jsonl
from ..taggers.meta_action import run_meta_action
from .catalog import BadRequest, Catalog, NotFound, child
from .config import UiConfig

CAMERA = "CAM_P_F"
COC_YAML = Path(__file__).resolve().parents[3] / "configs" / "coc.yaml"
VAULT_MEDIA = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".pdf"}
_EXTRA_KEYS = ("model", "requested_model", "reasoning_effort", "max_output_tokens", "response_id", "seconds",
               "keyframe_sources", "clamped_from_us", "feed_lateral_meta_action", "camera")
_EVAL_KEYS = ("ok", "error", "parse_error", "evaluation", "frame_times_us", "usage", "video_segment", "response_id")


def label_parts(final_content: dict) -> tuple[str, dict | None]:
    """(CoC sentence, structured part) of a label's `final_content`.

    The structured part (driving decision + critical components, prompt coc_structured_v1, paper §4.1) is None
    for a sentence-only label of the repo prompt. Both kinds keep the sentence at the same place.
    """
    coc = final_content["ego_behavior_schema"]["effect_on_ego_behavior"]
    if "driving_decision" not in final_content:
        return coc, None
    return coc, {"driving_decision": final_content["driving_decision"],
                 "critical_components": final_content.get("critical_components") or []}


def coc_config() -> CocConfig:
    return CocConfig.from_yaml(COC_YAML) if COC_YAML.is_file() else CocConfig()


@lru_cache(maxsize=8)
def _bundle(clip_dir: str, mtime: float):
    """PreparedClip, its 10 Hz ego motion and meta-action tags (cached until the clip is rewritten)."""
    clip = PreparedClip(clip_dir)
    ego = ego_10hz(clip, CAMERA)
    return clip, ego, run_meta_action(ego, clip.meta["clip_id"])


def bundle(cat: Catalog, clip_id: str):
    d = cat.clip_dir(clip_id)
    return _bundle(str(d), (d / "meta.json").stat().st_mtime)


def prepared(cat: Catalog, clip_id: str) -> PreparedClip:
    return bundle(cat, clip_id)[0]


def _r(x, nd=3) -> list:
    """Rounded nested list; NaN / inf become None (JSON has no NaN)."""
    a = np.asarray(x, dtype=float)
    out = np.round(a, nd).astype(object)
    out[~np.isfinite(a)] = None
    return out.tolist()


def cut_in_tags(cat: Catalog, clip_id: str) -> list[Tag]:
    path = child(cat.cfg.cut_in_dir, clip_id) / "tags.jsonl" if cat.cfg.cut_in_dir.is_dir() else None
    return read_jsonl(path) if path and path.is_file() else []


def timeline(cat: Catalog, clip_id: str, run: str | None = None) -> dict:
    clip, ego, meta_tags = bundle(cat, clip_id)
    cfg = coc_config()
    ft = clip.frame_t[CAMERA]
    front0 = float(ft[0]) / 1e6
    tags = cut_in_tags(cat, clip_id)
    lo, hi = window_us(clip, cfg)
    if run is not None:
        kfs, source = cat.keyframes(run, clip_id)["items"], "run"
    else:
        kfs = [{**k.as_dict(), "has_label": False} for k in select_keyframes(clip, tags, cfg).keyframes]
        source = "computed"
    return {
        "clip_id": clip_id, "duration_s": clip.meta["duration_us"] / 1e6, "camera": CAMERA,
        "frame_t": _r(ft / 1e6, 4),
        "speed": {"t": _r(ego.t), "v": _r(ego.speed)},
        "ego": {"t": _r(ego.t), "x": _r(ego.x - ego.x[0], 2), "y": _r(ego.y - ego.y[0], 2),
                "heading_deg": _r(np.degrees(ego.heading - ego.heading[0]), 2)},
        "meta_action": [{"tag": g.tag, "start_s": g.start_s, "end_s": g.end_s} for g in meta_tags],
        "cut_in": [{"start_s": round(front0 + g.start_s, 3), "end_s": round(front0 + g.end_s, 3),
                    "track_id": g.attributes.get("track_id"), "side": g.attributes.get("side"),
                    "enter_s": None if g.attributes.get("enter_s") is None else round(front0 + g.attributes["enter_s"], 3),
                    "confidence": g.confidence, "source": g.source}
                   for g in tags if g.tag == "cut_in"],
        "quality": [{"kind": iv["kind"], "camera": iv.get("camera"), "start_s": iv["start_us"] / 1e6,
                     "end_s": iv["end_us"] / 1e6} for iv in clip.intervals],
        "window": [lo / 1e6, hi / 1e6],
        "keyframes": kfs, "keyframes_source": source,
    }


def tracks(cat: Catalog, clip_id: str) -> dict:
    """CutInTagger tracks per car (columnar), boxes in source-image pixels, and the ego lane borders."""
    empty = {"available": False, "tracks": [], "lane": None}
    if not cat.cfg.cut_in_dir.is_dir():
        return empty
    d = child(cat.cfg.cut_in_dir, clip_id)
    if not (d / "tracks.csv").is_file():
        return empty
    front0 = float(prepared(cat, clip_id).frame_t[CAMERA][0]) / 1e6
    df = pd.read_csv(d / "tracks.csv")
    out = []
    for tid, g in df.groupby("id", sort=True):
        out.append({"id": int(tid), "cls": str(g["cls"].iloc[0]), "t": _r(g["t"] + front0, 4),
                    "frame": g["frame"].astype(int).tolist(),
                    "box": np.round(g[["x1", "y1", "x2", "y2"]].to_numpy(float), 1).tolist(),
                    "x_fwd": _r(g["x_fwd"]), "y_lat": _r(g["y_lat"])})
    lane = None
    if (d / "lane.csv").is_file():
        ln = pd.read_csv(d / "lane.csv")
        lane = {"t": _r(ln["t"] + front0, 4), "left_m": _r(ln["left_m"]), "right_m": _r(ln["right_m"])}
    return {"available": True, "tracks": out, "lane": lane}


def _eval_rows(run_dir: Path, stage: int) -> list[dict]:
    base = run_dir / STAGES[stage]["output"]
    if base.with_suffix(".json").is_file():
        return json.loads(base.with_suffix(".json").read_text())
    p = base.with_suffix(".jsonl")
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.is_file() else []


def review_entry(run_dir: Path, clip_id: str, t_us: int) -> dict | None:
    for e in load_review(run_dir / "review.yaml")["labels"]:
        if e.get("clip_id") == clip_id and abs(round(float(e["t_s"]) * 1e6) - t_us) < MATCH_US:
            return e
    return None


def keyframe_detail(cat: Catalog, run: str, clip_id: str, t_us: int) -> dict:
    kf = next((k for k in cat.keyframes(run, clip_id)["items"] if k["t_us"] == t_us), None)
    if kf is None:
        raise NotFound(f"no keyframe at {t_us} us in {run}/{clip_id}")
    run_dir = cat.run_dir(run)
    label = None
    ypath = label_path(run_dir, clip_id, t_us)
    if ypath.is_file():
        rec = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        coc, structured = label_parts(rec["final_content"])
        label = {
            "coc": coc,
            "structured": structured,
            "prompt_version": rec.get("coc_prompt_version"),
            "frames": rec["extra"]["frames"],
            "prompt": [{"role": m["role"], "m_type": m["m_type"],
                        "content": None if m["m_type"] == "video" else m["content"]} for m in rec["prompt"]],
            "usage": rec.get("model_usage"),
            "extra": {k: rec["extra"].get(k) for k in _EXTRA_KEYS},
        }
    key = f"{clip_id}_{t_us}"
    validation = {}
    for s in STAGES:
        rows = [r for r in _eval_rows(run_dir, s) if r.get("row_key") == key]
        validation[str(s)] = {k: rows[-1].get(k) for k in _EVAL_KEYS} if rows else None
    sample = None
    sdir = run_dir / clip_id / "samples"
    if (sdir / f"{t_us}.json").is_file() and (sdir / f"{t_us}.npz").is_file():
        z = np.load(sdir / f"{t_us}.npz")
        sample = {"meta": json.loads((sdir / f"{t_us}.json").read_text()),
                  "action": _r(z["action"], 5) if "action" in z.files else None,
                  "history_xyz": _r(z["ego_history_xyz"]), "future_xyz": _r(z["ego_future_xyz"]),
                  "history_t": _r(z["ego_history_tvals"]), "future_t": _r(z["ego_future_tvals"])}
    return {"clip_id": clip_id, "t_us": t_us, "keyframe": kf, "label": label, "validation": validation,
            "sample_c": sample, "review": review_entry(run_dir, clip_id, t_us)}


def note(cfg: UiConfig, rel: str) -> str:
    """Markdown of a vault note (read-only); `rel` is relative to the vault and must stay inside it."""
    vault = cfg.vault_dir.resolve()
    p = Path(rel)
    if p.is_absolute() or p.suffix != ".md":
        raise BadRequest(f"bad note path {rel!r}")
    path = (vault / p).resolve()
    if not path.is_relative_to(vault):
        raise BadRequest(f"bad note path {rel!r}")
    if not path.is_file():
        raise NotFound(f"note {rel}")
    return path.read_text(encoding="utf-8")


def vault_file(cfg: UiConfig, name: str) -> Path:
    """A file embedded in a note (`![[name]]`), found by name anywhere in the vault; media only."""
    vault = cfg.vault_dir.resolve()
    child(vault, name)  # validates a single path component
    if Path(name).suffix.lower() not in VAULT_MEDIA:
        raise NotFound(name)
    for p in sorted(vault.rglob(name)):
        rp = p.resolve()
        if rp.is_file() and rp.is_relative_to(vault):
            return rp
    raise NotFound(name)


def dry_run(cat: Catalog, clip_id: str) -> dict:
    """Keyframes and the estimated OpenAI cost of labeling them (`run_clip(dry_run=True)`), no API call."""
    from ..coc.pipeline import run_clip

    tags = cat.cfg.cut_in_dir / clip_id / "tags.jsonl"
    # dry_run returns before anything is written to out_dir
    s = run_clip(cat.clip_dir(clip_id), cat.cfg.coc_dir, tags if tags.is_file() else None, None, coc_config(),
                 dry_run=True)
    return {"clip_id": clip_id, "keyframes": [k.as_dict() for k in s.keyframes], "estimates": s.estimates,
            "cost_usd": sum(e["cost_usd"] or 0.0 for e in s.estimates)}
