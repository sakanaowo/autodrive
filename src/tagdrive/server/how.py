"""Values of the parameters behind each step's method ("Làm gì" card), read from what the clip / run actually
used: prep settings from the clip's meta.json, cut-in settings from the tracker's run.yaml, VLM settings from
the run.yaml of the VLM run, the rest of the CoC settings from configs/coc.yaml. A value that cannot be found
is None (the card says so) rather than a default."""

from __future__ import annotations

import json
from dataclasses import asdict

import yaml

from .catalog import Catalog, NotFound, child
from .data import coc_config

FROM = {
    "prep": "meta.json của clip",
    "cut_in": "run.yaml của tracker",
    "coc": "configs/coc.yaml",
    "run": "run.yaml của lần chạy VLM",
    "=": "hằng số trong code",
}


def _run_entry(cat: Catalog, run: str, clip_id: str) -> dict:
    """The latest run.yaml entry of the clip in that run (one entry per pipeline run). Offline rebuilds are
    skipped: they record the current configs/coc.yaml, not what the labels were made with."""
    path = cat.run_dir(run) / "run.yaml"
    if not path.is_file():
        return {}
    entries = (yaml.safe_load(path.read_text()) or {}).get("runs") or []
    mine = [e for e in entries if e.get("clip_id") == clip_id and not e.get("offline")]
    return mine[-1] if mine else {}


def _sources(cat: Catalog, clip_id: str | None, run: str | None = None) -> dict[str, dict]:
    src: dict[str, dict] = {"coc": asdict(coc_config())}
    if not clip_id:
        return src
    if run:
        try:
            src["run"] = _run_entry(cat, run, clip_id)
        except NotFound:
            pass
    try:
        meta = json.loads((cat.clip_dir(clip_id) / "meta.json").read_text())
        src["prep"] = meta.get("config") or {}
    except (NotFound, OSError, ValueError):
        pass
    if cat.cfg.cut_in_dir.is_dir():
        tracker_run = child(cat.cfg.cut_in_dir, clip_id) / "run.yaml"
        if tracker_run.is_file():
            src["cut_in"] = yaml.safe_load(tracker_run.read_text()) or {}
    return src


def _fmt(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def lookup(src: dict[str, dict], source: str) -> tuple[str | None, str]:
    """('value', 'where it comes from') for a Param.source."""
    if source.startswith("="):
        return source[1:], FROM["="]
    kind, _, key = source.partition(".")
    v = src.get(kind)
    for k in key.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return _fmt(v), FROM.get(kind, kind)


def fill_params(graph: dict, cat: Catalog, clip_id: str | None, run: str | None = None) -> dict:
    """Adds `value` and `from` to every parameter of every step's `how`, in place."""
    src = _sources(cat, clip_id, run)
    for n in graph["nodes"]:
        for s in n["steps"]:
            for p in (s.get("how") or {}).get("params", []):
                p["value"], p["from"] = lookup(src, p["source"])
    return graph
