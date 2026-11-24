"""Lists clips, runs and keyframes with paging. This version scans folders; the queue feature
replaces the inside with an SQLite index without changing these methods."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..coc.review import MATCH_US, load_review

from tagdrive.server.config import UiConfig

MAX_LIMIT = 500


class NotFound(LookupError):
    pass


class BadRequest(ValueError):
    """Bad input from the client (HTTP 400)."""


class DataError(RuntimeError):
    """A data file on disk cannot be read as expected (HTTP 409)."""


def child(root: Path, name: str) -> Path:
    """`root / name` for a single path component; rejects anything that could leave `root`."""
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise BadRequest(f"bad name {name!r}")
    path = (root / name).resolve()
    if path.parent != root.resolve():
        raise BadRequest(f"bad name {name!r}")
    return path


def _page(items: list, limit: int, offset: int) -> dict:
    if not 1 <= limit <= MAX_LIMIT or offset < 0:
        raise BadRequest(f"limit must be 1..{MAX_LIMIT} and offset >= 0")
    return {"items": items[offset:offset + limit], "total": len(items), "limit": limit, "offset": offset}


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


class Catalog:
    def __init__(self, cfg: UiConfig):
        self.cfg = cfg

    # ---- clips
    def clip_dir(self, clip_id: str) -> Path:
        d = child(self.cfg.processed_dir, clip_id)
        if not (d / "meta.json").is_file():
            raise NotFound(f"clip {clip_id}")
        return d

    def _clip_ids(self) -> list[str]:
        root = self.cfg.processed_dir
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if (d / "meta.json").is_file())

    def clips(self, limit: int = 50, offset: int = 0) -> dict:
        page = _page(self._clip_ids(), limit, offset)
        page["items"] = [self._clip_item(cid) for cid in page["items"]]
        return page

    def _clip_item(self, clip_id: str) -> dict:
        meta = json.loads((self.clip_dir(clip_id) / "meta.json").read_text())
        return {"id": clip_id, "vehicle": meta.get("vehicle"), "duration_s": meta["duration_us"] / 1e6,
                "cameras": meta["cameras"], "frames": meta.get("frames", {})}

    # ---- runs
    def run_dir(self, run: str) -> Path:
        d = child(self.cfg.coc_dir, run)
        if not d.is_dir():
            raise NotFound(f"run {run}")
        return d

    def _run_names(self) -> list[str]:
        root = self.cfg.coc_dir
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if (d / "run.yaml").is_file())

    def run_clips(self, run: str) -> list[str]:
        d = self.run_dir(run)
        return sorted(c.name for c in d.iterdir() if (c / "keyframes.json").is_file())

    def runs(self, limit: int = 50, offset: int = 0) -> dict:
        page = _page(self._run_names(), limit, offset)
        page["items"] = [self._run_item(r) for r in page["items"]]
        return page

    def _run_item(self, run: str) -> dict:
        d = self.run_dir(run)
        entries = (yaml.safe_load((d / "run.yaml").read_text()) or {}).get("runs") or [{}]
        last = entries[-1]
        usage = read_rows(d / "usage.jsonl")
        cost = sum((u.get("usage") or {}).get("cost_usd") or 0.0 for u in usage)
        return {"name": run, "model": last.get("model"), "reasoning_effort": last.get("reasoning_effort"),
                "updated": last.get("time"),
                "clips": self.run_clips(run), "cost_usd": cost, "calls": len(usage),
                "errors": sum(1 for u in usage if u.get("error"))}

    # ---- keyframes of one (run, clip)
    def label_dir(self, run: str, clip_id: str) -> Path:
        d = child(self.run_dir(run), clip_id)
        if not (d / "keyframes.json").is_file():
            raise NotFound(f"run {run} has no keyframes for clip {clip_id}")
        return d

    def keyframes(self, run: str, clip_id: str, limit: int = MAX_LIMIT, offset: int = 0) -> dict:
        d = self.label_dir(run, clip_id)
        kfs = json.loads((d / "keyframes.json").read_text())
        try:
            review = load_review(self.run_dir(run) / "review.yaml")
        except ValueError:  # unreadable review: the list still loads, saving reports the problem
            review = {"labels": []}
        for k in kfs:
            k["has_label"] = (d / f"cot_{k['t_us']}.yaml").is_file()
            e = next((e for e in review["labels"] if e.get("clip_id") == clip_id
                      and abs(round(float(e["t_s"]) * 1e6) - k["t_us"]) < MATCH_US), None)
            k["verdict"] = e.get("verdict") if e else None
        return _page(kfs, limit, offset)
