"""Writes one human verdict into `<run>/review.yaml` (same format as tagdrive.coc.review)."""

from __future__ import annotations

import os
import shutil
import threading

import yaml

from ..coc.label import label_path
from ..coc.review import HEADER, MATCH_US, VERDICTS, load_review
from .catalog import BadRequest, Catalog, DataError, NotFound

_LOCK = threading.Lock()


def save_review(cat: Catalog, run: str, clip_id: str, t_us: int, verdict: str | None, note: str,
                corrected_coc: str) -> dict:
    """Set the entry of one label; other entries are kept, the old file is copied to review.yaml.bak."""
    if verdict is not None and verdict not in VERDICTS:
        raise BadRequest(f"verdict must be one of {sorted(VERDICTS)} or null, got {verdict!r}")
    run_dir = cat.run_dir(run)
    ypath = label_path(run_dir, clip_id, t_us)
    if not ypath.is_file():
        raise NotFound(f"no CoC label at {t_us} us in {run}/{clip_id}")
    coc = yaml.safe_load(ypath.read_text(encoding="utf-8"))["final_content"]["ego_behavior_schema"]["effect_on_ego_behavior"]
    path = run_dir / "review.yaml"
    with _LOCK:
        try:
            review = load_review(path)
        except ValueError as e:  # never overwrite what we cannot read
            raise DataError(f"review.yaml cannot be read, fix it by hand first: {e}") from e
        entry = next((e for e in review["labels"] if e.get("clip_id") == clip_id
                      and abs(round(float(e["t_s"]) * 1e6) - t_us) < MATCH_US), None)
        if entry is None:
            entry = {"clip_id": clip_id, "t_s": round(t_us / 1e6, 2)}
            review["labels"].append(entry)
        entry.update({"coc": coc, "verdict": verdict, "note": note or "", "corrected_coc": corrected_coc or ""})
        review["labels"].sort(key=lambda e: (e["clip_id"], float(e["t_s"])))
        body = {"reviewer": review["reviewer"], "labels": review["labels"]}
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(HEADER + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
        if path.exists():
            shutil.copy2(path, path.with_suffix(".yaml.bak"))
        os.replace(tmp, path)
    return dict(entry)
