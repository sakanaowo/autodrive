"""Human cut-in labels of a clip (T3e): read and replace `human_labels/<clip>.yaml` through `tagdrive.evaluate`."""

from __future__ import annotations

import datetime as dt
import re
import shutil
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tagdrive.evaluate import _check_label, is_labeled, load_labels, save_human_labels

from tagdrive.fileio import leading_comments

from .jobs import JobBusy
from .paths import get_run

router = APIRouter(prefix="/api/runs/{run_id}/clips/{clip}")
CLASSES = ("car", "bus", "truck")
SIDES = ("left", "right")
TAG = "cut_in"
KNOWN = {"tag", "start_s", "end_s", "enter_s", "cls", "side", "start_observed", "note"}
INLINE_COMMENT = re.compile(r"(^|\s)#")


class LabelsBody(BaseModel):
    labels: list[dict]


def _path(request: Request, run_id: str, clip: str):
    run = get_run(request, run_id)
    if clip not in run.clips:
        raise HTTPException(404, "clip not found")
    return run.step_dir("T3e") / "human_labels" / f"{clip}.yaml"


def _has_body_comments(path: Path) -> bool:
    """True when the file has comment text after its leading comment block (a save would drop it)."""
    if not path.is_file():
        return False
    head = leading_comments(path)
    body = path.read_text(encoding="utf-8")[len(head):]
    return any(INLINE_COMMENT.search(line) for line in body.splitlines())


def _existing(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [x for x in (raw.get("labels") or []) if isinstance(x, dict)]


def _carry_unknown(labels: list[dict], old: list[dict]) -> list[dict]:
    """Keep the unknown keys of each existing entry (by index, only when the count is unchanged, so a deleted or
    added entry cannot shift them onto another one); `touch_s` only fills a missing enter_s."""
    if len(labels) != len(old):
        return labels
    for new, prev in zip(labels, old):
        for k, v in prev.items():
            if k == "touch_s":
                if "enter_s" not in new and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                    new["enter_s"] = round(float(v), 2)
            elif k not in KNOWN and k not in new:
                new[k] = v
    return labels


def _archive(path: Path) -> None:
    """Copy the file to `.history/<clip>_<time>.yaml` (suffix _N on a collision); code never deletes these."""
    if not path.is_file():
        return
    hist = path.parent / ".history"
    hist.mkdir(exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    dst, n = hist / f"{path.stem}_{stamp}.yaml", 1
    while dst.exists():
        n += 1
        dst = hist / f"{path.stem}_{stamp}_{n}.yaml"
    shutil.copy2(path, dst)


def _clean(item: dict, i: int) -> dict:
    """One label as stored: known keys only, values checked; ValueError (-> 422) otherwise."""
    out: dict = {"tag": TAG}
    for key in ("start_s", "end_s", "enter_s"):
        v = item.get(key)
        if v is None:
            if key != "enter_s":
                raise ValueError(f"đoạn {i + 1}: thiếu {key}")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"đoạn {i + 1}: {key} phải là số")
        if v < 0:
            raise ValueError(f"đoạn {i + 1}: {key} không được âm")
        out[key] = round(float(v), 2)
    for key, allowed in (("cls", CLASSES), ("side", SIDES)):
        v = item.get(key)
        if v in (None, ""):
            continue
        if v not in allowed:
            raise ValueError(f"đoạn {i + 1}: {key} phải là một trong {', '.join(allowed)}")
        out[key] = v
    if item.get("start_observed") is False:
        out["start_observed"] = False
    out["note"] = str(item.get("note") or "")
    for k, v in item.items():  # unknown keys the page got from GET and sends back
        if k not in KNOWN and k != "touch_s":
            out[k] = v
    return out


@router.get("/cut_in_labels")
def get_labels(request: Request, run_id: str, clip: str) -> dict:
    path = _path(request, run_id, clip)
    if not is_labeled(path):
        return {"labeled": False, "labels": [], "has_body_comments": _has_body_comments(path)}
    labels = []
    for g in load_labels(path):
        if g.tag != TAG:
            continue
        item = {"start_s": g.start_s, "end_s": g.end_s, **g.attributes}
        if "touch_s" in item:  # the name older label files used for enter_s
            item.setdefault("enter_s", item.pop("touch_s"))
        labels.append(item)
    return {"labeled": True, "labels": [{k: v for k, v in x.items() if k != "tag"} for x in labels],
            "has_body_comments": _has_body_comments(path)}


@router.put("/cut_in_labels")
def put_labels(request: Request, run_id: str, clip: str, body: LabelsBody) -> dict:
    path = _path(request, run_id, clip)
    runner = request.app.state.jobs
    try:
        token = runner.claim(run_id, "labels")
    except JobBusy:
        raise HTTPException(409, "đang có một việc chạy, lưu sau khi nó xong") from None
    try:
        labels = _carry_unknown([_clean(x, i) for i, x in enumerate(body.labels)], _existing(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(labels):
            _check_label(item, i)
        _archive(path)
        save_human_labels(path, clip, labels)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    finally:
        runner.release(token)
    return get_labels(request, run_id, clip)
