"""Human cut-in labels of a clip (T3e): read and replace `human_labels/<clip>.yaml` through `tagdrive.evaluate`."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tagdrive.evaluate import is_labeled, load_labels, save_human_labels

from .paths import get_run

router = APIRouter(prefix="/api/runs/{run_id}/clips/{clip}")
CLASSES = ("car", "bus", "truck")
SIDES = ("left", "right")
TAG = "cut_in"


class LabelsBody(BaseModel):
    labels: list[dict]


def _path(request: Request, run_id: str, clip: str):
    run = get_run(request, run_id)
    if clip not in run.clips:
        raise HTTPException(404, "clip not found")
    return run.step_dir("T3e") / "human_labels" / f"{clip}.yaml"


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
    return out


@router.get("/cut_in_labels")
def get_labels(request: Request, run_id: str, clip: str) -> dict:
    path = _path(request, run_id, clip)
    if not is_labeled(path):
        return {"labeled": False, "labels": []}
    labels = []
    for g in load_labels(path):
        if g.tag != TAG:
            continue
        item = {"start_s": g.start_s, "end_s": g.end_s, **g.attributes}
        if "touch_s" in item:  # the name older label files used for enter_s
            item.setdefault("enter_s", item.pop("touch_s"))
        labels.append(item)
    return {"labeled": True, "labels": [{k: v for k, v in x.items() if k != "tag"} for x in labels]}


@router.put("/cut_in_labels")
def put_labels(request: Request, run_id: str, clip: str, body: LabelsBody) -> dict:
    path = _path(request, run_id, clip)
    if request.app.state.jobs.current() is not None:
        raise HTTPException(409, "đang có một việc chạy, lưu sau khi nó xong")
    try:
        labels = [_clean(x, i) for i, x in enumerate(body.labels)]
        path.parent.mkdir(parents=True, exist_ok=True)
        save_human_labels(path, clip, labels)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    return get_labels(request, run_id, clip)
