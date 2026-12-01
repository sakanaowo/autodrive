"""Export self-contained training-sample packs (phase 1 from P1.1, phase 2 from P2.5) under `<data_root>/exports/`.

`pack_phase1` copies a record as it is, so the P2.5 records keep their `cot` and the same function packs both phases.
Nothing is written inside the run tree; the job slot is held while the pack is built, so no step is being rewritten.
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tagdrive.train.export import evenly_spaced, pack_phase1

from .jobs import JobBusy
from .samples import _dataset

router = APIRouter(prefix="/api/runs/{run_id}")


class ExportBody(BaseModel):
    phase: int
    ids: list[str] | None = None
    n: int | None = None


def _out_dir(data_root: Path, run_id: str, phase: int) -> Path:
    base = data_root / "exports" / run_id
    stem = f"phase{phase}_{dt.datetime.now():%Y%m%d-%H%M%S}"
    out, k = base / stem, 1
    while out.exists():  # two exports within one second
        k += 1
        out = base / f"{stem}_{k}"
    return out


@router.post("/export")
def export_samples(request: Request, run_id: str, body: ExportBody) -> dict:
    if body.phase == 0:
        raise HTTPException(422, "chưa có mẫu phase 0")
    if body.phase not in (1, 2):
        raise HTTPException(422, "phase phải là 1 hoặc 2")
    if body.ids is not None and body.n is not None:
        raise HTTPException(422, "chỉ chọn ids hoặc n, không chọn cả hai")
    if body.ids is not None and not body.ids:
        raise HTTPException(422, "danh sách ids rỗng")
    _, directory, _, records, _ = _dataset(request, run_id, body.phase)
    ordered = list(records.values())
    if body.ids is not None:
        unknown = [i for i in body.ids if i not in records]
        if unknown:
            raise HTTPException(422, f"id không có trong mẫu phase {body.phase}: {unknown}")
        ids = list(dict.fromkeys(body.ids))
    elif body.n is not None:
        if not 1 <= body.n <= len(ordered):
            raise HTTPException(422, f"n phải từ 1 đến {len(ordered)}")
        ids = [r["id"] for r in evenly_spaced(ordered, body.n)]
    else:
        ids = [r["id"] for r in ordered]

    runner = request.app.state.jobs
    try:
        token = runner.claim(run_id, "export")
    except JobBusy as e:
        raise HTTPException(409, str(e)) from None
    out = None
    try:
        out = _out_dir(request.app.state.data_root, run_id, body.phase)
        out.mkdir(parents=True)
        pack_phase1(directory, out, ids)
    except Exception:
        if out is not None:
            shutil.rmtree(out, ignore_errors=True)
        raise
    finally:
        runner.release(token)
    return {"out_dir": str(out), "count": len(ids)}
