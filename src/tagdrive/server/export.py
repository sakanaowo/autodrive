"""Export self-contained training-sample packs under `<data_root>/exports/`."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from tagdrive.pipeline.exports import ExportEntry, ExportScope, export_history
from tagdrive.train.export import evenly_spaced, pack_phase1, preview_pack

from .jobs import JobBusy
from .paths import get_run
from .samples import _dataset

router = APIRouter(prefix="/api/runs/{run_id}")


class ExportBody(BaseModel):
    phase: int
    ids: list[str] | None = None
    n: int | None = None


class PickPreview(BaseModel):
    phase: int
    ids: list[str]


def _out_dir(base: Path, phase: int, created: dt.datetime) -> Path:
    stem = f"phase{phase}_{created:%Y%m%d-%H%M%S}"
    out, k = base / stem, 1
    while out.exists():  # two exports within one second
        k += 1
        out = base / f"{stem}_{k}"
    return out


def _validate(body: ExportBody) -> None:
    if body.phase == 0:
        raise HTTPException(422, "chưa có mẫu phase 0")
    if body.phase not in (1, 2):
        raise HTTPException(422, "phase phải là 1 hoặc 2")
    if body.ids is not None and body.n is not None:
        raise HTTPException(422, "chỉ chọn ids hoặc n, không chọn cả hai")
    if body.ids is not None and not body.ids:
        raise HTTPException(422, "danh sách ids rỗng")


def _selection(body: ExportBody, records: dict[str, dict]) -> tuple[list[dict], ExportScope, int | None]:
    if body.ids is not None:
        unknown = [i for i in body.ids if i not in records]
        if unknown:
            raise HTTPException(422, f"id không có trong mẫu phase {body.phase}: {unknown}")
        return [records[i] for i in dict.fromkeys(body.ids)], "pick", len(body.ids)
    ordered = list(records.values())
    if body.n is not None:
        if not 1 <= body.n <= len(ordered):
            raise HTTPException(422, f"n phải từ 1 đến {len(ordered)}")
        return evenly_spaced(ordered, body.n), "even", body.n
    return ordered, "all", None


@router.get("/exports")
def list_exports(request: Request, run_id: str, phase: int = Query(ge=1, le=2)) -> list[ExportEntry]:
    return export_history(get_run(request, run_id), phase, include_size=True)


def _preview(request: Request, run_id: str, body: ExportBody) -> dict:
    _validate(body)
    _, directory, meta, records, _ = _dataset(request, run_id, body.phase)
    picked, _, _ = _selection(body, records)
    return preview_pack(directory, meta, picked)


@router.get("/exports/preview")
def preview_export(request: Request, run_id: str, scope: Literal["all", "even"],
                   phase: int = Query(ge=1, le=2), n: int | None = None) -> dict:
    if (scope == "even") != (n is not None):
        raise HTTPException(422, "chỉ nhập n khi chọn rải đều")
    return _preview(request, run_id, ExportBody(phase=phase, n=n))


@router.post("/exports/preview")
def preview_picked_export(request: Request, run_id: str, body: PickPreview) -> dict:
    return _preview(request, run_id, ExportBody(phase=body.phase, ids=body.ids))


@router.post("/export")
def export_samples(request: Request, run_id: str, body: ExportBody) -> dict:
    _validate(body)
    run = get_run(request, run_id)
    runner = request.app.state.jobs
    try:
        token = runner.claim(run_id, "export")
    except JobBusy as e:
        raise HTTPException(409, str(e)) from None
    try:
        _, directory, _, records, _ = _dataset(request, run_id, body.phase)
        picked, scope, n_requested = _selection(body, records)
        created = dt.datetime.now().astimezone()
        base = run.data_root.resolve() / "exports" / run_id
        base.mkdir(parents=True, exist_ok=True)
        out = _out_dir(base, body.phase, created)
        # Publish only after all files and export metadata have been written.
        staging = base / f".export_{uuid4().hex}"
        staging.mkdir()
        try:
            pack_phase1(directory, staging, [record["id"] for record in picked])
            (staging / "export.json").write_text(json.dumps({
                "phase": body.phase, "scope": scope, "n_requested": n_requested,
                "samples": len(picked), "created": created.isoformat(),
            }) + "\n", encoding="utf-8")
            staging.rename(out)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    finally:
        runner.release(token)
    return {"out_dir": str(out), "count": len(picked)}
