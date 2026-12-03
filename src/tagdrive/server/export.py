"""Publish complete sample exports and record them in the local history."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from tagdrive.pipeline.exports import (ExportEntry, export_history, export_metadata, index_export, next_export_path,
                                       preview_export_pack)
from tagdrive.pipeline.sample_validation import ExportBlock, phase1_export_block
from tagdrive.train.export import MissingSourceImages, pack_phase1

from .fs import default_export_parent
from .jobs import JobBusy
from .paths import allowed_export_directory, get_run
from .samples import _dataset

router = APIRouter(prefix="/api/runs/{run_id}")


class ExportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: int = Field(ge=1, le=2)
    out_parent: str | None = None


def _parent(request: Request, run_id: str, selected: str | None) -> Path:
    default = default_export_parent(request, run_id)
    path = Path(selected) if selected else default
    return allowed_export_directory(request, path, allow_missing=path == default, allow_picked=True)


def _block_message(block: ExportBlock, language: str) -> str:
    code = block["code"]
    count = block.get("count", 0)
    if language.partition(",")[0].lower().startswith("en"):
        if code == "phase1_validation_required":
            return "Export is blocked because Sample inspection has not run."
        if code == "phase1_validation_stale":
            return "The Sample inspection result is out of date. Run the inspection again before exporting."
        errors = "structural error" if count == 1 else "structural errors"
        return f"Export is blocked because Sample inspection found {count} {errors}."
    if code == "phase1_validation_required":
        return "Chưa xuất được vì Kiểm tra mẫu đầu vào chưa chạy."
    if code == "phase1_validation_stale":
        return "Chưa xuất được vì kết quả Kiểm tra mẫu đầu vào đã cũ. Hãy chạy lại bước kiểm tra."
    return f"Chưa xuất được vì Kiểm tra mẫu đầu vào báo {count} mẫu lỗi cấu trúc."


@router.get("/exports")
def list_exports(request: Request, run_id: str, phase: int = Query(ge=1, le=2)) -> list[ExportEntry]:
    return export_history(get_run(request, run_id), phase, include_size=True)


@router.get("/exports/preview")
def preview_export(request: Request, run_id: str, body: Annotated[ExportBody, Query()]) -> dict:
    _, directory, meta, records, _ = _dataset(request, run_id, body.phase)
    base = _parent(request, run_id, body.out_parent)
    try:
        preview = preview_export_pack(directory, base, body.phase, meta, list(records.values()))
        return {**preview, "out_parent": str(base)}
    except MissingSourceImages as error:
        raise HTTPException(422, {"code": "missing_source_images", "count": error.count}) from None
    except FileNotFoundError:
        raise HTTPException(422, {"code": "missing_export_file"}) from None


@router.post("/export")
def export_samples(request: Request, run_id: str, body: ExportBody) -> dict:
    run = get_run(request, run_id)
    runner = request.app.state.jobs
    try:
        token = runner.claim(run_id, "export")
    except JobBusy as error:
        raise HTTPException(409, str(error)) from None
    try:
        base = _parent(request, run_id, body.out_parent)
        if body.phase == 1 and (block := phase1_export_block(run)):
            raise HTTPException(409, {**block, "message": _block_message(block, request.headers.get("accept-language", ""))})
        _, directory, _, records, _ = _dataset(request, run_id, body.phase)
        if not records:
            raise HTTPException(422, {"code": "no_samples"})
        created = dt.datetime.now().astimezone()
        out = next_export_path(run, body.phase, base, created)
        staging = base / f".export_{uuid4().hex}"
        base.mkdir(parents=True, exist_ok=True)
        staging.mkdir()
        try:
            pack_phase1(directory, staging, list(records))
            metadata = export_metadata(body.phase, len(records), created)
            (staging / "export.json").write_text(metadata, encoding="utf-8")
            staging.rename(out)
            try:
                index_export(run, body.phase, out, created, len(records))
            except BaseException:
                shutil.rmtree(out, ignore_errors=True)
                raise
        except FileNotFoundError:
            raise HTTPException(422, {"code": "missing_export_file"}) from None
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    except (OSError, ValueError):
        raise HTTPException(422, {"code": "export_failed"}) from None
    finally:
        runner.release(token)
    return {"out_dir": str(out), "count": len(records)}
