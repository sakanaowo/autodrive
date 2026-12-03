"""Native directory selection and directory browsing inside the configured local roots."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .clips import quick_clip_issues
from .native_dialog import NativeDialogUnavailable
from .paths import allowed_directory, allowed_export_directory, fs_roots, get_run

router = APIRouter(prefix="/api/fs")
_PICK_TITLES = {
    "vi": {"clip": "Chọn thư mục clip", "export": "Chọn thư mục xuất"},
    "en": {"clip": "Choose clip folder", "export": "Choose export folder"},
}
_PICK_BUSY = {"vi": "Hộp chọn thư mục đang mở", "en": "The folder picker is already open"}


def default_export_parent(request: Request, run_id: str) -> Path:
    return fs_roots(request)[0] / "exports" / run_id


class PickDirectory(BaseModel):
    purpose: Literal["clip", "export"]
    start: str | None = None
    run: str | None = None
    lang: Literal["vi", "en"] = "vi"


def _pick_start(request: Request, body: PickDirectory) -> Path:
    data, _ = fs_roots(request)
    if body.purpose == "clip":
        start = data / "raw"
    else:
        if body.run is not None:
            get_run(request, body.run)
        start = Path(body.start) if body.start else (
            default_export_parent(request, body.run) if body.run else data / "exports"
        )
    if not start.is_absolute():
        raise HTTPException(422, {"code": "invalid_directory"})
    try:
        start = start.resolve()
        for folder in (start, *start.parents):
            if folder.is_dir():
                return folder
    except (OSError, ValueError, RuntimeError):
        pass
    raise HTTPException(422, {"code": "invalid_directory"})


def _pick_directory(request: Request, body: PickDirectory) -> str | None:
    state = request.app.state
    lock = state.native_dialog_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(409, _PICK_BUSY[body.lang])
    try:
        start = _pick_start(request, body)
        selected = state.native_dialog_runner(_PICK_TITLES[body.lang][body.purpose], start)
        if selected is None:
            return None
        folder = Path(selected)
        if not folder.is_absolute():
            raise NativeDialogUnavailable
        folder = folder.resolve(strict=True)
        if not folder.is_dir():
            raise NativeDialogUnavailable
        state.picked_paths.add(folder)
        return str(folder)
    except (OSError, ValueError, RuntimeError) as error:
        raise NativeDialogUnavailable from error
    finally:
        lock.release()


@router.post("/pick", response_model=dict[str, str | None])
async def pick_directory(request: Request, body: PickDirectory) -> dict[str, str | None] | JSONResponse:
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403)
    try:
        return {"path": await run_in_threadpool(_pick_directory, request, body)}
    except NativeDialogUnavailable:
        return JSONResponse(status_code=501, content={"reason": "native_dialog_unavailable"})


def _new_export_default(request: Request, path: Path) -> bool:
    data, _ = fs_roots(request)
    if path.parent != data / "exports":
        return False
    try:
        get_run(request, path.name)
    except HTTPException:
        return False
    return True


def _clip_kind(path: Path) -> str:
    if re.match(r"^\d{8}(?:_|$)", path.name) or any((path / part).is_dir() for part in ("CAMERA", "OTHERS")):
        return "clip_bad" if quick_clip_issues(path) else "clip_ok"
    return "dir"


@router.get("/dirs")
def list_dirs(request: Request, purpose: Literal["clip", "export"], path: str = "",
              run: str | None = None, root: Literal["home", "data"] | None = None) -> dict:
    data, home = fs_roots(request)
    if purpose == "export":
        if run is not None:
            get_run(request, run)
        default = default_export_parent(request, run) if run else data / "exports"
    else:
        default = data / "raw"
    location = Path(path) if path else home if root == "home" else data if root == "data" else default
    check_directory = allowed_export_directory if purpose == "export" else allowed_directory
    folder = check_directory(request, location, allow_missing=location in (default, data / "exports"))
    boundary = max((item for item in (data, home) if folder.is_relative_to(item)), key=lambda item: len(item.parts))
    ancestors = [folder, *(item for item in folder.parents if item.is_relative_to(boundary))]
    crumbs = [{"name": part.name or part.anchor, "path": str(part)} for part in reversed(ancestors)]
    entries = []
    if folder.is_dir():
        try:
            for child in sorted(folder.iterdir(), key=lambda item: item.name):
                if child.name.startswith("."):
                    continue
                try:
                    resolved = check_directory(request, child)
                    kind = _clip_kind(resolved) if purpose == "clip" else "dir"
                    entries.append({"name": child.name, "path": str(child), "kind": kind})
                except (HTTPException, OSError):
                    continue
        except OSError:
            raise HTTPException(403, {"code": "directory_unreadable"}) from None
    return {"path": str(folder), "parent": str(folder.parent) if folder != boundary else None,
            "crumbs": crumbs, "entries": entries}


class NewDirectory(BaseModel):
    parent: str
    name: str


@router.post("/mkdir", status_code=201)
def mkdir(request: Request, body: NewDirectory) -> dict:
    name = body.name.strip()
    if not name or name.startswith(".") or ".." in name or re.search(r"[/\\\x00-\x1f\x7f]", name):
        raise HTTPException(422, {"code": "unsafe_folder_name"})
    requested = Path(body.parent)
    parent = allowed_directory(request, requested, allow_missing=_new_export_default(request, requested))
    try:
        target = parent / name
        allowed_directory(request, target, allow_missing=True)
        parent.mkdir(parents=True, exist_ok=True)
        target.mkdir()
    except FileExistsError:
        raise HTTPException(409, {"code": "folder_exists"}) from None
    except OSError:
        raise HTTPException(422, {"code": "mkdir_failed"}) from None
    return {"path": str(target)}
