"""Directory browsing and selection inside the configured local roots."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .clips import quick_clip_issues
from .paths import allowed_directory, allowed_export_directory, fs_roots, get_run

router = APIRouter(prefix="/api/fs")


def default_export_parent(request: Request, run_id: str) -> Path:
    return fs_roots(request)[0] / "exports" / run_id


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
