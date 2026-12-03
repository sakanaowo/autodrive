"""Path safety and run lookup shared by every router."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, Request

from tagdrive.pipeline import Run
from tagdrive.pipeline.run import parse_run_id


def safe_join(base: Path, rel: str) -> Path:
    """`base / rel` resolved (symlinks followed); 404 when it is absolute or lands outside `base`."""
    root = base.resolve()
    if Path(rel).is_absolute():
        raise HTTPException(404)
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise HTTPException(404)
    return target


def get_run(request: Request, run_id: str) -> Run:
    """The existing run `run_id` under the app's data root, else 404."""
    try:
        parse_run_id(run_id)
    except ValueError:
        raise HTTPException(404, "run not found") from None
    run = Run(request.app.state.data_root, run_id)
    if not run.yaml_path.is_file():
        raise HTTPException(404, "run not found")
    return run


def fs_roots(request: Request) -> tuple[Path, Path]:
    return request.app.state.data_root.resolve(), request.app.state.fs_home.resolve()


def allowed_directory(request: Request, path: str | Path, *, allow_missing: bool = False,
                      allow_picked: bool = False) -> Path:
    target = Path(path)
    if not target.is_absolute():
        raise HTTPException(422, {"code": "invalid_directory"})
    try:
        target = target.resolve()
        in_roots = any(target.is_relative_to(root) for root in fs_roots(request))
        if not (in_roots or (allow_picked and target in request.app.state.picked_paths)):
            raise HTTPException(403, {"code": "directory_outside_roots"})
        if target.is_dir() or (in_roots and allow_missing and not target.exists()):
            return target
    except PermissionError:
        raise HTTPException(403, {"code": "directory_unreadable"}) from None
    except (OSError, ValueError, RuntimeError):
        pass
    raise HTTPException(422, {"code": "invalid_directory"})


def allowed_export_directory(request: Request, path: Path, *, allow_missing: bool = False,
                             allow_picked: bool = False) -> Path:
    target = allowed_directory(request, path, allow_missing=allow_missing, allow_picked=allow_picked)
    data, _ = fs_roots(request)
    for reserved in (data / "raw", data / "pipeline"):
        try:
            resolved = reserved.resolve()
        except (OSError, RuntimeError):
            resolved = reserved
        if path.is_relative_to(reserved) or target.is_relative_to(reserved) or target.is_relative_to(resolved):
            raise HTTPException(403, {"code": "export_destination_reserved"})
    return target
