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
