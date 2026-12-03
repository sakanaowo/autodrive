"""FastAPI app factory: routers are `APIRouter`s included here; the built React app is mounted when present."""

from __future__ import annotations

import re
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from . import clips, coc, export, fs, jobs, labels, media, pipeline, runs, samples, video
from .native_dialog import run_native_dialog


def create_app(data_root: Path, static_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="tagdrive web")
    # the server is local only: a request with another Host (DNS rebinding) is refused
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.state.data_root = Path(data_root)
    app.state.fs_home = Path.home()
    app.state.picked_paths = set()
    app.state.native_dialog_lock = Lock()
    app.state.native_dialog_runner = run_native_dialog
    app.state.jobs = jobs.JobRunner(app.state.data_root)
    app.include_router(runs.router)
    app.include_router(media.router)
    app.include_router(video.router)
    app.include_router(samples.router)
    app.include_router(coc.router)
    app.include_router(clips.router)
    app.include_router(fs.router)
    app.include_router(labels.router)
    app.include_router(jobs.router)
    app.include_router(export.router)
    app.include_router(pipeline.router)
    if static_dir is not None and (Path(static_dir) / "index.html").is_file():
        _add_spa(app, Path(static_dir).resolve())
    return app


def _add_spa(app: FastAPI, static: Path) -> None:
    """Serve the built app: a real file under `static` as is, any other non-API path as index.html."""

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404)
        target = (static / path).resolve()
        if path and target.is_relative_to(static) and target.is_file():
            headers = {}
            if target == static / "index.html":
                headers["Cache-Control"] = "no-cache"
            elif target.is_relative_to(static / "assets") and re.search(r"-[A-Za-z0-9_-]{8}\.[^.]+$", target.name):
                headers["Cache-Control"] = "public, max-age=31536000, immutable"
            return FileResponse(target, headers=headers)
        if path.startswith("assets/") or Path(path).suffix:
            raise HTTPException(404)  # a missing asset must not turn into index.html
        return FileResponse(static / "index.html", headers={"Cache-Control": "no-cache"})
