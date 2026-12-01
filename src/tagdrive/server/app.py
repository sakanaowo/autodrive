"""FastAPI app factory: routers are `APIRouter`s included here; the built React app is mounted when present."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from . import media, runs


def create_app(data_root: Path, static_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="tagdrive web")
    app.state.data_root = Path(data_root)
    app.include_router(runs.router)
    app.include_router(media.router)
    if static_dir is not None and Path(static_dir).is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    return app
