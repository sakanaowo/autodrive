"""FastAPI app of the local UI. Loopback only: foreign Host headers and cross-origin writes are refused."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import data, fields, raw, results, samples
from .catalog import MAX_LIMIT, BadRequest, Catalog, DataError, NotFound
from .config import LOOPBACK, UiConfig
from .graph import graph_dict
from .how import fill_params
from .images import frame_jpeg
from .jobs import Jobs, rebuild_run
from .review import save_review
from .stats import node_stats

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class ReviewBody(BaseModel):
    verdict: str | None = None
    note: str = ""
    corrected_coc: str = ""


def create_app(cfg: UiConfig, web_dist: Path = WEB_DIST) -> FastAPI:
    app = FastAPI(title="tagdrive UI", docs_url="/api/docs", openapi_url="/api/openapi.json")
    cat = Catalog(cfg)
    jobs = Jobs()
    app.state.catalog, app.state.jobs = cat, jobs

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=sorted(LOOPBACK | {"[::1]"}))

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in SAFE_METHODS and origin and urlsplit(origin).hostname not in LOOPBACK:
            return JSONResponse({"detail": "cross-origin write refused"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(NotFound)
    async def _404(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(BadRequest)
    async def _400(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(DataError)
    async def _409(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    limit_q = Query(50, ge=1, le=MAX_LIMIT)

    @app.get("/api/clips")
    def clips(limit: int = limit_q, offset: int = 0):
        return cat.clips(limit, offset)

    @app.get("/api/runs")
    def runs(limit: int = limit_q, offset: int = 0):
        return cat.runs(limit, offset)

    @app.get("/api/graph")
    def graph(clip: str | None = None, run: str | None = None):
        g = graph_dict()
        if clip:
            g["stats"] = node_stats(cat, clip, run)
        return fill_params(g, cat, clip, run)

    @app.get("/api/clips/{clip}/timeline")
    def timeline(clip: str, run: str | None = None):
        return data.timeline(cat, clip, run)

    @app.get("/api/clips/{clip}/tracks")
    def tracks(clip: str):
        return data.tracks(cat, clip)

    @app.get("/api/clips/{clip}/frames/{camera}/{idx}")
    def frame(clip: str, camera: str, idx: int, w: int | None = None):
        return Response(frame_jpeg(cat, clip, camera, idx, w), media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/clips/{clip}/fields")
    def clip_fields(clip: str, t: float):
        return fields.fields(cat, clip, t)

    @app.get("/api/clips/{clip}/cameras")
    def cameras(clip: str):
        return raw.cameras(cat, clip)

    @app.get("/api/clips/{clip}/raw/sensors")
    def raw_sensors(clip: str):
        return raw.sensors(cat, clip)

    @app.get("/api/clips/{clip}/raw/nav")
    def raw_nav(clip: str):
        return raw.nav_path(cat, clip)

    @app.get("/api/clips/{clip}/raw/lidar")
    def raw_lidar(clip: str, t: float, max_points: int = Query(30_000, ge=100, le=200_000)):
        return raw.lidar(cat, clip, t, max_points)

    @app.get("/api/clips/{clip}/sample_b")
    def sample_b(clip: str, t0_us: int):
        return samples.sample_b(cat, clip, t0_us)

    @app.get("/api/clips/{clip}/t0s")
    def t0s(clip: str):
        return samples.t0s(cat, clip)

    @app.get("/api/clips/{clip}/dry-run")
    def dry_run(clip: str):
        return data.dry_run(cat, clip)

    @app.get("/api/runs/{run}/{clip}/keyframes")
    def keyframes(run: str, clip: str, limit: int = Query(MAX_LIMIT, ge=1, le=MAX_LIMIT), offset: int = 0):
        return cat.keyframes(run, clip, limit, offset)

    @app.get("/api/runs/{run}/{clip}/keyframes/{t_us}")
    def keyframe(run: str, clip: str, t_us: int):
        return data.keyframe_detail(cat, run, clip, t_us)

    @app.put("/api/runs/{run}/review/{clip}/{t_us}")
    def review(run: str, clip: str, t_us: int, body: ReviewBody):
        return save_review(cat, run, clip, t_us, body.verdict, body.note, body.corrected_coc)

    @app.get("/api/runs/{run}/labels")
    def run_labels(run: str, clip: str | None = None):
        return results.labels(cat, run, clip)

    @app.get("/api/runs/{run}/summary")
    def run_summary(run: str):
        return results.summary(cat, run)

    @app.get("/api/runs/{run}/{clip}/samples/{t_us}")
    def run_sample_c(run: str, clip: str, t_us: int):
        return results.sample_c(cat, run, clip, t_us)

    @app.post("/api/runs/{run}/rebuild")
    def rebuild(run: str):
        cat.run_dir(run)  # 404 before queueing
        return {"job_id": jobs.submit("rebuild", rebuild_run, cat, run)}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        return jobs.get(job_id)

    @app.get("/api/notes")
    def note(path: str):
        return {"path": path, "text": data.note(cfg, path)}

    @app.get("/api/vault-file")
    def vault_file(name: str):
        return FileResponse(data.vault_file(cfg, name))

    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")
    return app
