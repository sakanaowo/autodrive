"""Read-only API over pipeline runs: list, steps and their status, files, file download."""

from __future__ import annotations

import datetime as dt
import logging
import os
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from tagdrive.pipeline import Run
from tagdrive.pipeline.graph import DATA_NODES, TRAINING
from tagdrive.pipeline.report import node_status, step_report
from tagdrive.pipeline.run import parse_run_id
from tagdrive.pipeline.sample_validation import phase1_export_block
from tagdrive.pipeline.steps import BLOCKS, MODES, STEPS, step

from .jobs import list_jobs
from .paths import get_run, safe_join

WEB_HIDDEN = TRAINING
KINDS = {
    "image": (".png", ".jpg", ".jpeg"),
    "video": (".mp4", ".webm"),
    "json": (".json", ".jsonl"),
    "yaml": (".yaml", ".yml"),
    "text": (".txt", ".md", ".csv"),
}

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/runs")


def file_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    return next((k for k, exts in KINDS.items() if suffix in exts), "other")


def step_status(run: Run, step_id: str) -> dict:
    e = (run.record.get("steps") or {}).get(step_id) or {}
    return {k: e.get(k) for k in ("how", "date", "source", "note")}


@router.get("")
def list_runs(request: Request) -> list[dict]:
    rows = []
    for yaml_path in (request.app.state.data_root / "pipeline").glob("*/run.yaml"):
        try:
            parse_run_id(yaml_path.parent.name)
        except ValueError:
            continue
        try:
            rec = Run(request.app.state.data_root, yaml_path.parent.name).record
            rows.append({"run_id": rec["run_id"], "mode": rec["mode"], "clips": rec["clips"],
                         "created": rec.get("created")})
        except Exception as e:  # one broken run.yaml must not hide the other runs
            log.warning("skipping run %s: %s", yaml_path.parent.name, e)
    return sorted(rows, key=lambda r: r["created"] or "", reverse=True)


@router.get("/{run_id}")
def run_detail(request: Request, run_id: str) -> dict:
    run = get_run(request, run_id)
    rec = run.record
    steps = [{
        "id": s.id, "block": s.block, "block_title": BLOCKS[s.block], "title": s.title, "does": s.does,
        "inputs": list(s.inputs), "outputs": list(s.outputs), "cost": s.cost, "human": list(s.human),
        "per_clip": s.per_clip, "home": s.home, "status": step_status(run, s.id),
    } for s in STEPS if s.id not in WEB_HIDDEN]
    return {"run_id": run_id, "mode": rec["mode"], "clips": rec["clips"], "steps": steps,
            "has_api_key": bool(os.environ.get("OPENAI_API_KEY"))}


@router.get("/{run_id}/report")
def run_report(request: Request, run_id: str) -> dict:
    run = get_run(request, run_id)
    try:
        rec = run.record
    except (yaml.YAMLError, OSError, ValueError, TypeError, AttributeError) as exc:
        log.warning("Cannot read run record for %s: %s", run_id, exc)
        rec = {}
    if not isinstance(rec, dict):
        rec = {}

    mode = rec.get("mode")
    if mode not in MODES:
        mode = run.mode
    clips = rec.get("clips")  # Run.clips derives from this same record.
    clips = [clip for clip in clips if isinstance(clip, str)] if isinstance(clips, list) else []
    steps = rec.get("steps")
    jobs = list_jobs(run.path)
    nodes = {}
    for node_id in DATA_NODES:
        report = step_report(run, node_id, clips=clips)
        status = node_status(run, node_id, jobs, steps, clips=clips, report=report)
        nodes[node_id] = {
            "status": status,
            "failed_checks": sum(not check["passed"] for check in report["checks"]),
            **report,
        }
        if node_id not in ("raw", "E1", "E2"):
            entry = steps.get(node_id) if isinstance(steps, dict) else None
            recorded = isinstance(entry, dict) and entry.get("how") in ("run", "reuse")
            if node_id in ("P2.2", "P2.3") and recorded and entry["how"] == "reuse":
                try:
                    nodes[node_id]["original_call_date"] = dt.date.fromisoformat(entry["date"]).isoformat()
                except (KeyError, TypeError, ValueError):
                    pass
            output_clips = clips if step(node_id).per_clip else [None]
            try:
                nodes[node_id]["has_output"] = recorded or any(
                    run.step_output_entries(node_id, clip) for clip in output_clips
                )
            except OSError as exc:
                log.warning("Cannot list output for %s in %s: %s", node_id, run_id, exc)
    if nodes["P2.3"]["status"] not in ("run", "reuse") and not (run.step_dir("P2.4") / "review.yaml").is_file():
        nodes["P2.4"]["blocked_reason"] = "phase2_validation_required"
    if block := phase1_export_block(run, steps if isinstance(steps, dict) else {}):
        nodes["E1"]["blocked_reason"] = block["code"]
        if "count" in block:
            nodes["E1"]["blocked_count"] = block["count"]
    return {"run_id": run_id, "mode": mode, "clips": clips, "nodes": nodes}


@router.get("/{run_id}/steps/{step_id}/files")
def step_files(request: Request, run_id: str, step_id: str, clip: str | None = Query(None)) -> list[dict]:
    run = get_run(request, run_id)
    if step_id in WEB_HIDDEN:
        raise HTTPException(404, "step not found")
    try:
        s = step(step_id)
    except KeyError:
        raise HTTPException(404, "step not found") from None
    if s.per_clip and clip is None:
        raise HTTPException(422, "clip is required for a per-clip step")
    if s.per_clip and clip not in run.clips:
        raise HTTPException(404, "clip not found")
    base = run.step_dir(step_id, clip if s.per_clip else None)
    if not base.is_dir():
        return []
    files = [p for p in base.rglob("*")
             if p.is_file() and p.name != "README.md" and ".web" not in p.relative_to(base).parts]
    rank: dict[Path, int] = {}
    for i, pat in enumerate(s.view):
        for p in base.glob(pat):
            rank.setdefault(p, i)
    files.sort(key=lambda p: (rank.get(p, len(s.view)), str(p)))
    return [{"path": p.relative_to(run.path).as_posix(), "kind": file_kind(p), "size": p.stat().st_size}
            for p in files]


@router.get("/{run_id}/file/{path:path}")
def run_file(request: Request, run_id: str, path: str) -> FileResponse:
    run = get_run(request, run_id)
    target = safe_join(run.path, path)
    if not target.is_file():
        raise HTTPException(404)
    return FileResponse(target)
