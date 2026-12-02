"""CoC labels of a run (P2.2, P2.3) with their human review (P2.4): list for the views, save one review entry."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from tagdrive.fileio import archive_copy
from tagdrive.coc.config import CocConfig
from tagdrive.coc.review import ReviewChanged, labels_of, load_review, review_values, save_review_entry
from tagdrive.coc.validate import STAGES
from tagdrive.coc.vlm_input import FrameGap, meta_action_text, select_frames
from tagdrive.pipeline.phase2 import refresh_review_note
from tagdrive.pipeline.preprocess import CONFIGS
from tagdrive.prep.sample import PreparedClip
from tagdrive.schema import read_jsonl

from .jobs import JobBusy
from .media import FRONT
from .paths import get_run

router = APIRouter(prefix="/api/runs/{run_id}")
_REVIEW_LOCK = threading.Lock()  # save + note refresh stay one unit even if job claims are ever re-entrant


class ReviewValues(BaseModel):
    verdict: str | None = None
    note: str = ""
    corrected_coc: str = ""
    reviewer: str | None = None


class ReviewBody(ReviewValues):
    clip_id: str
    t_us: int
    base_review: ReviewValues | None = None


def _stage_rows(run, stage: int) -> dict[str, dict]:
    path = run.step_dir("P2.3") / f"{STAGES[stage]['output']}.json"
    if not path.is_file():
        return {}
    return {r["row_key"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


@router.get("/coc")
def coc_list(request: Request, run_id: str) -> list[dict]:
    run = get_run(request, run_id)
    labels_dir = run.step_dir("P2.2")
    if not labels_dir.is_dir():
        raise HTTPException(404, "P2.2 has not run")
    cfg = CocConfig.from_yaml(CONFIGS / "coc.yaml")
    review = load_review(run.step_dir("P2.4") / "review.yaml")
    stages = {s: _stage_rows(run, s) for s in STAGES}
    clips: dict[str, tuple] = {}
    out = []
    for clip_id, t_us, sentence, structured in labels_of(labels_dir):
        if clip_id not in run.clips:
            continue
        if clip_id not in clips:
            t1 = run.step_dir("T1", clip_id)
            tags_path = run.step_dir("T2", clip_id) / "tags.jsonl"
            if not (t1 / "meta.json").is_file():
                clips[clip_id] = (None, [], 0)
            else:
                pc = PreparedClip(t1)
                clips[clip_id] = (pc, read_jsonl(tags_path) if tags_path.is_file() else [],
                                  pc.frame_t[FRONT if FRONT in pc.frame_t else pc.cameras[0]][0])
        pc, tags, origin = clips[clip_id]
        frames, meta_text = [], ""
        if pc is not None:
            try:
                idx, ft, _ = select_frames(pc, cfg, t_us)
                frames = [{"idx": int(i), "t_s": round(float((t - origin) / 1e6), 3)} for i, t in zip(idx, ft)]
            except FrameGap:
                pass
            meta_text = meta_action_text(tags, t_us * 1e-6, cfg.rel_s(), cfg.feed_lateral_meta_action).strip()
        scores, explanations = {}, {}
        for s, rows in stages.items():
            row = rows.get(f"{clip_id}_{t_us}") or {}
            ev = row.get("evaluation") or {}
            scores[f"stage{s}"] = {k: v for k, v in ev.items() if k != "explanation"}
            explanations[f"stage{s}"] = ev.get("explanation")
        item = {"clip_id": clip_id, "t_us": t_us, "t_s": t_us / 1e6, "sentence": sentence, "frames": frames,
                "meta_action_text": meta_text, "scores": scores, "explanations": explanations,
                "review": review_values(review, clip_id, t_us)}
        if structured is not None:
            item["structured"] = structured
        out.append(item)
    return out


@router.put("/review")
def review_save(request: Request, run_id: str, body: ReviewBody) -> dict:
    run = get_run(request, run_id)
    review_dir = run.step_dir("P2.4")
    if not review_dir.is_dir():
        raise HTTPException(404, "P2.4 has not run")
    if body.clip_id not in run.clips:
        raise HTTPException(422, f"clip {body.clip_id} is not in this run")
    runner = request.app.state.jobs
    try:
        token = runner.claim(run_id, "review")
    except JobBusy:
        raise HTTPException(409, "đang có một việc chạy, lưu sau khi nó xong") from None
    try:
        with _REVIEW_LOCK:
            path = review_dir / "review.yaml"
            base = body.base_review.model_dump() if body.base_review is not None else None
            try:
                load_review(path)  # an unreadable file is refused before any copy or write
                backup = archive_copy(path, "review")
                try:
                    entry = save_review_entry(path, run.step_dir("P2.2"), body.clip_id, body.t_us,
                                              body.verdict, body.note, body.corrected_coc, body.reviewer,
                                              expected_review=base)
                except BaseException:
                    if backup is not None:
                        backup.unlink(missing_ok=True)  # nothing was written: drop the copy made a moment ago
                    raise
            except ReviewChanged as e:
                raise HTTPException(409, {"code": "review_changed", "review": e.current}) from None
            except (ValueError, KeyError) as e:
                raise HTTPException(422, str(e.args[0]) if e.args else str(e)) from None
            refresh_review_note(run)
            if base is not None:
                return {**entry, "review": review_values(load_review(path), body.clip_id, body.t_us)}
    finally:
        runner.release(token)
    return entry
