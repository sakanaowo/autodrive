"""CoC label validation (scripts/coc_validation_stage): 3 VLM checks on the keyframe's front frames.

Stage 1: first 2 s (4 frames), visual evidence. Stage 2: last 6 s (12 frames), behavior.
Stage 3: full 8 s (16 frames), causal consistency. The repo cuts mp4 segments and samples them at 2 fps;
here the same 2 Hz JPG frames as the CoC call are reused. One user message: prompt text, then images.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..prep.sample import PreparedClip
from . import prompts as P
from .config import CocConfig
from .label import usage_record
from .openai_client import CallError, Image, IncompleteResponse, ParseError, ResponsesClient
from .schemas import STAGE_SCHEMAS, check_scores

STAGES = {
    1: {"output": P.stage1_evidence.OUTPUT_NAME, "segment": "2s_history"},
    2: {"output": P.stage2_behavior.OUTPUT_NAME, "segment": "6s_future"},
    3: {"output": P.stage3_causal.OUTPUT_NAME, "segment": "8s_full"},
}
BACKEND = "openai_responses"


def stage_frames(frames: list[dict], stage: int, cfg: CocConfig) -> list[dict]:
    """Frames of the 8 s CoC window that fall in the stage's segment."""
    mod = P.STAGES[stage]
    lo = -cfg.history_s + mod.START_OFFSET_S
    hi = lo + mod.DURATION_S
    return [f for f, r in zip(frames, cfg.rel_s()) if lo - 1e-6 <= r < hi - 1e-6]


def _base(stage: int, clip_id: str, t_us: int, coc: str, yaml_path: str) -> dict:
    return {
        "stage": stage, "row_key": f"{clip_id}_{t_us}", "clip_id": clip_id, "event_timestamp": t_us,
        "video_segment": STAGES[stage]["segment"], "coc_label": coc, "label_class_identifier": "",
        "yaml_path": yaml_path, "evaluator_model_name": None, "evaluator_backend": BACKEND, "ok": False,
        "error": None, "model_response_raw": None, "evaluation": None, "parse_error": None,
        "finish_reason": None, "response_id": None, "usage": None, "frame_times_us": [],
    }


def validate_stage(client: ResponsesClient, clip: PreparedClip, stage: int, clip_id: str, t_us: int, coc: str,
                   yaml_path: str, frames: list[dict], cfg: CocConfig) -> dict:
    rec = _base(stage, clip_id, t_us, coc, yaml_path)
    rec["evaluator_model_name"] = client.model
    sel = stage_frames(frames, stage, cfg)
    rec["frame_times_us"] = [f["t_us"] for f in sel]
    text = P.STAGES[stage].build_prompt(clip_id, t_us, coc)
    images = [Image((clip.source / f["file"]).read_bytes(), detail=cfg.image_detail) for f in sel]
    try:
        r = client.parse([{"role": "user", "content": [text, *images]}], STAGE_SCHEMAS[stage])
    except ParseError as e:
        rec.update(parse_error=f"parse_error:{e}", model_response_raw=e.text, usage=usage_record(e.usage),
                   response_id=e.response_id)
        return rec
    except CallError as e:
        rec.update(error=f"api_error:{type(e).__name__}:{e}", usage=usage_record(e.usage), response_id=e.response_id)
        if isinstance(e, IncompleteResponse):
            rec["finish_reason"] = e.reason
        return rec
    rec.update(model_response_raw=r.text, usage=usage_record(r.usage), response_id=r.response_id,
               finish_reason="completed")
    err = check_scores(r.parsed)
    if err:
        rec["parse_error"] = err
    else:
        rec.update(evaluation=r.parsed.model_dump(), ok=True)
    return rec


def validate_keyframe(client: ResponsesClient, clip: PreparedClip, clip_id: str, t_us: int, coc: str,
                      yaml_path: str, frames: list[dict], cfg: CocConfig, stages=(1, 2, 3)) -> list[dict]:
    """One record per stage; an error in one stage does not stop the others."""
    return [validate_stage(client, clip, s, clip_id, t_us, coc, yaml_path, frames, cfg) for s in stages]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def finalize_json(jsonl_path: Path) -> Path:
    """`.json` array from the `.jsonl`, one row per row_key (the last one), first-seen order (repo behavior)."""
    rows: dict[str, dict] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["row_key"]] = row
    out = jsonl_path.with_suffix(".json")
    out.write_text(json.dumps(list(rows.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
