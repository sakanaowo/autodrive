"""CoC labeling of one keyframe (autolabeler step 3) and its YAML record in the CoCAgent layout."""

from __future__ import annotations

from pathlib import Path

import yaml

from ..prep.sample import PreparedClip
from ..schema import Tag
from . import prompts as P
from .config import CocConfig
from .keyframes import Keyframe
from .openai_client import Image, ResponsesClient, Usage
from .schemas import CoCOutput, StructuredCoCOutput
from .vlm_input import coc_messages


def usage_record(usage: Usage | None) -> dict | None:
    """Repo MODEL_USAGE_KEYS (prompt/response/reasoning tokens) plus cache and cost."""
    if usage is None:
        return None
    return {"prompt_tokens": usage.input_tokens, "response_tokens": usage.output_tokens,
            "reasoning_tokens": usage.reasoning_tokens, "cached_input_tokens": usage.cached_input_tokens,
            "cost_usd": usage.cost_usd}


def prompt_log(messages: list[dict], frames: list[dict]) -> list[dict]:
    """Messages as CoCAgent saves them: text kept, the image message replaced by frame references."""
    out = []
    for m in messages:
        parts = m["content"]
        if any(isinstance(p, Image) for p in parts):
            info = "\n".join(f"[{f['file']}, index={f['frame_idx']}, ts={f['t_us']}]" for f in frames)
            out.append({"role": m["role"], "m_type": "video",
                        "content": "\n[VIDEO CONTENT PLACEHOLDER INFO]\n" + info + "\n"})
        else:
            out.append({"role": m["role"], "m_type": "text", "content": "".join(parts)})
    return out


def label_keyframe(client: ResponsesClient, clip: PreparedClip, kf: Keyframe, meta_tags: list[Tag],
                   cfg: CocConfig) -> dict:
    """One CoC call. API errors (incomplete, refusal, parse) propagate: nothing is written for them."""
    messages, frames = coc_messages(clip, kf, meta_tags, cfg)
    r = client.parse(messages, StructuredCoCOutput if cfg.structured else CoCOutput)
    return {
        "event_start_frame": int(round(kf.t_us / 100_000)),
        "event_start_timestamp": int(kf.t_us),
        "coc_prompt_version": P.coc_prompt(cfg.structured).PROMPT_VERSION,
        "final_content": r.parsed.model_dump(),
        "prompt": prompt_log(messages, frames),
        "model_usage": usage_record(r.usage),
        "extra": {
            "model": r.model,
            "requested_model": client.model,
            "reasoning_effort": client.reasoning_effort,
            "max_output_tokens": client.max_output_tokens,
            "response_id": r.response_id,
            "seconds": round(r.seconds, 1),
            "keyframe_sources": kf.sources,
            "clamped_from_us": kf.clamped_from_us,
            "feed_lateral_meta_action": cfg.feed_lateral_meta_action,
            "camera": cfg.camera,
            "frames": frames,
        },
    }


def label_path(out_dir: str | Path, clip_id: str, t_us: int) -> Path:
    return Path(out_dir) / clip_id / f"cot_{int(t_us)}.yaml"


def write_label(record: dict, out_dir: str | Path, clip_id: str) -> Path:
    """`<out>/<clip_id>/cot_<event_start_timestamp>.yaml`, dumped like the repo's save_yaml."""
    path = label_path(out_dir, clip_id, record["event_start_timestamp"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(record, f, default_flow_style=False, indent=4, sort_keys=False, allow_unicode=True)
    return path
