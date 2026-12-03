"""CoC labeling of one prepared clip, as two pipeline steps:

- `label_clip` (P2.2): one CoC label per usable keyframe (from P2.1) -> `<labels_dir>/<clip_id>/cot_<t_us>.yaml`;
- `validate_clip` (P2.3): the 3 validation stages per label -> `<eval_dir>/coc_eval_stage*.jsonl` (+ `.json`).

Re-runs never pay twice: an existing `cot_<ts>.yaml` is reused, a stage with an ok row is skipped. With
`client=None` (offline) nothing is sent: what would need a call is reported as an error instead. Every call (and
every offline miss) is a row of the step's `usage.jsonl`. `estimate_clip` gives the cost of both steps without
calling anything.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..prep.sample import PreparedClip
from . import prompts as P
from .config import CocConfig
from .keyframes import Keyframe
from .label import label_keyframe, label_path, usage_record, write_label
from .openai_client import CallError, ResponsesClient, estimate_input_tokens
from .schemas import coc_sentence
from .validate import STAGES, append_jsonl, finalize_json, validate_stage
from .vlm_input import coc_messages

# rough output tokens per call (reasoning included) for estimates; the real numbers come from usage
EST_OUTPUT_TOKENS = {"coc": 3000, "stage": 1200}
EST_COC_SENTENCE = "Decelerate to yield to the vehicle cutting in from the right lane ahead."
OFFLINE = "offline: needs an API call, skipped"


@dataclass
class RunSummary:
    clip_id: str
    labeled: int = 0
    reused: int = 0
    errors: int = 0
    cost_usd: float = 0.0


def git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _wanted(t_us: int, only_s) -> bool:
    return only_s is None or any(abs(t_us - round(s * 1e6)) < 50_000 for s in only_s)


def _ok_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["row_key"]: r for r in rows if r.get("ok")}


class _UsageLog:
    def __init__(self, path: Path, clip_id: str, model: str, summary: RunSummary):
        self.path, self.clip_id, self.model, self.summary = path, clip_id, model, summary

    def __call__(self, step, t_us, usage=None, response_id=None, seconds=None, error=None):
        u = usage_record(usage) if usage is not None and not isinstance(usage, dict) else usage
        if u and u.get("cost_usd"):
            self.summary.cost_usd += u["cost_usd"]
        append_jsonl(self.path, {"time": dt.datetime.now().isoformat(timespec="seconds"), "clip_id": self.clip_id,
                                 "t_us": t_us, "step": step, "model": self.model, "usage": u,
                                 "response_id": response_id, "seconds": seconds, "error": error})


def estimate_clip(clip: PreparedClip, keyframes: list[Keyframe], meta_tags, cfg: CocConfig) -> list[dict]:
    """Images, tokens and cost of labeling and validating each usable keyframe; no call."""
    out = []
    for kf in (k for k in keyframes if k.ok):
        messages, frames = coc_messages(clip, kf, meta_tags, cfg)
        tokens = estimate_input_tokens(messages)
        per_image = estimate_input_tokens([messages[2]]) // len(frames)
        n_images = len(frames)
        for s in (1, 2, 3):
            n = round(P.STAGES[s].DURATION_S / cfg.step_s)
            text = P.STAGES[s].build_prompt(clip.meta["clip_id"], kf.t_us, EST_COC_SENTENCE)
            tokens += estimate_input_tokens([{"role": "user", "content": [text]}]) + n * per_image
            n_images += n
        n_out = EST_OUTPUT_TOKENS["coc"] + 3 * EST_OUTPUT_TOKENS["stage"]
        price = cfg.price()
        out.append({"t_us": kf.t_us, "images": n_images, "input_tokens": tokens, "output_tokens": n_out,
                    "cost_usd": price.cost(tokens, 0, n_out) if price else None})
    return out


def label_clip(clip: PreparedClip, keyframes: list[Keyframe], meta_tags, client: ResponsesClient | None,
               cfg: CocConfig, labels_dir: Path, *, only_s=None) -> RunSummary:
    """P2.2: a CoC label for each usable keyframe; usage rows in `<labels_dir>/usage.jsonl`."""
    cid = clip.meta["clip_id"]
    summary = RunSummary(cid)
    log = _UsageLog(Path(labels_dir) / "usage.jsonl", cid, cfg.model if client is None else client.model, summary)
    for kf in (k for k in keyframes if k.ok and _wanted(k.t_us, only_s)):
        if label_path(labels_dir, cid, kf.t_us).exists():
            summary.reused += 1
        elif client is None:
            summary.errors += 1
            log("coc", kf.t_us, error=OFFLINE)
        else:
            try:
                record = label_keyframe(client, clip, kf, meta_tags, cfg)
            except CallError as e:
                summary.errors += 1
                log("coc", kf.t_us, e.usage, e.response_id, error=f"{type(e).__name__}: {e}")
                continue
            write_label(record, labels_dir, cid)
            summary.labeled += 1
            log("coc", kf.t_us, record["model_usage"], record["extra"]["response_id"], record["extra"]["seconds"])
    return summary


def validate_clip(clip: PreparedClip, labels_dir: Path, client: ResponsesClient | None, cfg: CocConfig,
                  eval_dir: Path, *, only_s=None) -> RunSummary:
    """P2.3: the 3 validation stages for every label of the clip in `labels_dir`; rows in
    `<eval_dir>/<stage output>.jsonl` (and the `.json` array), usage rows in `<eval_dir>/usage.jsonl`."""
    cid = clip.meta["clip_id"]
    summary = RunSummary(cid)
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    log = _UsageLog(eval_dir / "usage.jsonl", cid, cfg.model if client is None else client.model, summary)
    for ypath in sorted((Path(labels_dir) / cid).glob("cot_*.yaml"), key=lambda p: int(p.stem.split("_")[1])):
        record = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        t_us = int(record["event_start_timestamp"])
        if not _wanted(t_us, only_s):
            continue
        coc = coc_sentence(record["final_content"])
        for s, spec in STAGES.items():
            jl = eval_dir / f"{spec['output']}.jsonl"
            if _ok_rows(jl).get(f"{cid}_{t_us}") is not None:
                summary.reused += 1
            elif client is None:
                summary.errors += 1
                log(f"stage{s}", t_us, error=OFFLINE)
            else:
                done = validate_stage(client, clip, s, cid, t_us, coc, str(ypath), record["extra"]["frames"], cfg)
                append_jsonl(jl, done)
                summary.labeled += 1
                if not done["ok"]:
                    summary.errors += 1
                log(f"stage{s}", t_us, done["usage"], done["response_id"], error=done["error"] or done["parse_error"])
    for spec in STAGES.values():
        jl = eval_dir / f"{spec['output']}.jsonl"
        if jl.exists():
            finalize_json(jl)
    return summary


def record_run(path: Path, cfg: CocConfig, client: ResponsesClient | None, summary: RunSummary, step: str,
               only_s=None) -> None:
    """Append one entry (settings, prompt versions, counts, cost) to the step's run.yaml."""
    runs = (yaml.safe_load(path.read_text()) or {}).get("runs", []) if path.exists() else []
    runs.append({
        "time": dt.datetime.now().isoformat(timespec="seconds"), "step": step, "clip_id": summary.clip_id,
        "tagdrive": git_commit(), "offline": client is None, "model": cfg.model if client is None else client.model,
        "reasoning_effort": cfg.reasoning_effort if client is None else client.reasoning_effort,
        "max_output_tokens": cfg.max_output_tokens if client is None else client.max_output_tokens,
        "coc_prompt_version": P.coc_prompt(cfg.structured).PROMPT_VERSION, "structured": cfg.structured,
        "validation_prompt_versions": [P.STAGES[s].PROMPT_VERSION for s in (1, 2, 3)],
        "feed_lateral_meta_action": cfg.feed_lateral_meta_action, "camera": cfg.camera, "only_s": only_s,
        "done": summary.labeled, "reused": summary.reused, "errors": summary.errors,
        "cost_usd": round(summary.cost_usd, 4),
    })
    path.write_text(yaml.safe_dump({"runs": runs}, sort_keys=False, allow_unicode=True))
