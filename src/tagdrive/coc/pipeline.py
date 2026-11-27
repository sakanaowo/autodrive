"""CoC pipeline for one prepared clip: keyframes -> CoC label -> 3 validation stages -> raw C sample.

Re-runs never pay twice: an existing `cot_<ts>.yaml` is reused, a stage with an ok row is skipped.
The C sample (no API call) is rebuilt every run from the current label, validation rows and the human
review in `<run>/review.yaml`. With `client=None` (offline) nothing is sent: what would need a call is
reported as an error instead.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..prep.sample import PreparedClip
from ..schema import read_jsonl
from . import prompts as P
from .config import CocConfig
from .keyframes import select_keyframes
from .label import label_keyframe, label_path, usage_record, write_label
from .review import load_review, review_for
from .openai_client import CallError, ResponsesClient, estimate_input_tokens
from .sample import build_c_sample, write_c_sample
from .schemas import coc_sentence
from .validate import STAGES, append_jsonl, finalize_json, validate_stage
from .vlm_input import coc_messages

# rough output tokens per call (reasoning included) for --dry-run; the real numbers come from usage
EST_OUTPUT_TOKENS = {"coc": 3000, "stage": 1200}
EST_COC_SENTENCE = "Decelerate to yield to the vehicle cutting in from the right lane ahead."


@dataclass
class RunSummary:
    clip_id: str
    keyframes: list = field(default_factory=list)
    labeled: int = 0
    reused: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    estimates: list = field(default_factory=list)


def _git_commit() -> str:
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


def _estimate(clip: PreparedClip, kf, meta_tags, cfg: CocConfig) -> dict:
    messages, frames = coc_messages(clip, kf, meta_tags, cfg)
    tokens = estimate_input_tokens(messages)
    per_image = estimate_input_tokens([messages[2]]) // len(frames)
    n_images = len(frames)
    for s in (1, 2, 3):
        n = round(P.STAGES[s].DURATION_S / cfg.step_s)
        text = P.STAGES[s].build_prompt(clip.meta["clip_id"], kf.t_us, EST_COC_SENTENCE)
        tokens += estimate_input_tokens([{"role": "user", "content": [text]}]) + n * per_image
        n_images += n
    out = EST_OUTPUT_TOKENS["coc"] + 3 * EST_OUTPUT_TOKENS["stage"]
    price = cfg.price()
    cost = price.cost(tokens, 0, out) if price else None
    return {"t_us": kf.t_us, "images": n_images, "input_tokens": tokens, "output_tokens": out, "cost_usd": cost}


def run_clip(clip_dir, out_dir, cut_in_tags_path, client: ResponsesClient | None, cfg: CocConfig, *,
             dry_run: bool = False, only_s=None) -> RunSummary:
    clip = PreparedClip(clip_dir)
    cid = clip.meta["clip_id"]
    out = Path(out_dir)
    tags = read_jsonl(cut_in_tags_path) if cut_in_tags_path else []
    sel = select_keyframes(clip, tags, cfg)
    summary = RunSummary(cid, sel.keyframes)
    targets = [k for k in sel.keyframes if k.ok and _wanted(k.t_us, only_s)]

    if dry_run:
        summary.estimates = [_estimate(clip, k, sel.meta_tags, cfg) for k in targets]
        return summary

    (out / cid).mkdir(parents=True, exist_ok=True)
    (out / cid / "keyframes.json").write_text(
        json.dumps([k.as_dict() for k in sel.keyframes], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    usage_log = out / "usage.jsonl"
    offline = client is None
    model = cfg.model if offline else client.model
    review = load_review(out / "review.yaml")
    OFFLINE = "offline: needs an API call, skipped"

    def log(step, t_us, usage=None, response_id=None, seconds=None, error=None):
        u = usage_record(usage) if usage is not None and not isinstance(usage, dict) else usage
        if u and u.get("cost_usd"):
            summary.cost_usd += u["cost_usd"]
        append_jsonl(usage_log, {"time": dt.datetime.now().isoformat(timespec="seconds"), "clip_id": cid,
                                 "t_us": t_us, "step": step, "model": model, "usage": u,
                                 "response_id": response_id, "seconds": seconds, "error": error})

    for kf in targets:
        ypath = label_path(out, cid, kf.t_us)
        if ypath.exists():
            record = yaml.safe_load(ypath.read_text(encoding="utf-8"))
            summary.reused += 1
        elif offline:
            summary.errors += 1
            log("coc", kf.t_us, error=OFFLINE)
            continue
        else:
            try:
                record = label_keyframe(client, clip, kf, sel.meta_tags, cfg)
            except CallError as e:
                summary.errors += 1
                log("coc", kf.t_us, e.usage, e.response_id, error=f"{type(e).__name__}: {e}")
                continue
            write_label(record, out, cid)
            summary.labeled += 1
            log("coc", kf.t_us, record["model_usage"], record["extra"]["response_id"], record["extra"]["seconds"])

        coc = coc_sentence(record["final_content"])
        frames = record["extra"]["frames"]
        evals = {}
        for s, spec in STAGES.items():
            jl = out / f"{spec['output']}.jsonl"
            done = _ok_rows(jl).get(f"{cid}_{kf.t_us}")
            if done is None and offline:
                summary.errors += 1
                log(f"stage{s}", kf.t_us, error=OFFLINE)
            elif done is None:
                done = validate_stage(client, clip, s, cid, kf.t_us, coc, str(ypath), frames, cfg)
                append_jsonl(jl, done)
                err = done["error"] or done["parse_error"]
                if not done["ok"]:
                    summary.errors += 1
                log(f"stage{s}", kf.t_us, done["usage"], done["response_id"], error=err)
            evals[s] = done
        arrays, meta = build_c_sample(clip, record, evals, str(ypath), keyframe=kf,
                                      human_review=review_for(review, cid, kf.t_us))
        write_c_sample(arrays, meta, out, cid)

    for spec in STAGES.values():
        jl = out / f"{spec['output']}.jsonl"
        if jl.exists():
            finalize_json(jl)

    run_file = out / "run.yaml"
    runs = (yaml.safe_load(run_file.read_text()) or {}).get("runs", []) if run_file.exists() else []
    runs.append({
        "time": dt.datetime.now().isoformat(timespec="seconds"), "clip_id": cid, "tagdrive": _git_commit(),
        "offline": offline, "model": model, "reasoning_effort": cfg.reasoning_effort if offline else client.reasoning_effort,
        "max_output_tokens": cfg.max_output_tokens if offline else client.max_output_tokens,
        "coc_prompt_version": P.coc_prompt(cfg.structured).PROMPT_VERSION, "structured": cfg.structured,
        "validation_prompt_versions": [P.STAGES[s].PROMPT_VERSION for s in (1, 2, 3)],
        "feed_lateral_meta_action": cfg.feed_lateral_meta_action, "camera": cfg.camera,
        "only_s": only_s, "keyframes_ok": len([k for k in sel.keyframes if k.ok]),
        "labeled": summary.labeled, "reused": summary.reused, "errors": summary.errors,
        "cost_usd": round(summary.cost_usd, 4),
    })
    run_file.write_text(yaml.safe_dump({"runs": runs}, sort_keys=False, allow_unicode=True))
    return summary
