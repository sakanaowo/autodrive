"""Shared fixture for the web server tests: a smoke run built like tests/test_pipeline_phase2.py."""

import json
from pathlib import Path

import pytest
import yaml

from helpers import CLIP_ID, make_raw_clip
from tagdrive.coc.validate import STAGES
from tagdrive.pipeline import Run
from tagdrive.pipeline.phase1 import p1_1_samples
from tagdrive.pipeline.phase2 import (p2_1_keyframes, p2_2_coc_vlm, p2_3_vlm_validation, p2_4_human_review,
                                      p2_5_samples)
from tagdrive.pipeline.preprocess import t1_standard_clip, t2_meta_action
from tagdrive.schema import Tag, write_jsonl
from test_train_export import CKPT

RUN_ID = "2026-12-01_smoke"


def ok_times(run) -> list[int]:
    data = json.loads((run.step_dir("P2.1", CLIP_ID) / "keyframes.json").read_text())
    return [k["t_us"] for k in data if k["status"] == "ok"]


def old_coc_run(root, times: list[int]):
    """A CoC run folder as the old layout keeps it: labels, the 3 stage files, usage rows, run.yaml, review."""
    (root / CLIP_ID).mkdir(parents=True)
    for t in times:
        (root / CLIP_ID / f"cot_{t}.yaml").write_text(yaml.safe_dump(
            {"event_start_timestamp": t, "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": f"s{t}"}}}))
    for spec in STAGES.values():
        rows = [{"row_key": f"{CLIP_ID}_{t}", "ok": True,
                 "evaluation": {"visual_evidence_score": 0.9, "explanation": f"stage{spec['segment']} {t}"}} for t in times]
        (root / f"{spec['output']}.json").write_text(json.dumps(rows))
        (root / f"{spec['output']}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    steps = ["coc"] * len(times) + ["stage1", "stage2", "stage3"] * len(times)
    (root / "usage.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in steps))
    (root / "run.yaml").write_text("runs: []\n")
    (root / "review.yaml").write_text(yaml.safe_dump({"reviewer": "me", "labels": [
        {"clip_id": CLIP_ID, "t_s": times[0] / 1e6, "verdict": "ok", "corrected_coc": ""}]}))
    return root


def make_server_run(tmp_path: Path, **raw_options) -> tuple[Path, Run]:
    """data_root with raw clip + run 2026-12-01_smoke: T1, T2, a fake T3 tag, P2.1, P2.2-P2.4 reused, P1.1 and P2.5 samples; a tiny mp4."""
    pytest.importorskip("alpamayo2_super")
    make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0, **raw_options)
    run = Run.open(tmp_path, RUN_ID, [CLIP_ID])
    t1_standard_clip(run)
    t2_meta_action(run)
    write_jsonl([Tag(CLIP_ID, "cut_in", 2.5, 6.0, 0.9, "t@0", {"track_id": 1})],
                run.prepare("T3", CLIP_ID) / "tags.jsonl")
    p2_1_keyframes(run)
    old = old_coc_run(tmp_path / "old_coc", ok_times(run))
    p2_2_coc_vlm(run, reuse=old)
    p2_3_vlm_validation(run, reuse=old)
    p2_4_human_review(run, reuse=old)
    cfg = tmp_path / "traj_config.json"
    cfg.write_text(json.dumps(CKPT))
    p1_1_samples(run, config=cfg)
    p2_5_samples(run, config=cfg)
    (run.step_dir("T3", CLIP_ID) / "annotated.mp4").write_bytes(bytes(range(256)) * 4)
    return tmp_path, run


@pytest.fixture
def server_run(tmp_path):
    return make_server_run(tmp_path)
