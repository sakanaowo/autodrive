"""Phase 2 samples (Lấy mẫu CoC, step 4): reviewed CoC traces of a CoC run turned into train-ready samples.

Each usable CoC trace gives one sample at t0 = its keyframe: the phase 1 sample at that t0 (images, trajectory
tokens, arrays) plus the CoC sentence, which the assistant writes before the trajectory (paper Eq. 9). Same layout
as phase 1 (tagdrive.train.export), so the collate and `pack_phase1` work unchanged:

  <out>/dataset.json                    settings, the CoC run, the selection rule, skipped traces and why
  <out>/samples.jsonl                   one sample per line: the phase 1 fields + `cot` (paper Eq. 9: o, Reason, a)
  <out>/arrays/<clip_id>/<t0_us>.npz    trajectories (t0 vehicle frame) and action

Which sentence is trained on (`choose_cot`): a person's corrected sentence, else the VLM sentence the reviewer
judged right; wrong without correction, unsure and unreviewed traces are left out. Self-check scores never filter
(the paper and the autolabeler set no threshold). The history of a sentence (VLM sentence, decision, components,
review, scores) stays with its CoC trace in the run folder (`dataset.json` names it); a sample holds only `cot`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..coc.review import load_review, review_for
from ..coc.sample import ACTION_SPACE
from ..coc.schemas import coc_sentence
from ..prep.sample import PreparedClip
from .conversation import VF_CAMERAS, ordered_cameras
from .export import build_record
from .tokens import DEFAULT_CONFIG, TrajTokenizer

FORMAT = "tagdrive-phase2/v1"
RULE = ("corrected_coc if a person wrote one, else the VLM sentence when verdict is ok; "
        "wrong without correction, unsure and unreviewed traces are skipped; scores do not filter")


def choose_cot(review: dict | None, vlm_sentence: str) -> tuple[str | None, str]:
    """(sentence to train on or None, source or why it is skipped) for one CoC trace and its review entry."""
    if review is None:
        return None, "not_reviewed"
    if review.get("corrected_coc"):
        return review["corrected_coc"], "human_corrected"
    if review.get("verdict") == "ok":
        return vlm_sentence, "vlm"
    return None, f"verdict_{review.get('verdict')}"


def export_phase2(coc_run: str | Path, clip_dirs: list[str | Path], out_dir: str | Path,
                  cameras: list[str] | None = None, config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Write one sample per usable CoC trace of `coc_run` for the given prepared clips. `cameras` defaults to all
    cameras of each clip. Returns the dataset.json content."""
    run = Path(coc_run)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = TrajTokenizer.from_config(config_path)
    review = load_review(run / "review.yaml")
    clips, used, skipped, n = {}, [], [], 0
    with open(out / "samples.jsonl", "w") as f:
        for d in clip_dirs:
            clip = PreparedClip(d)
            cid = clip.meta["clip_id"]
            cams = ordered_cameras(cameras or clip.cameras)
            count = 0
            for ypath in sorted((run / cid).glob("cot_*.yaml"), key=lambda p: int(p.stem.split("_")[1])):
                label = yaml.safe_load(ypath.read_text(encoding="utf-8"))
                t0 = int(label["event_start_timestamp"])
                vlm = coc_sentence(label["final_content"])
                entry = review_for(review, cid, t0)
                cot, source = choose_cot(entry, vlm)
                if cot is None:
                    skipped.append({"clip_id": cid, "t0_us": t0, "reason": source, "vlm_cot": vlm})
                    continue
                used.append({"clip_id": cid, "t0_us": t0, "cot_source": source, "coc_trace": f"{cid}/{ypath.name}"})
                record, arrays, _ = build_record(clip, t0, cams, tok, cot=cot)  # checks: phase 2 block
                path = out / record["arrays"]
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
            clips[cid] = {"source_dir": str(clip.source), "prepared_dir": str(Path(d).resolve()), "cameras": cams,
                          "num_samples": count}
            n += count
    meta = {
        "format": FORMAT,
        "phase": 2,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "num_samples": n,
        "clips": clips,
        "coc_run": str(run.resolve()),
        "selection": RULE,
        "used": used,  # which CoC trace each sample comes from, and whose sentence it is
        "skipped": skipped,
        "camera_names": {cam: name for cam, (_, name) in VF_CAMERAS.items()},
        "window": {"num_history_steps": 16, "num_future_steps": 64, "time_step_s": 0.1, "num_frames": 4},
        "traj_tokenizer": {"config": str(Path(config_path).resolve()), **tok.settings},
        "action_space": ACTION_SPACE,
        "frame": "t0 vehicle frame: x forward, y left, z up (m)",
        "loss": "cross entropy over the CoC sentence (<|cot_start|>..<|cot_end|>) and the 128 future tokens "
                "(+ start/end markers), as alpamayo2 forward: future_traj_loss + other_loss",
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta
