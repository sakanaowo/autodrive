"""Phase 1 samples (images + past trajectory -> future trajectory) of prepared clips, written to disk.

  <out>/dataset.json                    settings shared by all samples (tokenizer, cameras, clips)
  <out>/samples.jsonl                   one sample per line: ids, image paths, trajectory tokens, messages
  <out>/arrays/<clip_id>/<t0_us>.npz    trajectories (t0 vehicle frame) and action (64 x accel, curvature)

Images are not copied: paths are relative to the clip's raw folder (`dataset.json` clips.<id>.source_dir).
Tokens are tokenizer bins without vocabulary offsets; the collate (tagdrive.train.collate) adds them.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..coc.sample import ACTION_SPACE, traj_actions
from ..prep.sample import PreparedClip
from .conversation import VF_CAMERAS, build_messages, ordered_cameras
from .tokens import DEFAULT_CONFIG, TrajTokenizer

FORMAT = "tagdrive-phase1/v1"
ARRAY_KEYS = ("ego_history_xyz", "ego_history_rot", "ego_history_tvals", "ego_future_xyz", "ego_future_rot",
              "ego_future_tvals", "relative_timestamps", "absolute_timestamps", "image_frame_idx")


def build_record(clip: PreparedClip, t0_us: int, cameras: list[str], tok: TrajTokenizer):
    """(jsonl record, npz arrays) of one t0. Raises InvalidSample when the t0 gives no sample."""
    b = clip.sample(int(t0_us), cameras, with_images=False)
    hist = tok.encode_history(b["ego_history_xyz"], b["ego_history_rot"])
    fut = tok.encode_future(b["ego_history_xyz"], b["ego_history_rot"], b["ego_future_xyz"], b["ego_future_rot"])
    dec, _ = tok.decode_future(b["ego_history_xyz"], b["ego_history_rot"], fut)
    images = dict(zip(b["camera_names"], b["image_files"]))
    clip_id = b["clip_id"]
    record = {
        "id": f"{clip_id}/{int(t0_us)}",
        "clip_id": clip_id,
        "t0_us": int(t0_us),
        "split": None,  # set at the train/test split step
        "cameras": list(b["camera_names"]),
        "images": images,
        "image_times_us": {cam: [int(t) for t in row] for cam, row in zip(b["camera_names"], b["absolute_timestamps"])},
        "history_tokens": hist.tolist(),
        "future_tokens": fut.tolist(),
        "arrays": f"arrays/{clip_id}/{int(t0_us)}.npz",
        "checks": {
            # decoded future vs real, on the road plane: the action space is 2D, so z is not encoded
            "future_xy_err_max_m": round(float(np.linalg.norm(dec[:, :2] - b["ego_future_xyz"][:, :2], axis=1).max()), 4),
            "future_z_drop_m": round(float(abs(b["ego_future_xyz"][-1, 2])), 4),
            "saturated_tokens": tok.saturated(hist, tok.history.vocab_size) + tok.saturated(fut, tok.future.vocab_size),
        },
        "messages": build_messages(images, tok.num_history_tokens, tok.num_future_tokens),
    }
    arrays = {k: np.asarray(b[k]) for k in ARRAY_KEYS}
    arrays["action"] = traj_actions(b["ego_history_xyz"], b["ego_history_rot"], b["ego_future_xyz"], b["ego_future_rot"])
    return record, arrays


def export_phase1(clip_dirs: list[str | Path], out_dir: str | Path, cameras: list[str] | None = None,
                  config_path: str | Path = DEFAULT_CONFIG, step_us: int = 100_000) -> dict[str, Any]:
    """Write every valid t0 (step `step_us`) of the clips. `cameras` defaults to all cameras of each clip;
    a t0 is kept only when all of them have their frames. Returns the dataset.json content."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = TrajTokenizer.from_config(config_path)
    clips, n = {}, 0
    with open(out / "samples.jsonl", "w") as f:
        for d in clip_dirs:
            clip = PreparedClip(d)
            cams = ordered_cameras(cameras or clip.cameras)
            t0s = clip.valid_t0s(step_us, cams)
            for t0 in t0s:
                record, arrays = build_record(clip, int(t0), cams, tok)
                path = out / record["arrays"]
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            clips[clip.meta["clip_id"]] = {"source_dir": str(clip.source), "prepared_dir": str(Path(d).resolve()),
                                           "cameras": cams, "num_samples": int(len(t0s))}
            n += len(t0s)
    meta = {
        "format": FORMAT,
        "phase": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "num_samples": n,
        "clips": clips,
        "camera_names": {cam: name for cam, (_, name) in VF_CAMERAS.items()},
        "window": {"num_history_steps": 16, "num_future_steps": 64, "time_step_s": 0.1, "num_frames": 4},
        "traj_tokenizer": {"config": str(Path(config_path).resolve()), **tok.settings},
        "action_space": ACTION_SPACE,
        "frame": "t0 vehicle frame: x forward, y left, z up (m)",
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def read_samples(dataset_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    d = Path(dataset_dir)
    meta = json.loads((d / "dataset.json").read_text())
    with open(d / "samples.jsonl") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return meta, records
