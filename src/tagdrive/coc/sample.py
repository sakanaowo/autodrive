"""Raw explained-driving sample (C) of one keyframe, as in paper Eq. 9: observation, reason, action.

observation: the B sample at t0 = keyframe, without pixels (JPG index + paths; 8 cameras x 4 images of
1920x1536 would be ~280 MB per sample). reason: the CoC sentence, keyframe sources, validation scores.
action: future trajectory, and 64 x (acceleration m/s^2, curvature 1/m) from alpamayo2 `traj_to_action`,
NOT normalized (mean 0, std 1): the normalization stats live in the model checkpoint config.
No tokens, no conversation: see docs/training_handoff.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..prep.sample import PreparedClip
from .schemas import coc_sentence, structured_part

ACTION_SPACE = {
    "name": "unicycle_accel_curvature",
    "source": "alpamayo2@5977692 action_space/unicycle_accel_curvature.py traj_to_action",
    "dt": 0.1,
    "n_waypoints": 64,
    "columns": ["accel_mps2", "curvature_1pm"],
    "normalized": False,
}
ARRAY_KEYS = ("ego_history_xyz", "ego_history_rot", "ego_history_tvals", "ego_future_xyz", "ego_future_rot",
              "ego_future_tvals", "absolute_timestamps", "relative_timestamps", "image_frame_idx")
META_KEYS = ("clip_id", "t0_us", "camera_tmin", "ego_t0_relative", "ego_t0_frame_idx", "camera_names", "image_files")


def traj_actions(hist_xyz, hist_rot, fut_xyz, fut_rot) -> np.ndarray:
    """(64, 2) float32 [accel, curvature] in physical units, trajectories in the t0 vehicle frame."""
    import torch
    from alpamayo2_super.action_space.unicycle_accel_curvature import UnicycleAccelCurvatureActionSpace

    space = UnicycleAccelCurvatureActionSpace(dt=ACTION_SPACE["dt"], n_waypoints=ACTION_SPACE["n_waypoints"])

    def t(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32)[None]

    out = space.traj_to_action(t(hist_xyz), t(hist_rot), t(fut_xyz), t(fut_rot))
    return out[0].cpu().numpy().astype(np.float32)


def _scores(rec: dict | None) -> dict | None:
    return rec["evaluation"] if rec and rec.get("ok") else None


def build_c_sample(clip: PreparedClip, label: dict, evals: dict[int, dict | None], yaml_path: str, keyframe=None,
                   human_review: dict | None = None):
    """(arrays for .npz, metadata for .json) of the keyframe in `label` (a cot_<ts>.yaml record).
    `keyframe` (current selection) wins over the sources saved in the label, e.g. after merging."""
    t0 = int(label["event_start_timestamp"])
    b = clip.sample(t0, clip.cameras, with_images=False)
    arrays = {k: np.asarray(b[k]) for k in ARRAY_KEYS}
    arrays["action"] = traj_actions(b["ego_history_xyz"], b["ego_history_rot"], b["ego_future_xyz"], b["ego_future_rot"])
    extra = label.get("extra", {})
    meta = {k: b[k] for k in META_KEYS}
    meta.update(
        camera_tmin=int(b["camera_tmin"]),
        ego_t0_relative=float(b["ego_t0_relative"]),
        ego_t0_frame_idx=int(b["ego_t0_frame_idx"]),
        source_dir=str(clip.source),
        cot=coc_sentence(label["final_content"]),
        # driving decision + critical components of a structured label (paper 4.1); None for a repo label
        structured=structured_part(label["final_content"]),
        keyframe=({"sources": keyframe.sources, "clamped_from_us": keyframe.clamped_from_us} if keyframe is not None
                  else {"sources": extra.get("keyframe_sources"), "clamped_from_us": extra.get("clamped_from_us")}),
        validation={f"stage{s}": _scores(evals.get(s)) for s in (1, 2, 3)},
        label={"yaml_path": str(yaml_path), "model": extra.get("model"),
               "requested_model": extra.get("requested_model"), "reasoning_effort": extra.get("reasoning_effort"),
               "coc_prompt_version": label.get("coc_prompt_version"),
               "feed_lateral_meta_action": extra.get("feed_lateral_meta_action")},
        action_space=ACTION_SPACE,
        human_review=human_review,  # <run>/review.yaml entry, None = not reviewed; `cot` stays the VLM sentence
    )
    return arrays, meta


def sample_paths(out_dir: str | Path, clip_id: str, t0_us: int) -> tuple[Path, Path]:
    base = Path(out_dir) / clip_id / "samples" / str(int(t0_us))
    return base.with_suffix(".npz"), base.with_suffix(".json")


def write_c_sample(arrays: dict, meta: dict, out_dir: str | Path, clip_id: str) -> tuple[Path, Path]:
    npz, js = sample_paths(out_dir, clip_id, meta["t0_us"])
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, **arrays)
    js.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return npz, js
