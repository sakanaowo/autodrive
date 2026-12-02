"""Phase 1 samples (images + past trajectory -> future trajectory) of prepared clips, written to disk.

  <out>/dataset.json                    settings shared by all samples (tokenizer, cameras, clips and their split)
  <out>/samples.jsonl                   one sample per line: ids, image paths, trajectory tokens
  <out>/arrays/<clip_id>/<t0_us>.npz    trajectories (t0 vehicle frame), image times and frame indices
  <out>/checks.json                     summary, checks for kept samples, and skipped samples with their reasons

A sample holds only what training reads; the conversation is rebuilt by the collate (tagdrive.train.collate).
Images are not copied: paths are relative to the clip's raw folder (`dataset.json` clips.<id>.source_dir).
Folders in dataset.json are relative to the dataset folder, so the data tree can move as a whole.
Tokens are tokenizer bins without vocabulary offsets; the collate adds them.

`pack_phase1` copies some samples into a self-contained folder (images and calibration under `clips/<clip_id>/`),
with clip folders relative to the dataset folder, so it can move to another machine as is.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..prep.sample import PreparedClip
from .conversation import VF_CAMERAS, ordered_cameras
from .tokens import DEFAULT_CONFIG, TrajTokenizer

FORMAT = "tagdrive-phase1/v1"
ARRAY_KEYS = ("ego_history_xyz", "ego_history_rot", "ego_history_tvals", "ego_future_xyz", "ego_future_rot",
              "ego_future_tvals", "relative_timestamps", "absolute_timestamps", "image_frame_idx")


def relative(path: str | Path, start: str | Path) -> str:
    """`path` relative to the folder `start` (both resolved), for folders written into dataset.json."""
    return os.path.relpath(Path(path).resolve(), Path(start).resolve())


def build_record(clip: PreparedClip, t0_us: int, cameras: list[str], tok: TrajTokenizer, cot: str | None = None):
    """(jsonl record, npz arrays, checks) of one t0. Raises InvalidSample when the t0 gives no sample.
    `cot`: CoC sentence of a phase 2 sample (the assistant writes it before the trajectory)."""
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
        "cameras": list(b["camera_names"]),
        "images": images,
        "history_tokens": hist.tolist(),
        "future_tokens": fut.tolist(),
        "arrays": f"arrays/{clip_id}/{int(t0_us)}.npz",
    }
    if cot is not None:
        record["cot"] = cot
    checks = {
        # decoded future vs real, on the road plane: the action space is 2D, so z is not encoded
        "future_xy_err_max_m": round(float(np.linalg.norm(dec[:, :2] - b["ego_future_xyz"][:, :2], axis=1).max()), 4),
        "future_z_drop_m": round(float(abs(b["ego_future_xyz"][-1, 2])), 4),
        "saturated_tokens": tok.saturated(hist, tok.history.vocab_size) + tok.saturated(fut, tok.future.vocab_size),
    }
    return record, {k: np.asarray(b[k]) for k in ARRAY_KEYS}, checks


def summarize_checks(per_sample: dict[str, dict]) -> dict[str, Any]:
    """checks.json: a summary over the samples, then every sample's checks."""
    err = np.array([c["future_xy_err_max_m"] for c in per_sample.values()])
    z = np.array([c["future_z_drop_m"] for c in per_sample.values()])
    return {
        "num_samples": len(per_sample),
        "future_xy_err_max_m": {"median": round(float(np.median(err)), 4), "max": round(float(err.max()), 4)}
        if len(err) else None,
        "future_z_drop_max_m": round(float(z.max()), 4) if len(z) else None,
        "saturated_tokens": int(sum(c["saturated_tokens"] for c in per_sample.values())),
        "note": "lệch giữa quỹ đạo tương lai giải mã từ 128 token và quỹ đạo thật, trên mặt đường (xy); z không mã hoá",
        "per_sample": per_sample,
    }


def export_phase1(clip_dirs: list[str | Path], out_dir: str | Path, cameras: list[str] | None = None,
                  config_path: str | Path = DEFAULT_CONFIG, step_us: int = 100_000,
                  splits: dict[str, str] | None = None) -> dict[str, Any]:
    """Write every valid t0 (step `step_us`) of the clips. `cameras` defaults to all cameras of each clip;
    a t0 is kept only when all of them have their frames and its trajectory tokens are within bounds.
    `splits` ({clip: train | val | test}, from the split step) goes into dataset.json per clip.
    Returns the dataset.json content."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = TrajTokenizer.from_config(config_path)
    clips, n, checks, skipped = {}, 0, {}, []
    with open(out / "samples.jsonl", "w") as f:
        for d in clip_dirs:
            clip = PreparedClip(d)
            cid = clip.meta["clip_id"]
            cams = ordered_cameras(cameras or clip.cameras)
            t0s = clip.valid_t0s(step_us, cams)
            count = 0
            for t0 in t0s:
                record, arrays, sample_checks = build_record(clip, int(t0), cams, tok)
                path = out / record["arrays"]
                if sample_checks["saturated_tokens"]:
                    skipped.append({"clip_id": cid, "t0_us": record["t0_us"], "reason": "saturated_tokens"})
                    path.unlink(missing_ok=True)
                    continue
                checks[record["id"]] = sample_checks
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
            clips[cid] = {"source_dir": relative(clip.source, out), "prepared_dir": relative(d, out),
                          "cameras": cams, "num_samples": count}
            if splits is not None:
                clips[cid]["split"] = splits[cid]
            n += count
    meta = {
        "format": FORMAT,
        "phase": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "num_samples": n,
        "clips": clips,
        "camera_names": {cam: name for cam, (_, name) in VF_CAMERAS.items()},
        "window": {"num_history_steps": 16, "num_future_steps": 64, "time_step_s": 0.1, "num_frames": 4},
        "traj_tokenizer": {"config": relative(config_path, out), **tok.settings},
        "frame": "t0 vehicle frame: x forward, y left, z up (m)",
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    report = {**summarize_checks(checks), "skipped": skipped}
    (out / "checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return meta


def read_samples(dataset_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    d = Path(dataset_dir)
    meta = json.loads((d / "dataset.json").read_text())
    with open(d / "samples.jsonl") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return meta, records


def resolve(dataset_dir: str | Path, path: str | Path) -> Path:
    """A clip folder of `dataset.json`: relative paths start at the dataset folder, absolute ones stay."""
    return Path(os.path.normpath(Path(dataset_dir) / path))


def record_image_paths(dataset: Path, meta: dict, record: dict, cameras: list[str],
                       root: Path | None = None) -> dict[str, list[Path]]:
    """Resolve a sample's image paths using its clip's source, or an explicit override."""
    source = root if root is not None else resolve(dataset, meta["clips"][record["clip_id"]]["source_dir"])
    return {cam: [source / path for path in record["images"][cam]] for cam in cameras}


def evenly_spaced(records: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """`n` records spread evenly over the list, first and last included."""
    idx = np.linspace(0, len(records) - 1, min(n, len(records))).round().astype(int)
    return [records[i] for i in idx]


BYTES_PER_MB = 1_000_000


class MissingSourceImages(FileNotFoundError):
    def __init__(self, count: int):
        super().__init__(f"{count} source image files are missing")
        self.count = count


def pack_files(src: Path, meta: dict, picked: list[dict]) -> tuple[dict, dict[Path, Path]]:
    """Map each destination to the file copied there, counting shared frames once."""
    clips = {}
    files = {}
    for record in picked:
        cid = record["clip_id"]
        clip_path = Path("clips") / cid
        clip = meta["clips"][cid]
        if cid not in clips:
            calibration = resolve(src, clip["prepared_dir"]) / "calibration.json"
            files[clip_path / calibration.name] = calibration
            clips[cid] = {**clip, "source_dir": clip_path.as_posix(), "prepared_dir": clip_path.as_posix(),
                          "num_samples": 0}
        clips[cid]["num_samples"] += 1
        source = resolve(src, clip["source_dir"])
        for rel in (p for paths in record["images"].values() for p in paths):
            files[clip_path / rel] = source / rel
        arrays = Path(record["arrays"])
        files[arrays] = src / arrays
    return clips, files


def _sample_lines(picked: list[dict]):
    return (json.dumps(record, ensure_ascii=False) + "\n" for record in picked)


def _packed_dataset(src: Path, out: Path, meta: dict, clips: dict, count: int) -> dict:
    tok_cfg = {**meta["traj_tokenizer"], "config": relative(resolve(src, meta["traj_tokenizer"]["config"]), out)}
    return {**meta, "num_samples": count, "clips": clips, "traj_tokenizer": tok_cfg, "packed_from": relative(src, out)}


def preview_pack(dataset_dir: Path, meta: dict, picked: list[dict], *, out_dir: Path,
                 export_metadata: str) -> dict[str, int | float]:
    """Estimate the files copied and the manifests written by an export."""
    clips, files = pack_files(dataset_dir, meta, picked)
    size = 0
    missing_images = set()
    missing_payload = None
    for dest, path in files.items():
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise FileNotFoundError(path)
            size += info.st_size
        except FileNotFoundError:
            if dest.parts[0] == "clips" and dest.parts[2:] != ("calibration.json",):
                missing_images.add(path)
            else:
                missing_payload = path
    if missing_images:
        raise MissingSourceImages(len(missing_images))
    if missing_payload is not None:
        raise FileNotFoundError(missing_payload)
    packed = _packed_dataset(dataset_dir, out_dir, meta, clips, len(picked))
    size += sum(len(line.encode("utf-8")) for line in _sample_lines(picked))
    size += len(json.dumps(packed, indent=2, ensure_ascii=False).encode("utf-8"))
    size += len(export_metadata.encode("utf-8"))
    return {"samples": len(picked), "clips": len(clips), "est_size_mb": size / BYTES_PER_MB}


def pack_phase1(dataset_dir: str | Path, out_dir: str | Path, ids: list[str]) -> dict[str, Any]:
    """Copy the samples `ids` with their arrays, JPGs and calibration. Returns the new dataset.json content."""
    src = Path(dataset_dir)
    out = Path(out_dir)
    meta, records = read_samples(src)
    by_id = {r["id"]: r for r in records}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"not in {src}: {missing}")
    picked = [by_id[i] for i in ids]

    clips, files = pack_files(src, meta, picked)
    if any(dest.is_absolute() or ".." in dest.parts for dest in files):
        raise ValueError("Invalid relative path in sample manifest")
    for dest, source in files.items():
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        f.writelines(_sample_lines(picked))
    packed = _packed_dataset(src, out, meta, clips, len(picked))
    (out / "dataset.json").write_text(json.dumps(packed, indent=2, ensure_ascii=False), encoding="utf-8")
    return packed
