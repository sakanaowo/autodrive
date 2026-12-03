"""Structural checks for all phase 1 samples, independent of the image processor."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from tagdrive.fileio import write_atomic
from tagdrive.train.constants import PHASE1_LOSS_TOKENS
from tagdrive.train.conversation import VF_CAMERAS
from tagdrive.train.export import record_image_paths

from .exports import path_mtimes
from .run import Run
from .steps import REUSE, RUN

VALIDATION_FILE = "sample_validation.json"
SAMPLE_ERROR_LIMIT = 50

SampleErrorReason = Literal["missing_image", "past_tokens", "future_tokens", "loss_tokens", "camera_count"]


class SampleError(TypedDict):
    id: str | None
    clip_id: str | None
    t0_us: int | None
    reason: SampleErrorReason


class ExportBlock(TypedDict):
    code: Literal["phase1_validation_required", "phase1_validation_stale", "phase1_validation_failed"]
    count: NotRequired[int]


@dataclass
class SampleValidation:
    valid: list[dict] = field(default_factory=list)
    invalid: int = 0
    errors: list[SampleError] = field(default_factory=list)

    def reject(self, record: dict, reason: SampleErrorReason) -> None:
        self.invalid += 1
        if len(self.errors) < SAMPLE_ERROR_LIMIT:
            self.errors.append({
                "id": record.get("id"), "clip_id": record.get("clip_id"), "t0_us": record.get("t0_us"),
                "reason": reason,
            })


def phase1_manifest_stamp(dataset: Path) -> list[int | None]:
    return list(path_mtimes(dataset / name for name in ("dataset.json", "samples.jsonl")))


def _tokens_valid(tokens, count: int, vocab: int) -> bool:
    return (isinstance(tokens, list) and len(tokens) == count
            and all(type(token) is int and 0 <= token < vocab for token in tokens))


def _sample_error(dataset: Path, meta: dict, record: dict, exists: Callable[[Path], bool]) -> SampleErrorReason | None:
    cameras, frames = record.get("cameras"), record.get("images")
    if (not isinstance(cameras, list) or len(cameras) != len(VF_CAMERAS)
            or any(not isinstance(camera, str) for camera in cameras) or set(cameras) != VF_CAMERAS.keys()
            or not isinstance(frames, dict) or frames.keys() != VF_CAMERAS.keys()
            or any(not isinstance(paths, list) or len(paths) != 4 for paths in frames.values())):
        return "camera_count"
    config = meta["traj_tokenizer"]
    if not _tokens_valid(record.get("history_tokens"), 45, config["history_vocab_size"]):
        return "past_tokens"
    future = record.get("future_tokens")
    if not _tokens_valid(future, 128, config["future_vocab_size"]):
        return "future_tokens"
    if len(future) + 2 != PHASE1_LOSS_TOKENS or record.get("cot"):
        return "loss_tokens"
    try:
        images = record_image_paths(dataset, meta, record, cameras)
        if not all(exists(path) for frames in images.values() for path in frames):
            return "missing_image"
    except (KeyError, TypeError, ValueError, OSError):
        return "missing_image"
    return None


def validate_phase1_samples(dataset: Path, meta: dict, records: list[dict]) -> SampleValidation:
    """Check every sample and retain details for the first 50 failures."""
    exists = cache(Path.is_file)  # Adjacent samples share most of their image frames.
    validation = SampleValidation()
    for record in records:
        if not isinstance(record, dict):
            validation.reject({}, "camera_count")
        elif reason := _sample_error(dataset, meta, record, exists):
            validation.reject(record, reason)
        else:
            validation.valid.append(record)
    return validation


def write_validation(out: Path, stamp: list[int | None], checked: int, validation: SampleValidation,
                     *, example_summary: str | None = None) -> None:
    summary = {
        "source_stamp": stamp, "samples_checked": checked, "samples_invalid": validation.invalid,
        "sample_errors": validation.errors, "example_summary": example_summary,
    }
    write_atomic(out / VALIDATION_FILE, json.dumps(summary) + "\n")


def phase1_export_block(run: Run, steps: dict | None = None) -> ExportBlock | None:
    """Only a completed structural pass of the current manifest can authorize E1."""
    try:
        steps = run.record["steps"] if steps is None else steps
        check_step = steps.get("P1.2") or {}
        if check_step.get("how") not in (RUN, REUSE):
            return {"code": "phase1_validation_required"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"code": "phase1_validation_required"}
    try:
        summary = json.loads((run.step_dir("P1.2") / VALIDATION_FILE).read_text())
        stamp = phase1_manifest_stamp(run.step_dir("P1.1"))
        checked, invalid = summary["samples_checked"], summary["samples_invalid"]
        if (None not in stamp and summary["source_stamp"] == stamp and type(checked) is int
                and type(invalid) is int and 0 <= invalid <= checked):
            return {"code": "phase1_validation_failed", "count": invalid} if invalid else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return {"code": "phase1_validation_stale"}
