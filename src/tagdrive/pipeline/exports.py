"""Export history shared by the run report and the web API."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Iterator, Literal, NotRequired, TypedDict

from tagdrive.train.export import BYTES_PER_MB, FORMAT, pack_files, read_samples

from .run import Run

SAMPLE_STEPS = {1: "P1.1", 2: "P2.5"}
ExportScope = Literal["all", "even", "pick"]


class ExportEntry(TypedDict):
    name: str
    created: str
    scope: ExportScope | None
    samples: int
    path: str
    size_mb: NotRequired[float]


def completed_packs(run: Run, phase: int) -> Iterator[tuple[Path, dt.datetime, int]]:
    base = run.data_root / "exports" / run.run_id
    name_format = re.compile(rf"phase{phase}_(\d{{8}}-\d{{6}})(?:_(\d+))?")
    for path in base.glob(f"phase{phase}_*"):
        match = name_format.fullmatch(path.name)
        if not match:
            continue
        try:
            if (path / "dataset.json").is_file():
                yield path, dt.datetime.strptime(match[1], "%Y%m%d-%H%M%S"), int(match[2] or 1)
        except (OSError, ValueError):
            continue


def _entry(path: Path, phase: int, legacy_created: dt.datetime) -> tuple[ExportEntry, dt.datetime]:
    dataset, records = read_samples(path)
    if not isinstance(dataset, dict) or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in records
    ):
        raise ValueError("Invalid export manifests")
    if dataset.get("format") == FORMAT:
        _, files = pack_files(path, dataset, records)
        if any(dest.is_absolute() or ".." in dest.parts or not (path / dest).is_file() for dest in files):
            raise ValueError("Export files missing")
    scope = None
    created = legacy_created
    try:
        metadata = json.loads((path / "export.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    else:
        scope = metadata["scope"]
        if (metadata["phase"] != phase or scope not in ("all", "even", "pick")
                or type(metadata["samples"]) is not int or metadata["samples"] != len(records)):
            raise ValueError("Invalid export metadata")
        created = dt.datetime.fromisoformat(metadata["created"])
    entry: ExportEntry = {
        "name": path.name, "created": created.isoformat(), "scope": scope,
        "samples": len(records), "path": str(path.resolve()),
    }
    return entry, created


def export_history(run: Run, phase: int, *, include_size: bool = False) -> list[ExportEntry]:
    entries = []
    for path, legacy_created, suffix in completed_packs(run, phase):
        try:
            entry, created = _entry(path, phase, legacy_created)
            if include_size:
                size = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
                entry["size_mb"] = size / BYTES_PER_MB
            entries.append((created.timestamp(), suffix, path.name, entry))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError):
            continue
    entries.sort(key=lambda item: item[:3], reverse=True)
    return [entry for _, _, _, entry in entries]
