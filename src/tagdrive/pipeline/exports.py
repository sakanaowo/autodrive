"""Export history shared by the run report and the web API."""

from __future__ import annotations

import datetime as dt
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Literal, NotRequired, TypedDict

from tagdrive.train.export import BYTES_PER_MB, FORMAT, pack_files, preview_pack, read_samples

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


def export_metadata(phase: int, scope: ExportScope, requested: int | None, count: int, created: dt.datetime) -> str:
    return json.dumps({
        "phase": phase, "scope": scope, "n_requested": requested, "samples": count,
        "created": created.isoformat(timespec="microseconds"),
    }) + "\n"


def preview_export_pack(directory: Path, base: Path, phase: int, meta: dict, picked: list[dict],
                        scope: ExportScope, requested: int | None) -> dict[str, int | float]:
    metadata = export_metadata(phase, scope, requested, len(picked), dt.datetime.now().astimezone())
    # The estimate uses the same directory depth as the staged and final packages.
    return preview_pack(directory, meta, picked, out_dir=base / ".export_preview", export_metadata=metadata)


def path_mtimes(paths: Iterable[Path]) -> tuple[int | None, ...]:
    def mtime(file: Path) -> int | None:
        try:
            return file.stat().st_mtime_ns
        except FileNotFoundError:
            return None

    return tuple(mtime(path) for path in paths)


def manifest_stamp(path: Path, *manifests: str) -> tuple[int | None, ...]:
    return path_mtimes((path, *(path / name for name in manifests)))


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


def _read_entry(path: Path, phase: int, legacy_created: dt.datetime) -> tuple[ExportEntry, dt.datetime]:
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
        "size_mb": sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / BYTES_PER_MB,
    }
    return entry, created


@lru_cache(maxsize=256)
def _entry(path: Path, phase: int, legacy_created: dt.datetime,
           stamp: tuple[int | None, ...]) -> tuple[ExportEntry, float] | None:
    try:
        entry, created = _read_entry(path, phase, legacy_created)
        return entry, created.timestamp()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError):
        return None


def export_history(run: Run, phase: int, *, include_size: bool = False) -> list[ExportEntry]:
    entries = []
    for path, legacy_created, suffix in completed_packs(run, phase):
        try:
            stamp = manifest_stamp(path, "dataset.json", "samples.jsonl", "export.json")
        except OSError:
            continue
        cached = _entry(path, phase, legacy_created, stamp)
        if cached is None:
            continue
        saved, created = cached
        entry = saved.copy()
        if not include_size:
            entry.pop("size_mb", None)
        entries.append((created, suffix, path.name, entry))
    entries.sort(key=lambda item: item[:3], reverse=True)
    return [entry for _, _, _, entry in entries]
