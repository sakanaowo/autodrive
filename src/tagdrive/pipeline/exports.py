"""Export history shared by the run report and the web API."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, NotRequired, TypedDict

from tagdrive.train.export import BYTES_PER_MB, FORMAT, pack_files, preview_pack, read_samples

from .run import Run

SAMPLE_STEPS = {1: "P1.1", 2: "P2.5"}


class ExportEntry(TypedDict):
    name: str
    created: str
    samples: int
    path: str
    missing: bool
    size_mb: NotRequired[float]


def export_metadata(phase: int, count: int, created: dt.datetime) -> str:
    return json.dumps({
        "phase": phase, "samples": count,
        "created": created.isoformat(timespec="microseconds"),
    }) + "\n"


def preview_export_pack(directory: Path, base: Path, phase: int, meta: dict, picked: list[dict]) -> dict[str, int | float]:
    metadata = export_metadata(phase, len(picked), dt.datetime.now().astimezone())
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
    try:
        base = (run.data_root / "exports").resolve() / run.run_id
    except (OSError, RuntimeError):
        return
    if base.is_symlink():
        return
    name_format = re.compile(rf"(?:{re.escape(run.run_id)}_)?phase{phase}_(\d{{8}}-\d{{6}})(?:_(\d+))?")
    for path in base.iterdir() if base.is_dir() else ():
        match = name_format.fullmatch(path.name)
        if not match:
            continue
        try:
            if not path.is_symlink() and (path / "dataset.json").is_file():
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
    created = legacy_created
    try:
        metadata = json.loads((path / "export.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    else:
        if (metadata["phase"] != phase
                or type(metadata["samples"]) is not int or metadata["samples"] != len(records)):
            raise ValueError("Invalid export metadata")
        created = dt.datetime.fromisoformat(metadata["created"])
    entry: ExportEntry = {
        "name": path.name, "created": created.isoformat(), "missing": False,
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


def _index_path(run: Run) -> Path:
    root = run.data_root.resolve()
    base = root / "exports"
    index = base / "index.jsonl"
    if not base.resolve().is_relative_to(root) or index.is_symlink():
        raise ValueError("Invalid export history path")
    return index


def index_export(run: Run, phase: int, path: Path, created: dt.datetime, samples: int) -> None:
    index = _index_path(run)
    index.parent.mkdir(parents=True, exist_ok=True)
    row = {"run": run.run_id, "phase": phase, "path": str(path), "created": created.isoformat(timespec="microseconds"),
           "samples": samples}
    flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(index, flags, 0o666), "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _indexed_packs(run: Run, phase: int) -> dict[Path, tuple[dt.datetime, int]]:
    entries = {}
    try:
        lines = _index_path(run).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError, RuntimeError):
        return entries
    for line in lines:
        try:
            row = json.loads(line)
            if row["run"] != run.run_id or row["phase"] != phase:
                continue
            path = Path(row["path"])
            if (path.is_absolute() and path.name.startswith(f"{run.run_id}_phase{phase}_")
                    and type(row["samples"]) is int and row["samples"] >= 0):
                entries[path] = dt.datetime.fromisoformat(row["created"]), row["samples"]
        except (KeyError, TypeError, ValueError):
            continue
    return entries


def next_export_path(run: Run, phase: int, base: Path, created: dt.datetime) -> Path:
    stem = f"{run.run_id}_phase{phase}_{created:%Y%m%d-%H%M%S}"
    indexed = _indexed_packs(run, phase)
    path, suffix = base / stem, 1
    while path in indexed or path.exists() or path.is_symlink():
        suffix += 1
        path = base / f"{stem}_{suffix}"
    return path


def export_history(run: Run, phase: int, *, include_size: bool = False) -> list[ExportEntry]:
    entries = []
    indexed = _indexed_packs(run, phase)
    candidates = {path: (created, suffix) for path, created, suffix in completed_packs(run, phase)}
    candidates.update({path: (created, 1) for path, (created, _) in indexed.items()})
    for path, (created, suffix) in candidates.items():
        try:
            present = path.resolve() == path and path.is_dir()
            stamp = manifest_stamp(path, "dataset.json", "samples.jsonl", "export.json") if present else ()
        except (OSError, RuntimeError):
            present, stamp = False, ()
        cached = _entry(path, phase, created, stamp) if stamp and None not in stamp[:3] else None
        if cached is not None:
            saved, timestamp = cached
            entry = saved.copy()
            if not include_size:
                entry.pop("size_mb", None)
        elif path in indexed:
            entry = {"name": path.name, "created": created.isoformat(), "samples": indexed[path][1],
                     "path": str(path), "missing": not present}
            timestamp = created.timestamp()
        else:
            continue
        entries.append((timestamp, suffix, path.name, entry))
    entries.sort(key=lambda item: item[:3], reverse=True)
    return [entry for _, _, _, entry in entries]
