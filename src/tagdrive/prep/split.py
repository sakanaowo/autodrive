"""Train / val / test split by region (pipeline step T4, mode full only).

Whole clips go to one split (two t0 of the same clip look almost the same). Clips are grouped by a square grid
cell of their start point (`local_origin` lat / lon in meta.json, looked up offline) and a whole cell goes to one
split, so the test set holds roads the model has not seen.

Known limit: the grid has hard borders; two clips of the same crossing on both sides of a border still land in
different splits. Alternative once there is more data: group clips whose tracks come closer than a distance
(connected components), then split the groups.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

M_PER_DEG_LAT = 111_320.0
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    cell_km: float = 2.0
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SplitConfig":
        return cls(**(yaml.safe_load(Path(path).read_text()) or {}))


def cell_of(lat: float, lon: float, cell_km: float) -> str:
    """Grid cell `<row>_<col>` of a point: rows of `cell_km` north-south, columns of `cell_km` east-west
    (east-west metres scaled by cos(lat), so cells keep their size at this latitude)."""
    size = cell_km * 1000.0
    north = lat * M_PER_DEG_LAT
    east = lon * M_PER_DEG_LAT * math.cos(math.radians(lat))
    return f"{math.floor(north / size)}_{math.floor(east / size)}"


def split_clips(starts: dict[str, tuple[float, float]], cfg: SplitConfig) -> dict:
    """{clip: (lat, lon)} -> {"config", "cells": {cell: split}, "clips": {clip: {"split", "cell"}}}.

    Cells are shuffled with `seed`, then filled into test, val, train in that order. With at least two cells,
    test gets at least one clip and train keeps at least one cell; val gets `round(val_frac * n)` clips."""
    cells: dict[str, list[str]] = {}
    for clip, (lat, lon) in sorted(starts.items()):
        cells.setdefault(cell_of(lat, lon, cfg.cell_km), []).append(clip)
    order = sorted(cells)
    random.Random(cfg.seed).shuffle(order)

    n = len(starts)
    want = {"test": max(1, round(cfg.test_frac * n)) if len(order) >= 2 else 0, "val": round(cfg.val_frac * n)}
    got = {s: 0 for s in SPLITS}
    cell_split = {}
    for i, cell in enumerate(order):
        left = len(order) - i  # cells not assigned yet, this one included
        split = "train"
        for s in ("test", "val"):
            if got[s] < want[s] and left > 1:
                split = s
                break
        cell_split[cell] = split
        got[split] += len(cells[cell])
    clips = {c: {"split": cell_split[cell], "cell": cell} for cell, cs in cells.items() for c in cs}
    return {"config": asdict(cfg), "cells": dict(sorted(cell_split.items())), "clips": dict(sorted(clips.items()))}


def split_prepared_clips(prepared: dict[str, Path], config: Path) -> dict:
    starts = {}
    for clip, directory in prepared.items():
        origin = json.loads((directory / "meta.json").read_text())["local_origin"]
        starts[clip] = (origin["lat"], origin["lon"])
    return split_clips(starts, SplitConfig.from_yaml(config))
