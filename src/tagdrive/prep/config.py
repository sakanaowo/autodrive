"""Converter settings: quality thresholds (configs/prep.yaml)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

_QUALITY_KEYS = (
    "camera_gap_factor",
    "pos_std_max_m",
    "heading_std_max_deg",
    "speed_diff_max_mps",
    "speed_mismatch_min_s",
)


@dataclass(frozen=True)
class PrepConfig:
    camera_gap_factor: float = 1.5  # gap > factor * median frame interval
    pos_std_max_m: float = 0.1
    heading_std_max_deg: float = 0.5
    speed_diff_max_mps: float = 0.5  # egomotion speed vs VEHICLE_INFO
    speed_mismatch_min_s: float = 1.0  # shorter mismatches are ignored

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PrepConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown prep config keys: {sorted(unknown)}")
        return cls(**raw)

    def thresholds(self) -> dict[str, float]:
        """Quality thresholds, copied into quality.json."""
        d = asdict(self)
        return {k: d[k] for k in _QUALITY_KEYS}
