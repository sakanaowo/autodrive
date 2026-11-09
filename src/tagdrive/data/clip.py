"""Clip: the common input of every tagger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .frames import FrameSource

if TYPE_CHECKING:
    from .calib import CameraCalib


@dataclass
class EgoMotion:
    """Ego trajectory at 10Hz in local metric coordinates (heading in radians)."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray

    def __post_init__(self):
        lengths = {len(a) for a in (self.t, self.x, self.y, self.heading, self.speed)}
        if len(lengths) != 1:
            raise ValueError(f"EgoMotion arrays must have equal length, got {sorted(lengths)}")


@dataclass
class Clip:
    clip_id: str
    front: FrameSource
    calib: CameraCalib
    ego: EgoMotion | None = None
