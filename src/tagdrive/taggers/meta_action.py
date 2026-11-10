"""Ego meta-actions (step 1 of the Alpamayo CoC auto-labeling pipeline) as tags.

Feeds an EgoMotion (10 Hz) to the vendored `meta_action` core of
NVlabs/alpamayo-coc-autolabeler (segment -> classify -> clean) for the longitudinal
(speed) and lateral (heading) channels. The lane channel needs an HD map and is skipped.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from ..data.clip import EgoMotion
from ..schema import Tag

SOURCE = "meta_action@alpamayo-coc-autolabeler:4dda809"
DT = 0.1  # the pipeline assumes 10 Hz (meta_action.utils.constant.DELTA_TIMESTAMP)
_NUMERIC = ("delta_velocity", "average_acceleration", "average_speed", "total_heading_change_rad",
            "average_turn_rate_rad_per_m", "total_distance_m")


class _Array(np.ndarray):
    """numpy array with the torch-like .detach().cpu().numpy() chain the pipeline calls."""

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _scenario(ego: EgoMotion) -> SimpleNamespace:
    """Minimal stand-in for the pipeline's TemporalScenario: one agent named "ego"."""
    xyh = np.stack([ego.x, ego.y, ego.heading], axis=1)[None].astype(float)
    speed = np.asarray(ego.speed, float)[None]
    return SimpleNamespace(
        all_agents_names=["ego"],
        agent_trajdata={
            "agent_xyh": xyh.view(_Array),
            "agent_speed": speed.view(_Array),
            "agent_speed_along_heading": speed.view(_Array),  # forward motion only
        },
    )


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def run_meta_action(ego: EgoMotion, clip_id: str) -> list[Tag]:
    from meta_action.cleaning import clean_lateral_segments, clean_longitudinal_segments
    from meta_action.processor.lateral.classification import classify_lateral
    from meta_action.processor.lateral.segmentation import segment_lateral
    from meta_action.processor.longitudinal.classification import classify_longitudinal
    from meta_action.processor.longitudinal.segmentation import segment_longitudinal

    dts = np.diff(ego.t)
    if len(dts) == 0 or np.abs(dts - DT).max() > 0.01:
        raise ValueError("meta-action pipeline needs ego motion resampled to 10 Hz")
    scenario = _scenario(ego)
    channels = {
        "long": clean_longitudinal_segments(classify_longitudinal(segment_longitudinal(scenario, "ego"))),
        "lat": clean_lateral_segments(classify_lateral(segment_lateral(scenario, "ego"))),
    }
    t0, t_end = float(ego.t[0]), float(ego.t[-1]) + DT
    tags = []
    for channel, df in channels.items():
        for row in df.to_dict(orient="records"):
            start = t0 + float(row["segment_start_time"])
            end = min(start + float(row["duration"]), t_end)
            attrs = {"caption": row["caption"]}
            attrs.update({k: round(float(row[k]), 3) for k in _NUMERIC if k in row})
            tags.append(Tag(clip_id, f"ego.{channel}.{_snake(row['caption'])}", round(start, 3), round(end, 3),
                            1.0, SOURCE, attrs))
    return sorted(tags, key=lambda g: (g.start_s, g.tag))
