# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by tagdrive (2026-11-10): extracted from
# meta_action/data_structures/ego_meta_action.py (alpamayo-coc-autolabeler@4dda809),
# keeping only the cleaning functions and their helpers so that they can be used
# without trajdata / the lane graph. Function bodies are unchanged.

from typing import Any

import pandas as pd

from meta_action.processor.lateral.config import (
    DEFAULT_LATERAL_MIN_LEN_TICKS,
    LATERAL_MIN_LEN_TICKS_BY_CAPTION,
)
from meta_action.processor.longitudinal.config import (
    DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
    LONGITUDINAL_MIN_LEN_TICKS_BY_CAPTION,
)
from meta_action.utils.constant import DELTA_TIMESTAMP

def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely coerce a value to float, falling back to `default` on failure."""
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _weighted_avg(a: float, wa: float, b: float, wb: float) -> float:
    """Compute a weighted average of two values with zero-denominator guard."""
    denom = wa + wb
    if denom <= 1e-9:
        return 0.0
    return (a * wa + b * wb) / denom


def clean_longitudinal_segments(
    segments_df: pd.DataFrame,
) -> pd.DataFrame:
    """1) Collapse segments shorter than min_len_ticks into the previous segment
       (or into the next if it is the first segment).
    2) Merge neighboring segments that share the same caption.

    Returns a new DataFrame with the same columns as input, sorted by start time.
    """
    if segments_df is None or len(segments_df) == 0:
        return segments_df

    dt = float(DELTA_TIMESTAMP)
    # Ensure sorted by start time
    df = segments_df.sort_values("segment_start_time").reset_index(drop=True).copy()

    # Pre-merge: first merge consecutive segments with the same caption.
    # This stabilizes the sequence against micro-cuts.
    pre_rows = df.to_dict(orient="records")
    if len(pre_rows) > 1:
        merged_pre = []
        cur_pre = pre_rows[0]
        for nxt_pre in pre_rows[1:]:
            if str(nxt_pre.get("caption", "")) == str(cur_pre.get("caption", "")):
                # Extend current segment duration; keep start time
                cur_dur = float(cur_pre.get("duration", 0.0))
                nxt_dur = float(nxt_pre.get("duration", 0.0))
                new_dur = cur_dur + nxt_dur

                # Add delta_velocity linearly
                cur_pre["delta_velocity"] = float(cur_pre.get("delta_velocity", 0.0)) + float(
                    nxt_pre.get("delta_velocity", 0.0)
                )

                # Weighted average speed
                cur_avg_spd = float(cur_pre.get("average_speed", 0.0))
                nxt_avg_spd = float(nxt_pre.get("average_speed", 0.0))
                cur_pre["average_speed"] = (
                    (cur_avg_spd * cur_dur + nxt_avg_spd * nxt_dur) / new_dur
                    if new_dur > 0
                    else 0.0
                )

                cur_pre["duration"] = new_dur
                # Recompute average acceleration from delta_velocity and duration
                cur_pre["average_acceleration"] = (
                    float(cur_pre.get("delta_velocity", 0.0)) / new_dur if new_dur > 0 else 0.0
                )
            else:
                merged_pre.append(cur_pre)
                cur_pre = nxt_pre
        merged_pre.append(cur_pre)
        df = pd.DataFrame(merged_pre)

    # Step 1: handle short segments using caption-specific thresholds
    rows = df.to_dict(orient="records")
    i = 0
    while i < len(rows):
        seg = rows[i]
        try:
            caption = str(seg.get("caption", ""))
        except Exception:
            caption = ""
        # Determine min length in seconds for this caption
        min_ticks_for_caption = LONGITUDINAL_MIN_LEN_TICKS_BY_CAPTION.get(
            caption, DEFAULT_LONGITUDINAL_MIN_LEN_TICKS
        )
        min_len_seconds = float(min_ticks_for_caption) * dt

        if float(seg.get("duration", 0.0)) < min_len_seconds:
            has_prev = i > 0
            has_next = i < len(rows) - 1
            if has_prev and has_next:
                prev = rows[i - 1]
                nxt = rows[i + 1]
                prev_cap = str(prev.get("caption", ""))
                nxt_cap = str(nxt.get("caption", ""))
                mid_dur = float(seg.get("duration", 0.0))
                if prev_cap != "" and prev_cap == nxt_cap:
                    # Case A: neighbors are same → remove mid and merge prev+nxt into one
                    prev_dur = float(prev.get("duration", 0.0))
                    nxt_dur = float(nxt.get("duration", 0.0))
                    new_dur = prev_dur + mid_dur + nxt_dur

                    # delta_velocity additive across three
                    prev["delta_velocity"] = (
                        float(prev.get("delta_velocity", 0.0))
                        + float(seg.get("delta_velocity", 0.0))
                        + float(nxt.get("delta_velocity", 0.0))
                    )

                    # Weighted average speed across three
                    prev_avg_spd = float(prev.get("average_speed", 0.0))
                    mid_avg_spd = float(seg.get("average_speed", 0.0))
                    nxt_avg_spd = float(nxt.get("average_speed", 0.0))
                    prev["average_speed"] = (
                        (prev_avg_spd * prev_dur + mid_avg_spd * mid_dur + nxt_avg_spd * nxt_dur)
                        / new_dur
                        if new_dur > 0
                        else 0.0
                    )

                    prev["duration"] = new_dur
                    prev["average_acceleration"] = (
                        float(prev.get("delta_velocity", 0.0)) / new_dur if new_dur > 0 else 0.0
                    )

                    # Remove mid and next; prev remains, index stays at prev position
                    rows.pop(i)  # remove mid
                    rows.pop(i)  # remove next (now at original i)
                    i = max(i - 1, 0)
                    continue
                else:
                    # Case B: neighbors different → split mid equally and merge halves
                    prev_dur = float(prev.get("duration", 0.0))
                    nxt_dur = float(nxt.get("duration", 0.0))
                    half_dur = 0.5 * mid_dur

                    mid_delta_v = float(seg.get("delta_velocity", 0.0))
                    prev["delta_velocity"] = (
                        float(prev.get("delta_velocity", 0.0)) + 0.5 * mid_delta_v
                    )
                    nxt["delta_velocity"] = (
                        float(nxt.get("delta_velocity", 0.0)) + 0.5 * mid_delta_v
                    )

                    prev_avg_spd = float(prev.get("average_speed", 0.0))
                    nxt_avg_spd = float(nxt.get("average_speed", 0.0))
                    mid_avg_spd = float(seg.get("average_speed", 0.0))

                    new_prev_dur = prev_dur + half_dur
                    new_nxt_dur = nxt_dur + half_dur

                    prev["average_speed"] = (
                        (prev_avg_spd * prev_dur + mid_avg_spd * half_dur) / new_prev_dur
                        if new_prev_dur > 0
                        else 0.0
                    )
                    nxt["average_speed"] = (
                        (nxt_avg_spd * nxt_dur + mid_avg_spd * half_dur) / new_nxt_dur
                        if new_nxt_dur > 0
                        else 0.0
                    )

                    prev["duration"] = new_prev_dur
                    nxt["duration"] = new_nxt_dur

                    # Shift next start earlier by half of mid duration
                    nxt_start = float(nxt.get("segment_start_time", 0.0))
                    nxt["segment_start_time"] = nxt_start - half_dur

                    prev["average_acceleration"] = (
                        float(prev.get("delta_velocity", 0.0)) / new_prev_dur
                        if new_prev_dur > 0
                        else 0.0
                    )
                    nxt["average_acceleration"] = (
                        float(nxt.get("delta_velocity", 0.0)) / new_nxt_dur
                        if new_nxt_dur > 0
                        else 0.0
                    )

                    # Remove mid
                    rows.pop(i)
                    # Do not advance index; re-evaluate current i (now points to original next)
                    continue
            elif has_prev:
                # Merge into previous entirely
                prev = rows[i - 1]
                prev_dur = float(prev.get("duration", 0.0))
                seg_dur = float(seg.get("duration", 0.0))
                new_dur = prev_dur + seg_dur

                prev["delta_velocity"] = float(prev.get("delta_velocity", 0.0)) + float(
                    seg.get("delta_velocity", 0.0)
                )
                prev_avg_spd = float(prev.get("average_speed", 0.0))
                seg_avg_spd = float(seg.get("average_speed", 0.0))
                prev["average_speed"] = (
                    (prev_avg_spd * prev_dur + seg_avg_spd * seg_dur) / new_dur
                    if new_dur > 0
                    else 0.0
                )
                prev["duration"] = new_dur
                prev["average_acceleration"] = (
                    float(prev.get("delta_velocity", 0.0)) / new_dur if new_dur > 0 else 0.0
                )
                rows.pop(i)
                continue
            elif has_next:
                # Merge into next entirely, shift next start back
                nxt = rows[i + 1]
                nxt_dur = float(nxt.get("duration", 0.0))
                seg_dur = float(seg.get("duration", 0.0))
                new_dur = nxt_dur + seg_dur
                nxt["segment_start_time"] = float(seg.get("segment_start_time", 0.0))

                nxt["delta_velocity"] = float(nxt.get("delta_velocity", 0.0)) + float(
                    seg.get("delta_velocity", 0.0)
                )
                seg_avg_spd = float(seg.get("average_speed", 0.0))
                nxt_avg_spd = float(nxt.get("average_speed", 0.0))
                nxt["average_speed"] = (
                    (nxt_avg_spd * nxt_dur + seg_avg_spd * seg_dur) / new_dur
                    if new_dur > 0
                    else 0.0
                )
                nxt["duration"] = new_dur
                nxt["average_acceleration"] = (
                    float(nxt.get("delta_velocity", 0.0)) / new_dur if new_dur > 0 else 0.0
                )
                rows.pop(i)
                continue
            else:
                # Single short segment; keep
                i += 1
                continue
        else:
            i += 1

    # Step 2: merge consecutive segments with the same caption
    if len(rows) <= 1:
        return pd.DataFrame(rows)

    merged = []
    cur = rows[0]
    for nxt in rows[1:]:
        if str(nxt.get("caption", "")) == str(cur.get("caption", "")):
            # Extend current segment duration; keep start time
            cur_dur = float(cur["duration"])
            nxt_dur = float(nxt["duration"])
            new_dur = cur_dur + nxt_dur
            # Add delta_velocity linearly
            cur["delta_velocity"] = float(cur.get("delta_velocity", 0.0)) + float(
                nxt.get("delta_velocity", 0.0)
            )
            # Weighted average speed
            cur_avg_spd = float(cur.get("average_speed", 0.0))
            nxt_avg_spd = float(nxt.get("average_speed", 0.0))
            cur["average_speed"] = (
                (cur_avg_spd * cur_dur + nxt_avg_spd * nxt_dur) / new_dur if new_dur > 0 else 0.0
            )
            cur["duration"] = new_dur
            # Recompute average acceleration
            cur["average_acceleration"] = (
                float(cur["delta_velocity"]) / new_dur if new_dur > 0 else 0.0
            )
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)

    cleaned_df = pd.DataFrame(merged)
    cleaned_df = cleaned_df.sort_values("segment_start_time").reset_index(drop=True)
    return cleaned_df


def clean_lateral_segments(
    segments_df: pd.DataFrame,
) -> pd.DataFrame:
    """Clean lateral segments by:
    1) Collapsing segments shorter than min_len_ticks into neighbor (prev else next)
       and recomputing heading metrics (total_heading_change_rad, total_distance_m,
       average_turn_rate_rad_per_m).
    2) Merging consecutive segments with identical caption and recomputing metrics.
    """
    if segments_df is None or len(segments_df) == 0:
        return segments_df

    dt = float(DELTA_TIMESTAMP)

    # Pre-merge: first merge consecutive segments with the same caption.
    # This stabilizes the sequence against micro-cuts.
    pre_rows = (
        segments_df.sort_values("segment_start_time")
        .reset_index(drop=True)
        .to_dict(orient="records")
    )
    if len(pre_rows) > 1:
        merged_pre = []
        cur_pre = pre_rows[0]
        for nxt_pre in pre_rows[1:]:
            if str(nxt_pre.get("caption", "")) == str(cur_pre.get("caption", "")):
                # Merge metrics
                cur_dur = float(cur_pre.get("duration", 0.0))
                nxt_dur = float(nxt_pre.get("duration", 0.0))
                cur_dist = float(cur_pre.get("total_distance_m", 0.0))
                nxt_dist = float(nxt_pre.get("total_distance_m", 0.0))
                cur_head = float(cur_pre.get("total_heading_change_rad", 0.0))
                nxt_head = float(nxt_pre.get("total_heading_change_rad", 0.0))

                new_dur = cur_dur + nxt_dur
                new_dist = cur_dist + nxt_dist
                new_head = cur_head + nxt_head

                cur_pre["duration"] = new_dur
                cur_pre["total_distance_m"] = new_dist
                cur_pre["total_heading_change_rad"] = new_head
                cur_pre["average_turn_rate_rad_per_m"] = (
                    new_head / new_dist if new_dist > 1e-6 else 0.0
                )
            else:
                merged_pre.append(cur_pre)
                cur_pre = nxt_pre
        merged_pre.append(cur_pre)
        segments_df = pd.DataFrame(merged_pre)

    rows = (
        segments_df.sort_values("segment_start_time")
        .reset_index(drop=True)
        .to_dict(orient="records")
    )

    i = 0
    while i < len(rows):
        seg = rows[i]
        try:
            caption = str(seg.get("caption", ""))
        except Exception:
            caption = ""
        min_ticks_for_caption = LATERAL_MIN_LEN_TICKS_BY_CAPTION.get(
            caption, DEFAULT_LATERAL_MIN_LEN_TICKS
        )
        min_len_seconds = float(min_ticks_for_caption) * dt

        if float(seg.get("duration", 0.0)) < min_len_seconds:
            has_prev = i > 0
            has_next = i < len(rows) - 1
            if has_prev and has_next:
                prev = rows[i - 1]
                nxt = rows[i + 1]
                prev_cap = str(prev.get("caption", ""))
                nxt_cap = str(nxt.get("caption", ""))
                mid_dur = float(seg.get("duration", 0.0))

                if prev_cap != "" and prev_cap == nxt_cap:
                    # Case A: neighbors are same → remove mid and merge prev+nxt
                    prev_dur = float(prev.get("duration", 0.0))
                    nxt_dur = float(nxt.get("duration", 0.0))
                    prev_dist = float(prev.get("total_distance_m", 0.0))
                    nxt_dist = float(nxt.get("total_distance_m", 0.0))
                    prev_head = float(prev.get("total_heading_change_rad", 0.0))
                    nxt_head = float(nxt.get("total_heading_change_rad", 0.0))
                    mid_dist = float(seg.get("total_distance_m", 0.0))
                    mid_head = float(seg.get("total_heading_change_rad", 0.0))

                    new_dur = prev_dur + mid_dur + nxt_dur
                    new_dist = prev_dist + mid_dist + nxt_dist
                    new_head = prev_head + mid_head + nxt_head

                    prev["duration"] = new_dur
                    prev["total_distance_m"] = new_dist
                    prev["total_heading_change_rad"] = new_head
                    prev["average_turn_rate_rad_per_m"] = (
                        new_head / new_dist if new_dist > 1e-6 else 0.0
                    )
                    # Remove mid and next
                    rows.pop(i)
                    rows.pop(i)
                    i = max(i - 1, 0)
                    continue
                else:
                    # Case B: neighbors different → split mid equally and merge halves
                    prev_dur = float(prev.get("duration", 0.0))
                    nxt_dur = float(nxt.get("duration", 0.0))
                    half_dur = 0.5 * mid_dur

                    mid_dist = float(seg.get("total_distance_m", 0.0))
                    mid_head = float(seg.get("total_heading_change_rad", 0.0))
                    half_dist = 0.5 * mid_dist
                    half_head = 0.5 * mid_head

                    # Merge halves into neighbors
                    prev_dist = float(prev.get("total_distance_m", 0.0)) + half_dist
                    prev_head = float(prev.get("total_heading_change_rad", 0.0)) + half_head
                    nxt_dist = float(nxt.get("total_distance_m", 0.0)) + half_dist
                    nxt_head = float(nxt.get("total_heading_change_rad", 0.0)) + half_head

                    new_prev_dur = prev_dur + half_dur
                    new_nxt_dur = nxt_dur + half_dur

                    prev["duration"] = new_prev_dur
                    prev["total_distance_m"] = prev_dist
                    prev["total_heading_change_rad"] = prev_head
                    prev["average_turn_rate_rad_per_m"] = (
                        prev_head / prev_dist if prev_dist > 1e-6 else 0.0
                    )

                    nxt["segment_start_time"] = float(nxt.get("segment_start_time", 0.0)) - half_dur
                    nxt["duration"] = new_nxt_dur
                    nxt["total_distance_m"] = nxt_dist
                    nxt["total_heading_change_rad"] = nxt_head
                    nxt["average_turn_rate_rad_per_m"] = (
                        nxt_head / nxt_dist if nxt_dist > 1e-6 else 0.0
                    )

                    rows.pop(i)
                    continue
            elif has_prev:
                prev = rows[i - 1]
                prev_dur = float(prev.get("duration", 0.0))
                seg_dur = float(seg.get("duration", 0.0))
                prev_dist = float(prev.get("total_distance_m", 0.0))
                seg_dist = float(seg.get("total_distance_m", 0.0))
                prev_head = float(prev.get("total_heading_change_rad", 0.0))
                seg_head = float(seg.get("total_heading_change_rad", 0.0))

                new_dur = prev_dur + seg_dur
                new_dist = prev_dist + seg_dist
                new_head = prev_head + seg_head

                prev["duration"] = new_dur
                prev["total_distance_m"] = new_dist
                prev["total_heading_change_rad"] = new_head
                prev["average_turn_rate_rad_per_m"] = (
                    new_head / new_dist if new_dist > 1e-6 else 0.0
                )
                rows.pop(i)
                continue
            elif has_next:
                nxt = rows[i + 1]
                seg_dur = float(seg.get("duration", 0.0))
                nxt_dur = float(nxt.get("duration", 0.0))
                seg_dist = float(seg.get("total_distance_m", 0.0))
                nxt_dist = float(nxt.get("total_distance_m", 0.0))
                seg_head = float(seg.get("total_heading_change_rad", 0.0))
                nxt_head = float(nxt.get("total_heading_change_rad", 0.0))

                new_dur = seg_dur + nxt_dur
                new_dist = seg_dist + nxt_dist
                new_head = seg_head + nxt_head

                nxt["segment_start_time"] = float(seg.get("segment_start_time", 0.0))
                nxt["duration"] = new_dur
                nxt["total_distance_m"] = new_dist
                nxt["total_heading_change_rad"] = new_head
                nxt["average_turn_rate_rad_per_m"] = new_head / new_dist if new_dist > 1e-6 else 0.0
                rows.pop(i)
                continue
            else:
                i += 1
        else:
            i += 1

    # Merge adjacent with same caption
    if len(rows) <= 1:
        return pd.DataFrame(rows)

    merged = []
    cur = rows[0]
    for nxt in rows[1:]:
        if str(nxt.get("caption", "")) == str(cur.get("caption", "")):
            # Merge metrics
            cur_dur = float(cur["duration"])
            nxt_dur = float(nxt["duration"])
            cur_dist = float(cur.get("total_distance_m", 0.0))
            nxt_dist = float(nxt.get("total_distance_m", 0.0))
            cur_head = float(cur.get("total_heading_change_rad", 0.0))
            nxt_head = float(nxt.get("total_heading_change_rad", 0.0))

            new_dur = cur_dur + nxt_dur
            new_dist = cur_dist + nxt_dist
            new_head = cur_head + nxt_head

            cur["duration"] = new_dur
            cur["total_distance_m"] = new_dist
            cur["total_heading_change_rad"] = new_head
            cur["average_turn_rate_rad_per_m"] = new_head / new_dist if new_dist > 1e-6 else 0.0
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)

    return pd.DataFrame(merged).sort_values("segment_start_time").reset_index(drop=True)
