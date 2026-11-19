"""Structured outputs for the OpenAI Responses API (`text_format=`).

`CoCOutput` has the shape of `OutputSchema` in alpamayo-coc-autolabeler (prompts/common.py).
The stage models hold the `EVAL_KEYS` of each validation prompt; the [0, 1] range is checked
after parsing (`check_scores`), as the repo's `validate_parsed_evaluation` does.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field


class BasicEgoBehaviorSchema(BaseModel):
    effect_on_ego_behavior: str


class CoCOutput(BaseModel):
    ego_behavior_schema: BasicEgoBehaviorSchema = Field(..., description="Ego Vehicle Behavior Schema")


class Stage1Eval(BaseModel):
    visual_evidence_score: float
    scene_factor_hallucination_score: float
    explanation: str


class Stage2Eval(BaseModel):
    behavior_match_score: float
    longitudinal_match_score: float
    lateral_match_score: float
    behavior_hallucination_score: float
    explanation: str


class Stage3Eval(BaseModel):
    decision_supported_by_video: float
    causal_evidence_score: float
    causal_consistency_score: float
    causal_hallucination_score: float
    explanation: str


STAGE_SCHEMAS: dict[int, type[BaseModel]] = {1: Stage1Eval, 2: Stage2Eval, 3: Stage3Eval}


def is_score_key(key: str) -> bool:
    """Numeric score keys expected in [0, 1] (repo: is_score_eval_key)."""
    return key.endswith("_score") or key == "decision_supported_by_video"


def check_scores(evaluation: BaseModel) -> str | None:
    """None when every score is finite and in [0, 1], else the repo-style error string."""
    for key, value in evaluation.model_dump().items():
        if is_score_key(key) and not (math.isfinite(value) and 0.0 <= value <= 1.0):
            return f"validation_error:invalid_score:{key}"
    return None
