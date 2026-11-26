"""Structured outputs for the OpenAI Responses API (`text_format=`).

`CoCOutput` has the shape of `OutputSchema` in alpamayo-coc-autolabeler (prompts/common.py): one sentence.
`StructuredCoCOutput` is the structured CoC sample of the paper (§4.1, Tab. 1-2), which the repo leaves out.
The stage models hold the `EVAL_KEYS` of each validation prompt; the [0, 1] range is checked
after parsing (`check_scores`), as the repo's `validate_parsed_evaluation` does.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field


class BasicEgoBehaviorSchema(BaseModel):
    effect_on_ego_behavior: str


class CoCOutput(BaseModel):
    ego_behavior_schema: BasicEgoBehaviorSchema = Field(..., description="Ego Vehicle Behavior Schema")


# --- structured CoC sample (paper §4.1): driving decision + critical components + composed trace ----------

# Tab. 1 of the paper, names verbatim: at most one decision per channel, or None.
LONGITUDINAL_DECISIONS = (
    "Set speed tracking", "Lead obstacle following", "Speed adaptation (road events)",
    "Gap-searching (for LC/merge/zipper)", "Acceleration for passing/overtaking", "Yield (agent right-of-way)",
    "Stop for static constraints", "None",
)
LATERAL_DECISIONS = (
    "Lane keeping & centering", "Merge / Split (facility change)", "Out-of-lane nudge (straddle avoidance)",
    "In-lane nudge", "Lane change (lateral push)", "Pull-over / curb approach",
    "Turn (intersection/roundabout/U-turn)", "Lateral maneuver abort", "None",
)
# Tab. 2 categories (the paper keeps the list open; the auto-labeler picks the closest one)
COMPONENT_CATEGORIES = (
    "Critical objects", "Traffic lights", "Yield/Stop control", "Road events", "Lane / lanelines",
    "Routing intent", "ODD constraints",
)

Longitudinal = Literal[LONGITUDINAL_DECISIONS]  # type: ignore[valid-type]
Lateral = Literal[LATERAL_DECISIONS]  # type: ignore[valid-type]
Category = Literal[COMPONENT_CATEGORIES]  # type: ignore[valid-type]


class DrivingDecision(BaseModel):
    longitudinal: Longitudinal
    lateral: Lateral
    lateral_direction: Literal["left", "right", "none"]


class CriticalComponent(BaseModel):
    category: Category
    description: str = Field(..., description="short noun phrase: what it is, where relative to ego, what it does")
    uncertainty: Literal["low", "high", "none"]


class StructuredCoCOutput(BaseModel):
    """Fields in the order the paper builds them: decision, its causal factors, then the sentence composed
    from both. `ego_behavior_schema` keeps the repo field, so the validation stages read the same sentence."""

    driving_decision: DrivingDecision
    critical_components: list[CriticalComponent]
    ego_behavior_schema: BasicEgoBehaviorSchema


def coc_sentence(final_content: dict) -> str:
    """The composed CoC trace of a label's `final_content` (repo or structured schema)."""
    return final_content["ego_behavior_schema"]["effect_on_ego_behavior"]


def structured_part(final_content: dict) -> dict | None:
    """{driving_decision, critical_components} of a structured label, None for a repo (sentence-only) label."""
    if "driving_decision" not in final_content:
        return None
    return {"driving_decision": final_content["driving_decision"],
            "critical_components": final_content["critical_components"]}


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
