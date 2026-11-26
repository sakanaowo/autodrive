"""Structured CoC prompt (tagdrive, not in the autolabeler repo): the repo prompt `coc.py`, kept verbatim, plus
the structured CoC sample of the paper (Alpamayo-R1 §4.1, Tab. 1 and Tab. 2).

The repo asks for one sentence only. The paper labels three parts: the driving decision (closed set, at most one
longitudinal and one lateral), the critical components (open set, causal factors), and the CoC trace composed
from both. Only the output section changes: the repo's format block is replaced by the structured one below, and
the rules of the paper (decision grounding, causal locality, annotation economy) are added before it. Messages
1-7 are the repo's.
"""

# ruff: noqa: E501

from . import coc
from ..schemas import COMPONENT_CATEGORIES, LATERAL_DECISIONS, LONGITUDINAL_DECISIONS

PROMPT_VERSION = "coc_structured_v1"

system = coc.system
images_prompt = coc.images_prompt
meta_action_prompt = coc.meta_action_prompt
ego_state_prompt = coc.ego_state_prompt

REPO_FORMAT = """Organize the answers in the following format:
{
    "ego_behavior_schema": {
        "effect_on_ego_behavior": "<your answer based on the video>"
    }
}"""

# Tab. 1 definitions, verbatim from the paper
_LONG = {
    "Set speed tracking": "Maintain or reach a target speed when unconstrained; excludes follow/yield/stop logic.",
    "Lead obstacle following": "Maintain a safe time gap to the lead entity (closest in-path entity moves in the same traffic flow); excludes geometry-based slowing, gap-matching, and yielding to non-lead entity.",
    "Speed adaptation (road events)": "Adjust speed for roadway features (curves, grades, bumps, ramps, roundabouts, turns); independent of a lead.",
    "Gap-searching (for LC/merge/zipper)": "Adjust speed to match the target stream or create a usable gap to support a planned lateral maneuver.",
    "Acceleration for passing/overtaking": "Increase speed to pass a slower lead with an associated lateral plan.",
    "Yield (agent right-of-way)": "Slow/stop to concede priority to specific agents (pedestrians, cross-traffic, emergency vehicles, cut-ins).",
    "Stop for static constraints": "Decelerate to-and hold at-control points (stop/yield lines, red light, school bus/rail rules); Sometimes a yield is necessary even when owning the right-of-way, to avoid a collision.",
}
_LAT = {
    "Lane keeping & centering": "Maintain position within lane boundaries; minor in-lane offsets allowed; never cross lane lines.",
    "Merge / Split (facility change)": "Transition between facilities (e.g., on-ramp <-> mainline, weave segments); not a same-road lane change.",
    "Out-of-lane nudge (straddle avoidance)": "Brief, intentional lane-line crossing to increase clearance around a blockage/hazard; return to original lane; specify left/right.",
    "In-lane nudge": "Temporary offset within the lane (no line crossing) to increase clearance around a blockage/hazard; specify left/right.",
    "Lane change (lateral push)": "Full adjacent-lane transition with gap negotiation; specify left/right in reasoning trace.",
    "Pull-over / curb approach": "Move toward edge/shoulder or a designated stop area (pickup, emergency stop, parking approach).",
    "Turn (intersection/roundabout/U-turn)": "Planned path onto a different road segment with a significant heading change; specify left/right.",
    "Lateral maneuver abort": "Cancel an ongoing lateral maneuver (nudge, lane change, merge/split, pull-over) and re-center when safe.",
}
# Tab. 2 example attributes, verbatim from the paper
_COMP = {
    "Critical objects": "Type (veh./ped./cyclist/VRU), relative pose to ego (in-path, left/right, oncoming, crosswalk), motion (stopped, slowing, crossing, cut-in risk). Use a Low/High uncertainty tag when forecasting object behavior or when signals are partially occluded.",
    "Traffic lights": "Current state (R/Y/G), arrow state, visibility/occlusion; presence of wait line.",
    "Yield/Stop control": "Presence of signs, all-way vs two-way, stop/yield line location.",
    "Road events": "Curvature/grade, speed bump, narrowing, roundabout, ramp/junction ahead.",
    "Lane / lanelines": "Lane count, laneline type (dashed/solid), shoulder/bike lane, usable width.",
    "Routing intent": "Target lane/turn (L/R/through), near-term split/merge, required lane for maneuver.",
    "ODD constraints": "Weather/visibility, construction, emergency vehicles, school bus/rail rules.",
}
assert tuple(_LONG) + ("None",) == LONGITUDINAL_DECISIONS
assert tuple(_LAT) + ("None",) == LATERAL_DECISIONS
assert tuple(_COMP) == COMPONENT_CATEGORIES


def _items(d: dict[str, str]) -> str:
    return "\n".join(f"            - {k}: {v}" for k, v in d.items())


STRUCTURED_SECTION = f"""
- Structured Chain of Causation (fill these fields BEFORE writing effect_on_ego_behavior):
    1. driving_decision: the first action ego takes right after the decision moment (t=0.0s), mapped to the closed set below.
       Choose at most one longitudinal and at most one lateral decision; use "None" for a channel with no decision.
       The decisions in the guidance above (Stop, Yield, Keep Distance, Adapt Speed, Gap-search, Nudge, Lane Change, Turn, Keep Lane, ...) map to the closest entry here.
        - longitudinal:
{_items(_LONG)}
            - None
        - lateral:
{_items(_LAT)}
            - None
        - lateral_direction: "left" or "right" for a directional lateral decision (nudge, lane change, turn, merge/split, pull-over), otherwise "none".
    2. critical_components: only the causal factors that directly lead to that decision (annotation economy). Each item has
        - category, one of:
{_items(_COMP)}
        - description: a short noun phrase (what it is, where it is relative to ego, what it does), e.g. "black SUV on the front right cutting into the ego lane".
        - uncertainty: "low" or "high" for forecast object behavior or partly occluded signals, otherwise "none".
       Causal locality: every critical component must already be visible at or before t=0.0s (the historical frames). Frames after t=0.0s only show what ego did; never list a factor that first appears after t=0.0s.
       Use an empty list only when nothing causes the decision (e.g. set speed tracking on an empty road).
    3. effect_on_ego_behavior: compose the CoC trace from the decision(s) and critical components above, following all the guidance and examples above.
       Decision grounding: it states exactly the chosen decision(s); it mentions no causal factor that is not in critical_components.

Organize the answers in the following format:
{{
    "driving_decision": {{
        "longitudinal": "<one longitudinal decision or None>",
        "lateral": "<one lateral decision or None>",
        "lateral_direction": "<left, right or none>"
    }},
    "critical_components": [
        {{"category": "<category>", "description": "<short noun phrase>", "uncertainty": "<low, high or none>"}}
    ],
    "ego_behavior_schema": {{
        "effect_on_ego_behavior": "<your answer based on the video>"
    }}
}}"""

if coc.output_prompts.count(REPO_FORMAT) != 1:
    raise RuntimeError("coc.output_prompts no longer has the repo format block; update coc_structured.py")
output_prompts = coc.output_prompts.replace(REPO_FORMAT, STRUCTURED_SECTION.lstrip("\n"))
