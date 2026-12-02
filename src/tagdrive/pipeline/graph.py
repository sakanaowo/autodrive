"""Data pipeline graph for the web canvas."""

from pathlib import Path

from tagdrive.coc.prompts import STAGES
from tagdrive.pipeline.steps import API, HUMAN, MODES, STEPS
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.split import SPLITS
from tagdrive.train.constants import PHASE1_LOSS_TOKENS

LANES: tuple[str, ...] = ("phase0", "preprocess", "phase1", "phase2")
DATA_NODES: tuple[str, ...] = (
    "raw", "T1", "T2", "T3", "T3e", "T4", "P1.1", "P1.2", "E1",
    "P2.1", "P2.2", "P2.3", "P2.4", "P2.5", "E2",
)
TRAINING = frozenset({"P1.3", "P1.4", "P1.5", "P2.6", "P2.7"})

_COSTS = {API: "api", HUMAN: "human"}
PREP_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "prep.yaml"

_QUALITY_PARAMS = {
    "nav_poor": ("pos_std_max_m", "heading_std_max_deg"),
    "speed_mismatch": ("speed_diff_max_mps", "speed_mismatch_min_s"),
    "camera_gap": ("camera_gap_factor",),
}
_ACTION_LABELS = {
    "long": ("gentle_acceleration", "strong_acceleration", "gentle_deceleration", "strong_deceleration",
             "maintain_speed", "stop", "reverse"),
    "lat": ("reverse_right", "reverse_left", "steer_right", "steer_left", "sharp_steer_right",
            "sharp_steer_left", "go_straight"),
}
_EXPORT_METRICS = ("samples_ready", "clips", "skipped", "est_size_mb", "exports")
_DECODE_METRICS = ("decode_err_median_m", "decode_err_max_m")
_METRICS = {
    "raw": ("clips", "dates", "vehicles"),
    "T1": ("clips", "valid_t0", "poor_intervals", "duration_s"),
    "T2": ("long_segments", "lat_segments", *(
        f"share.ego.{axis}.{label}" for axis, labels in _ACTION_LABELS.items() for label in labels
    )),
    "T3": ("cut_in_tags", "tracks", "cut_in_duration_s"),
    "T3e": ("tp", "fp", "fn", "precision", "recall", "tiou_mean", "d_start_s", "d_end_s", "unlabeled_clips"),
    "T4": tuple(f"{split}.{measure}" for split in SPLITS for measure in ("clips", "samples")),
    "P1.1": ("samples", "skipped.saturated_tokens", *_DECODE_METRICS),
    "P1.2": ("total_tokens", "image_tokens", "loss_tokens"),
    "E1": _EXPORT_METRICS,
    "P2.1": ("keyframes", "dropped.outside_window", "dropped.invalid_sample", "dropped.frames"),
    "P2.2": ("traces", "input_tokens", "output_tokens", "cost_usd"),
    "P2.3": tuple(f"stage{stage}.{key}" for stage, prompt in STAGES.items()
                  for key in sorted(prompt.EVAL_KEYS) if key.endswith("_score")),
    "P2.4": ("reviewed", "total", "ok", "wrong", "unsure", "corrected"),
    "P2.5": ("samples", "skipped.not_reviewed", "skipped.saturated_tokens", "skipped.verdict_None",
             "skipped.verdict_unsure", "skipped.verdict_wrong", *_DECODE_METRICS,
             "source.human_corrected", "source.vlm"),
    "E2": _EXPORT_METRICS,
}


def _check(key: str, unit: str, op: str = "==", threshold: int | float = 0,
           params: dict[str, float] | None = None) -> dict:
    return {"key": key, "op": op, "threshold": threshold, "unit": unit, "params": params or {}}


def _checks_by_node() -> dict[str, list[dict]]:
    thresholds = PrepConfig.from_yaml(PREP_CONFIG).thresholds()
    return {
        "T1": [_check(key, "count", params={param: thresholds[param] for param in params})
               for key, params in _QUALITY_PARAMS.items()],
        "T2": [_check("coverage", "s")],
        "T4": [_check("no_empty_split", "count", ">=", 1)],
        "P1.2": [_check("loss_tokens", "count", threshold=PHASE1_LOSS_TOKENS)],
    }


def _node(node_id: str, lane: str, kind: str, *, cost: str = "", per_clip: bool = False,
          modes: tuple[str, ...] = MODES) -> dict:
    return {"id": node_id, "lane": lane, "kind": kind, "cost": cost,
            "per_clip": per_clip, "modes": list(modes)}


def pipeline_graph() -> dict:
    nodes = {
        "raw": _node("raw", "preprocess", "source"),
        "E1": _node("E1", "phase1", "export"),
        "E2": _node("E2", "phase2", "export"),
    }
    edges = [
        {"source": "raw", "target": "T1"},
        {"source": "raw", "target": "T3"},
        {"source": "P1.1", "target": "E1"},
        {"source": "P2.5", "target": "E2"},
    ]
    for step in STEPS:
        if step.id in TRAINING:
            continue
        cost = _COSTS.get(step.cost, "human" if step.human else "")
        nodes[step.id] = _node(step.id, step.block, "step", cost=cost,
                               per_clip=step.per_clip, modes=step.modes)
        edges.extend({"source": source, "target": step.id} for source in step.needs if source not in TRAINING)

    checks = _checks_by_node()
    return {
        "lanes": [{"id": lane} for lane in LANES],
        "nodes": [
            {**nodes[node_id], "metrics": list(_METRICS[node_id]), "checks": checks.get(node_id, [])}
            for node_id in DATA_NODES
        ],
        "edges": edges,
        "sinks": [{"lane": "phase1"}, {"lane": "phase2"}],
    }
