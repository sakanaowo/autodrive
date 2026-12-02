"""Data pipeline graph for the web canvas."""

from tagdrive.pipeline.steps import API, HUMAN, MODES, STEPS

LANES: tuple[str, ...] = ("phase0", "preprocess", "phase1", "phase2")
DATA_NODES: tuple[str, ...] = (
    "raw", "T1", "T2", "T3", "T3e", "T4", "P1.1", "P1.2", "E1",
    "P2.1", "P2.2", "P2.3", "P2.4", "P2.5", "E2",
)
TRAINING = frozenset({"P1.3", "P1.4", "P1.5", "P2.6", "P2.7"})

_COSTS = {API: "api", HUMAN: "human"}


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

    return {
        "lanes": [{"id": lane} for lane in LANES],
        "nodes": [nodes[node_id] for node_id in DATA_NODES],
        "edges": edges,
        "sinks": [{"lane": "phase1"}, {"lane": "phase2"}],
    }
