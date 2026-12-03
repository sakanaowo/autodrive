"""Compare predicted tags with human labels: precision / recall and timing errors.

Labels: one YAML file per clip

    clip_id: <clip>
    labels:
      - {tag: cut_in, start_s: 0.9, enter_s: 6.0, end_s: 8.5, cls: car, side: right, note: ...}

A prediction matches a label of the same clip and tag when their time ranges overlap with
temporal IoU >= min_tiou; each label matches at most one prediction (best overlap first).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .fileio import leading_comments, write_atomic
from .schema import Tag

_LABEL_KEYS = {"tag", "start_s", "end_s"}

# empty label file for a new clip (filled by a person while watching the label video)
LABEL_TEMPLATE = """\
# Human labels for one clip (times in seconds from the first CAM_P_F frame, as shown in the label video).
# Definitions (assumptions agreed 2026-11-09, mentor not asked yet):
#   cut_in   a car / bus / truck (not motorcycles, for now) ahead (within ~25 m) moves into the ego lane, from the next
#            lane or from a side road, and stays in it at least ~0.8 s.
#   start_s  when it starts moving sideways toward the ego lane (or turns the blinker on), Alpamayo-R1 Tab. 3.
#            Already moving when it first appears? use that time and add  start_observed: false
#   enter_s  (optional) when the middle of its bottom crosses the ego-lane border
#   end_s    when the whole vehicle is inside the ego lane
#   cls, side, note: optional (side = where it comes from: left / right)
clip_id: {clip_id}
labeled: false   # set to true once you have labeled this clip (an empty list then means: no cut-ins)
labels: []
#  - {{tag: cut_in, start_s: 0.0, enter_s: 0.0, end_s: 0.0, cls: car, side: right, note: ""}}
"""


def temporal_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def is_labeled(path: str | Path) -> bool:
    """False for a missing file or `labeled: false`; a file without the key (older files) counts as labeled."""
    p = Path(path)
    if not p.is_file():
        return False
    return bool((yaml.safe_load(p.read_text()) or {}).get("labeled", True))


def load_labels(path: str | Path) -> list[Tag]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    clip_id = raw["clip_id"]
    labels = []
    for i, item in enumerate(raw.get("labels") or []):
        missing = _LABEL_KEYS - set(item)
        if missing:
            raise ValueError(f"{path} label {i}: missing {sorted(missing)}")
        if item["end_s"] < item["start_s"]:
            raise ValueError(f"{path} label {i}: end_s < start_s")
        attrs = {k: v for k, v in item.items() if k not in _LABEL_KEYS}
        labels.append(Tag(clip_id, item["tag"], float(item["start_s"]), float(item["end_s"]), 1.0, "human", attrs))
    return labels


def _check_label(item: dict, i: int) -> None:
    missing = _LABEL_KEYS - set(item)
    if missing:
        raise ValueError(f"label {i}: missing {sorted(missing)}")
    if item["end_s"] < item["start_s"]:
        raise ValueError(f"label {i}: end_s < start_s")
    if item.get("enter_s") is not None and not item["start_s"] <= item["enter_s"] <= item["end_s"]:
        raise ValueError(f"label {i}: enter_s outside start_s..end_s")


def save_human_labels(path: str | Path, clip_id: str, labels: list[dict]) -> None:
    """Write a clip's label file as `labeled: true` with `labels`, keeping the template's comment header.
    All labels are checked before anything is written, so a bad call leaves the old file untouched."""
    for i, item in enumerate(labels):
        _check_label(item, i)
    header = leading_comments(path) or "".join(line + "\n" for line in LABEL_TEMPLATE.split("clip_id:")[0].splitlines())
    body = yaml.safe_dump({"clip_id": clip_id, "labeled": True, "labels": labels}, sort_keys=False,
                          allow_unicode=True)
    write_atomic(path, header + body)


@dataclass
class Match:
    pred: Tag
    label: Tag
    tiou: float

    @property
    def d_start(self) -> float:
        return self.pred.start_s - self.label.start_s

    @property
    def d_end(self) -> float:
        return self.pred.end_s - self.label.end_s

    @property
    def d_enter(self) -> float | None:
        p, g = self.pred.attributes.get("enter_s"), self.label.attributes.get("enter_s")
        return None if p is None or g is None else p - g


@dataclass
class EvalResult:
    matches: list[Match] = field(default_factory=list)
    false_positives: list[Tag] = field(default_factory=list)
    false_negatives: list[Tag] = field(default_factory=list)

    @property
    def tp(self) -> int:
        return len(self.matches)

    @property
    def fp(self) -> int:
        return len(self.false_positives)

    @property
    def fn(self) -> int:
        return len(self.false_negatives)

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


def evaluate(preds: list[Tag], labels: list[Tag], min_tiou: float = 0.1) -> EvalResult:
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(labels):
            if p.clip_id == g.clip_id and p.tag == g.tag:
                iou = temporal_iou(p.start_s, p.end_s, g.start_s, g.end_s)
                if iou >= min_tiou:
                    pairs.append((iou, i, j))
    used_p, used_g, res = set(), set(), EvalResult()
    for iou, i, j in sorted(pairs, key=lambda x: -x[0]):
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        res.matches.append(Match(preds[i], labels[j], iou))
    res.false_positives = [p for i, p in enumerate(preds) if i not in used_p]
    res.false_negatives = [g for j, g in enumerate(labels) if j not in used_g]
    return res
