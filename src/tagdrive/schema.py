"""Common tag format shared by every tagger."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class Tag:
    """One clip-level tag over a time range [start_s, end_s] (seconds from the first frame)."""

    clip_id: str
    tag: str
    start_s: float
    end_s: float
    confidence: float
    source: str  # "<tagger>@<version>"
    attributes: dict = field(default_factory=dict)


def write_jsonl(tags: Iterable[Tag], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for t in tags:
            f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Tag]:
    with open(path, encoding="utf-8") as f:
        return [Tag(**json.loads(line)) for line in f if line.strip()]
