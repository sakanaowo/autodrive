"""Human review of CoC labels (paper §4.3 human QA): `<run>/review.yaml`, filled by a person.

The pipeline only reads it and copies each verdict into the C sample (`human_review`); the VLM sentence
in `cot` is never replaced. `review_template` lists the current labels, keeping entries already filled.
"""

from __future__ import annotations

from pathlib import Path

import yaml

VERDICTS = {"ok", "wrong", "unsure"}
MATCH_US = 50_000

HEADER = """# Human review of CoC labels (paper §4.3: human QA). Filled by a person, read by the pipeline.
# verdict: ok | wrong | unsure | null (not reviewed yet)
# corrected_coc: optional, the sentence a person would write instead (empty = no correction)
# The C sample keeps the VLM sentence in `cot` and adds this entry as `human_review`.
"""


def load_review(path: str | Path) -> dict:
    """{"reviewer": str | None, "labels": [entry]}; an absent file is an empty review."""
    path = Path(path)
    if not path.is_file():
        return {"reviewer": None, "labels": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    labels = data.get("labels") or []
    for e in labels:
        if e.get("verdict") is not None and e["verdict"] not in VERDICTS:
            raise ValueError(f"{path}: verdict {e['verdict']!r} for {e.get('clip_id')} {e.get('t_s')} s, "
                             f"expected one of {sorted(VERDICTS)} or null")
    return {"reviewer": data.get("reviewer"), "labels": labels}


def _find(review: dict, clip_id: str, t_us: int) -> dict | None:
    for e in review["labels"]:
        if e.get("clip_id") == clip_id and abs(round(float(e["t_s"]) * 1e6) - t_us) < MATCH_US:
            return e
    return None


def review_for(review: dict, clip_id: str, t_us: int) -> dict | None:
    """The reviewed entry of a label as stored in the C sample, or None when not reviewed."""
    e = _find(review, clip_id, t_us)
    if e is None or e.get("verdict") is None:
        return None
    return {"verdict": e["verdict"], "note": e.get("note") or None, "corrected_coc": e.get("corrected_coc") or None,
            "reviewer": e.get("reviewer") or review["reviewer"]}


def review_template(labels: list[tuple[str, int, str]], existing: dict, reviewer: str | None = None) -> str:
    """review.yaml text for (clip_id, t_us, coc) labels; filled entries of `existing` are kept."""
    entries = []
    for clip_id, t_us, coc in sorted(labels):
        old = _find(existing, clip_id, t_us) or {}
        entries.append({"clip_id": clip_id, "t_s": round(t_us / 1e6, 2), "coc": coc,
                        "verdict": old.get("verdict"), "note": old.get("note") or "",
                        "corrected_coc": old.get("corrected_coc") or ""})
    body = {"reviewer": reviewer or existing.get("reviewer"), "labels": entries}
    return HEADER + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=120)
