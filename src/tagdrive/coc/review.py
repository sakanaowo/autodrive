"""Human review of CoC labels (paper §4.3 human QA): `review.yaml` (pipeline step P2.4), filled by a person.

Code only writes the empty skeleton once (`write_review_skeleton`, never over an existing file) and reads it:
phase 2 samples train on the corrected sentence if a person wrote one, else on the VLM sentence when the verdict
is ok (`tagdrive.train.phase2.choose_cot`). `review_template` lists labels, keeping entries already filled.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tagdrive.fileio import leading_comments, write_atomic

from .schemas import coc_sentence, structured_part

VERDICTS = {"ok", "wrong", "unsure"}
MATCH_US = 50_000

HEADER = """# Human review of CoC labels (paper §4.3: human QA). Filled by a person, read by the pipeline.
# verdict: ok | wrong | unsure | null (not reviewed yet)
# corrected_coc: optional, the sentence a person would write instead (empty = no correction)
# vlm_structured: decision + critical components the VLM chose (structured labels only); judge them with the sentence
# Phase 2 trains on corrected_coc if given, else on the VLM sentence when verdict is ok; other labels are left out.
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


def _structured_text(part: dict) -> dict:
    """Driving decision and critical components of a structured label, as short strings for the reviewer."""
    d = part["driving_decision"]
    lat = d["lateral"] + (f" ({d['lateral_direction']})" if d["lateral_direction"] != "none" else "")
    comps = [f"[{c['category']}] {c['description']}" + (f" (uncertainty {c['uncertainty']})"
             if c["uncertainty"] != "none" else "") for c in part["critical_components"]]
    return {"longitudinal": d["longitudinal"], "lateral": lat, "critical_components": comps}


def review_template(labels: list[tuple], existing: dict, reviewer: str | None = None, header: str = HEADER,
                    keep_unmatched: bool = False) -> str:
    """review.yaml text for (clip_id, t_us, coc[, structured part]) labels; filled entries of `existing` are kept.
    A structured label also shows its decision and components (read-only: the reviewer judges all three).
    `keep_unmatched`: entries of `existing` with no label are kept as they are after the rendered ones."""
    entries = []
    for clip_id, t_us, coc, *rest in sorted(labels, key=lambda x: x[:2]):
        old = _find(existing, clip_id, t_us) or {}
        e = {"clip_id": clip_id, "t_s": round(t_us / 1e6, 2), "coc": coc}
        if rest and rest[0] is not None:
            e["vlm_structured"] = _structured_text(rest[0])
        e.update(verdict=old.get("verdict"), note=old.get("note") or "", corrected_coc=old.get("corrected_coc") or "")
        if old.get("reviewer"):  # who judged this entry (set by the web), kept apart from the file's reviewer
            e["reviewer"] = old["reviewer"]
        entries.append(e)
    if keep_unmatched:
        entries += [e for e in existing["labels"]
                    if not any(c == e.get("clip_id") and abs(round(float(e["t_s"]) * 1e6) - t) < MATCH_US
                               for c, t, *_ in labels)]
    body = {"reviewer": reviewer or existing.get("reviewer"), "labels": entries}
    return header + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=120)


def labels_of(labels_dir: str | Path) -> list[tuple]:
    """(clip_id, t_us, sentence, structured part) of every `<clip_id>/cot_<t_us>.yaml` under `labels_dir`."""
    out = []
    for y in sorted(Path(labels_dir).glob("*/cot_*.yaml")):
        r = yaml.safe_load(y.read_text(encoding="utf-8"))
        out.append((y.parent.name, int(r["event_start_timestamp"]), coc_sentence(r["final_content"]),
                    structured_part(r["final_content"])))
    return out


def write_review_skeleton(labels_dir: str | Path, path: str | Path, reviewer: str | None = None) -> bool:
    """Write an empty review.yaml listing the labels, only when there is none: a person's file is never replaced.
    Returns whether it wrote."""
    path = Path(path)
    if path.exists():
        return False
    path.write_text(review_template(labels_of(labels_dir), {"reviewer": None, "labels": []}, reviewer),
                    encoding="utf-8")
    return True


def unreviewed(review: dict, labels: list[tuple]) -> list[tuple[str, int]]:
    """(clip_id, t_us) of labels without a verdict (missing from the file or verdict null)."""
    return [(c, t) for c, t, *_ in labels if (_find(review, c, t) or {}).get("verdict") is None]


def save_review_entry(review_path: str | Path, labels_dir: str | Path, clip_id: str, t_us: int, verdict: str | None,
                      note: str, corrected_coc: str, reviewer: str | None) -> dict:
    """Set verdict / note / corrected_coc of one label and rewrite the file atomically. The file is read right before
    the write, so entries a person changed meanwhile are kept. Returns the saved entry.
    ValueError: verdict not in VERDICTS (and not None). KeyError: no such keyframe in `labels_dir`."""
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError(f"verdict {verdict!r}, expected one of {sorted(VERDICTS)} or None")
    labels = labels_of(labels_dir)
    if not any(c == clip_id and abs(t - t_us) < MATCH_US for c, t, *_ in labels):
        raise KeyError(f"no label for {clip_id} at {t_us} us in {labels_dir}")
    review_path = Path(review_path)
    existing = load_review(review_path)
    entry = _find(existing, clip_id, t_us)
    if entry is None:
        entry = {"clip_id": clip_id, "t_s": round(t_us / 1e6, 2)}
        existing["labels"].append(entry)
    entry.update(verdict=verdict, note=note or "", corrected_coc=corrected_coc or "")
    if reviewer:
        entry["reviewer"] = reviewer
    header = leading_comments(review_path) or HEADER  # a person's own comments stay as they wrote them
    write_atomic(review_path, review_template(labels, existing, header=header, keep_unmatched=True))
    return _find(load_review(review_path), clip_id, t_us)
