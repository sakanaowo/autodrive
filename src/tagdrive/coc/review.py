"""Human review of CoC labels (paper §4.3 human QA): `review.yaml` (pipeline step P2.4), filled by a person.

Code only writes the empty skeleton once (`write_review_skeleton`, never over an existing file) and reads it:
phase 2 samples train on the corrected sentence if a person wrote one, else on the VLM sentence when the verdict
is ok (`tagdrive.train.phase2.choose_cot`). `review_template` lists labels, keeping entries already filled.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

from tagdrive.fileio import leading_comments, write_atomic

from .schemas import coc_sentence, structured_part

log = logging.getLogger(__name__)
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
    return _validate_review(_read_review_text(path), path)


def _read_review_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def _validate_review(text: str | None, path: Path) -> dict:
    review = load_review_text(text or "")
    for e in review["labels"]:
        if e.get("verdict") is not None and e["verdict"] not in VERDICTS:
            raise ValueError(f"{path}: verdict {e['verdict']!r} for {e.get('clip_id')} {e.get('t_s')} s, "
                             f"expected one of {sorted(VERDICTS)} or null")
    return review


def _find(review: dict, clip_id: str, t_us: int) -> dict | None:
    for e in review["labels"]:
        if e.get("clip_id") == clip_id and abs(round(float(e["t_s"]) * 1e6) - t_us) < MATCH_US:
            return e
    return None


def review_values(review: dict, clip_id: str, t_us: int) -> dict:
    """Editable fields of one review, with the file-wide reviewer as the default."""
    entry = _find(review, clip_id, t_us) or {}
    return {"verdict": entry.get("verdict"), "note": entry.get("note") or "",
            "corrected_coc": entry.get("corrected_coc") or "", "reviewer": entry.get("reviewer") or review["reviewer"]}


class ReviewChanged(Exception):
    def __init__(self, current: dict):
        super().__init__("review_changed")
        self.current = current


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
    return header + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=float("inf"))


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


def _entry_blocks(lines: list[str]) -> list[tuple[int, int, int]] | None:
    """(start, end, indent) line ranges of the items of the top-level `labels:` block list; None if not found.
    A block runs to the next item at the same indent, trimmed of trailing blank / comment-only lines."""
    try:
        first = next(i for i, ln in enumerate(lines) if re.match(r"labels:\s*(#.*)?$", ln))
    except StopIteration:
        return None
    starts, indent = [], None
    for i in range(first + 1, len(lines)):
        ln = lines[i]
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = re.match(r"(\s*)- ", ln)
        if indent is None:
            if not m:
                return None
            indent = len(m.group(1))
        if m and len(m.group(1)) == indent:
            starts.append(i)
        elif len(ln) - len(ln.lstrip()) <= indent:
            break  # a top-level key (or anything not belonging to the list) ends it
        else:
            continue
    if not starts or indent is None:
        return None
    blocks = []
    for k, st in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        if k + 1 == len(starts):  # the last block stops where the list's content stops
            for i in range(st + 1, len(lines)):
                ln = lines[i]
                if ln.strip() and not ln.lstrip().startswith("#") and len(ln) - len(ln.lstrip()) <= indent:
                    end = i
                    break
        while end - 1 > st and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")
                                and len(lines[end - 1]) - len(lines[end - 1].lstrip()) <= indent):
            end -= 1
        blocks.append((st, end, indent))
    return blocks


def _splice(text: str, clip_id: str, t_us: int, fields: dict, new_entry: dict) -> str | None:
    """`text` with only the target entry's block replaced (or `new_entry` appended); None if it cannot be located."""
    lines = text.splitlines(keepends=True)
    blocks = _entry_blocks(lines)
    if blocks is None:
        return None
    parsed = []
    for st, end, indent in blocks:
        chunk = "".join(ln[indent:] if ln.strip() else ln for ln in lines[st:end])
        try:
            data = yaml.safe_load(chunk)
        except yaml.YAMLError:
            return None
        if not (isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict)):
            return None
        parsed.append(data[0])
    if len(parsed) != len(load_review_text(text)["labels"]):
        return None
    hits = [k for k, e in enumerate(parsed)
            if e.get("clip_id") == clip_id and abs(round(float(e["t_s"]) * 1e6) - t_us) < MATCH_US]
    if len(hits) > 1:
        return None

    def render(entry: dict, indent: int) -> list[str]:
        dumped = yaml.safe_dump([entry], sort_keys=False, allow_unicode=True, width=float("inf"))
        return [" " * indent + ln for ln in dumped.splitlines(keepends=True)]

    if hits:
        st, end, indent = blocks[hits[0]]
        entry = {**parsed[hits[0]], **fields}
        new_lines = render(entry, indent)
        if not lines[end - 1].endswith("\n") and end == len(lines):
            new_lines[-1] = new_lines[-1].rstrip("\n")
        return "".join(lines[:st] + new_lines + lines[end:])
    st, end, indent = blocks[-1]
    before = lines[:end]
    if before and not before[-1].endswith("\n"):
        before[-1] += "\n"
    return "".join(before + render(new_entry, indent) + lines[end:])


def load_review_text(text: str) -> dict:
    data = yaml.safe_load(text) or {}
    return {"reviewer": data.get("reviewer"), "labels": data.get("labels") or []}


def save_review_entry(review_path: str | Path, labels_dir: str | Path, clip_id: str, t_us: int, verdict: str | None,
                      note: str, corrected_coc: str, reviewer: str | None, *,
                      expected_review: dict | None = None) -> dict:
    """Set verdict / note / corrected_coc of one label. The file is read right before the write, so entries a person
    changed meanwhile are kept, and only the target entry's text block is replaced (or a new one appended): every
    other byte of the file stays as it was. If the block cannot be located, the whole file is rewritten from the
    parsed data (comments inside entries are lost) and a warning is logged. The write is atomic.
    If expected_review is supplied, reject a stale form before writing. Returns the saved entry."""
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError(f"verdict {verdict!r}, expected one of {sorted(VERDICTS)} or None")
    labels = labels_of(labels_dir)
    match = next((lab for lab in labels if lab[0] == clip_id and abs(lab[1] - t_us) < MATCH_US), None)
    if match is None:
        raise KeyError(f"no label for {clip_id} at {t_us} us in {labels_dir}")
    review_path = Path(review_path)
    original = _read_review_text(review_path)
    existing = _validate_review(original, review_path)
    if expected_review is not None:
        current = review_values(existing, clip_id, t_us)
        if current != expected_review:
            raise ReviewChanged(current)

    def commit(text: str) -> dict:
        if expected_review is not None:
            latest = _read_review_text(review_path)
            if latest != original:
                raise ReviewChanged(review_values(_validate_review(latest, review_path), clip_id, t_us))
        write_atomic(review_path, text)
        return _find(load_review(review_path), clip_id, t_us)

    fields = {"verdict": verdict, "note": note or "", "corrected_coc": corrected_coc or ""}
    if reviewer:
        fields["reviewer"] = reviewer
    new_entry = {"clip_id": clip_id, "t_s": round(t_us / 1e6, 2), "coc": match[2], **fields}
    if original is not None:
        spliced = _splice(original, clip_id, t_us, fields, new_entry)
        if spliced is not None:
            return commit(spliced)
        log.warning("%s: could not locate the entry block, rewriting the file from parsed data", review_path)
    entry = _find(existing, clip_id, t_us)
    if entry is None:
        entry = {"clip_id": clip_id, "t_s": round(t_us / 1e6, 2)}
        existing["labels"].append(entry)
    entry.update(fields)
    header = leading_comments(review_path) or HEADER  # a person's own comments stay as they wrote them
    return commit(review_template(labels, existing, header=header, keep_unmatched=True))
