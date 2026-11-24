import pytest
import yaml

from tagdrive.coc.review import load_review, review_for, review_template

REVIEW = """
reviewer: sakana
labels:
  - clip_id: clipA
    t_s: 2.20
    coc: "x"
    verdict: wrong
    note: "parallel curve, no cut-in"
    corrected_coc: "Follow the curve."
  - clip_id: clipA
    t_s: 5.5
    verdict: null
  - clip_id: clipB
    t_s: 2.0
    verdict: ok
    note: ""
    corrected_coc: ""
"""


def _write(tmp_path, text=REVIEW):
    p = tmp_path / "review.yaml"
    p.write_text(text)
    return p


def test_load_and_match_by_clip_and_time(tmp_path):
    rv = load_review(_write(tmp_path))
    assert review_for(rv, "clipA", 2_200_000) == {"verdict": "wrong", "note": "parallel curve, no cut-in",
                                                  "corrected_coc": "Follow the curve.", "reviewer": "sakana"}
    assert review_for(rv, "clipA", 2_230_000)["verdict"] == "wrong"  # within 50 ms
    assert review_for(rv, "clipB", 2_000_000) == {"verdict": "ok", "note": None, "corrected_coc": None,
                                                  "reviewer": "sakana"}


def test_not_reviewed_is_none(tmp_path):
    rv = load_review(_write(tmp_path))
    assert review_for(rv, "clipA", 5_500_000) is None  # verdict null
    assert review_for(rv, "clipA", 9_000_000) is None  # not listed
    assert review_for(load_review(tmp_path / "missing.yaml"), "clipA", 2_200_000) is None


def test_bad_verdict_is_rejected(tmp_path):
    p = _write(tmp_path, "labels:\n  - {clip_id: c, t_s: 1.0, verdict: maybe}\n")
    with pytest.raises(ValueError, match="maybe"):
        load_review(p)


def test_template_lists_labels_and_keeps_existing_entries(tmp_path):
    labels = [("clipA", 2_200_000, "Adjust speed."), ("clipA", 5_500_000, "Keep distance."), ("clipC", 1_000_000, "Go.")]
    text = review_template(labels, load_review(_write(tmp_path)), reviewer="sakana")
    data = yaml.safe_load(text)
    assert data["reviewer"] == "sakana"
    got = {(e["clip_id"], e["t_s"]): e for e in data["labels"]}
    assert set(got) == {("clipA", 2.2), ("clipA", 5.5), ("clipC", 1.0)}
    assert got[("clipA", 2.2)]["verdict"] == "wrong" and got[("clipA", 2.2)]["coc"] == "Adjust speed."
    assert got[("clipC", 1.0)]["verdict"] is None and got[("clipC", 1.0)]["corrected_coc"] == ""
    assert text.startswith("# Human review of CoC labels")
