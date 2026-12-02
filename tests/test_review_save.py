import pytest
import yaml

from tagdrive.coc.review import HEADER, load_review, review_for, review_template, save_review_entry

CLIP = "clipA"


def make_labels_dir(root, times):
    for t in times:
        d = root / CLIP
        d.mkdir(parents=True, exist_ok=True)
        (d / f"cot_{t}.yaml").write_text(yaml.safe_dump(
            {"event_start_timestamp": t, "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": f"s{t}"}}}))
    return root


@pytest.fixture
def setup(tmp_path):
    labels_dir = make_labels_dir(tmp_path / "labels", [2_000_000, 5_000_000])
    review = tmp_path / "review.yaml"
    review.write_text(HEADER + yaml.safe_dump({"reviewer": "me", "labels": [
        {"clip_id": CLIP, "t_s": 2.0, "coc": "s2000000", "verdict": "ok", "note": "good", "corrected_coc": "mine"},
        {"clip_id": CLIP, "t_s": 5.0, "coc": "s5000000", "verdict": None, "note": "", "corrected_coc": ""}]},
        sort_keys=False, allow_unicode=True))
    return labels_dir, review


@pytest.mark.parametrize("existing", [True, False], ids=["splice", "new-file"])
def test_save_review_entry_keeps_long_note_on_one_line(setup, existing):
    labels_dir, review = setup
    if not existing:
        review = review.with_name("new_review.yaml")
    note = ("The front camera shows the nearby vehicle slowing before entering the lane. " * 3).strip()
    save_review_entry(review, labels_dir, CLIP, 5_000_000, "ok", note, "", None)

    assert f"  note: {note}" in review.read_text(encoding="utf-8").splitlines()
    assert review_for(load_review(review), CLIP, 5_000_000)["note"] == note


def test_save_review_entry_changes_only_that_entry(setup):
    labels_dir, review = setup
    saved = save_review_entry(review, labels_dir, CLIP, 5_000_000, "wrong", "bad turn", "fixed", "web")
    assert saved["verdict"] == "wrong" and saved["reviewer"] == "web"
    text = review.read_text()
    assert text.startswith(HEADER)
    data = load_review(review)
    assert data["reviewer"] == "me"
    first, second = data["labels"]
    assert (first["verdict"], first["note"], first["corrected_coc"]) == ("ok", "good", "mine")
    assert "reviewer" not in first
    assert (second["verdict"], second["note"], second["corrected_coc"], second["reviewer"]) == \
        ("wrong", "bad turn", "fixed", "web")
    assert review_for(data, CLIP, 5_000_000)["reviewer"] == "web"
    assert review_for(data, CLIP, 2_000_000)["reviewer"] == "me"


def test_save_review_entry_reads_latest_file(setup):
    labels_dir, review = setup
    save_review_entry(review, labels_dir, CLIP, 2_000_000, "ok", "", "", None)  # an earlier read is now stale
    stale = load_review(review)
    hand = yaml.safe_load(review.read_text())
    hand["labels"][0]["note"] = "edited by hand"
    review.write_text(HEADER + yaml.safe_dump(hand, sort_keys=False, allow_unicode=True))
    save_review_entry(review, labels_dir, CLIP, 5_000_000, "unsure", "", "", None)
    assert stale["labels"][0]["note"] == ""
    assert load_review(review)["labels"][0]["note"] == "edited by hand"


def test_save_review_entry_rejects_bad_verdict_and_unknown_keyframe(setup):
    labels_dir, review = setup
    before = review.read_text()
    with pytest.raises(ValueError):
        save_review_entry(review, labels_dir, CLIP, 5_000_000, "maybe", "", "", None)
    with pytest.raises(KeyError):
        save_review_entry(review, labels_dir, CLIP, 9_000_000, "ok", "", "", None)
    assert review.read_text() == before


def test_save_review_entry_clears_verdict_with_none_and_creates_file(tmp_path):
    labels_dir = make_labels_dir(tmp_path / "labels", [2_000_000])
    review = tmp_path / "new" / "review.yaml"
    review.parent.mkdir()
    save_review_entry(review, labels_dir, CLIP, 2_000_000, None, "later", "", "web")
    e = load_review(review)["labels"][0]
    assert e["verdict"] is None and e["note"] == "later"


def test_review_template_keeps_entry_reviewer():
    existing = {"reviewer": "me", "labels": [{"clip_id": CLIP, "t_s": 2.0, "verdict": "ok", "reviewer": "web"}]}
    text = review_template([(CLIP, 2_000_000, "s", None)], existing)
    assert yaml.safe_load(text)["labels"][0]["reviewer"] == "web"


def test_save_review_entry_keeps_entries_without_label(setup):
    labels_dir, review = setup
    data = yaml.safe_load(review.read_text())
    orphan = {"clip_id": CLIP, "t_s": 9.0, "coc": "old", "verdict": "wrong", "note": "n", "corrected_coc": "c",
              "reviewer": "bob"}
    data["labels"].append(orphan)
    review.write_text(HEADER + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    save_review_entry(review, labels_dir, CLIP, 5_000_000, "ok", "", "", None)
    assert load_review(review)["labels"][-1] == orphan


def test_save_review_entry_keeps_own_header(setup):
    labels_dir, review = setup
    review.write_text("# my own notes\n# line 2\n" + review.read_text().replace(HEADER, ""))
    save_review_entry(review, labels_dir, CLIP, 5_000_000, "ok", "", "", None)
    assert review.read_text().startswith("# my own notes\n# line 2\nreviewer:")


RAW = HEADER + """reviewer: me
labels:
- clip_id: clipA
  t_s: 2.0   # keep this comment
  coc: 'quoted "odd" sentence'
  extra_key: [1,   2]
  verdict: ok
  note: "good"
  corrected_coc: ''

- clip_id: clipA
  t_s: 5.0
  coc: s5000000
  mine: keep-me   # target's own key
  verdict: null
  note: ''
  corrected_coc: ''
"""


def _raw_setup(tmp_path):
    labels_dir = make_labels_dir(tmp_path / "labels", [2_000_000, 5_000_000, 8_000_000])
    review = tmp_path / "review.yaml"
    review.write_text(RAW)
    return labels_dir, review


def test_splice_leaves_other_entries_byte_identical(tmp_path):
    labels_dir, review = _raw_setup(tmp_path)
    save_review_entry(review, labels_dir, CLIP, 5_000_000, "wrong", "n", "fix", "web")
    text = review.read_text()
    first_block = RAW[:RAW.index("- clip_id: clipA\n  t_s: 5.0")]
    assert text.startswith(first_block)  # header, reviewer, first entry (comment, odd quoting, blank line) untouched
    second = load_review(review)["labels"][1]
    assert second["verdict"] == "wrong" and second["corrected_coc"] == "fix"
    assert second["mine"] == "keep-me"  # the target's own unknown key survives


def test_splice_appends_a_new_entry(tmp_path):
    labels_dir, review = _raw_setup(tmp_path)
    save_review_entry(review, labels_dir, CLIP, 8_000_000, "ok", "", "", "web")
    text = review.read_text()
    assert text.startswith(RAW)
    data = load_review(review)["labels"]
    assert len(data) == 3 and data[2]["t_s"] == 8.0 and data[2]["verdict"] == "ok" and data[2]["coc"] == "s8000000"
