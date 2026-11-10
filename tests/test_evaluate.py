import pytest

from tagdrive.evaluate import evaluate, load_labels, temporal_iou
from tagdrive.schema import Tag


def tag(start, end, name="cut_in", clip="c1", **attrs):
    return Tag(clip, name, start, end, 0.9, "x@1", attrs)


def test_temporal_iou():
    assert temporal_iou(0, 4, 2, 6) == pytest.approx(2 / 6)
    assert temporal_iou(0, 1, 2, 3) == 0.0


def test_perfect_prediction():
    r = evaluate([tag(1, 5)], [tag(1, 5)])
    assert (r.tp, r.fp, r.fn) == (1, 0, 0)
    assert r.precision == 1.0 and r.recall == 1.0
    assert r.matches[0].d_start == 0.0 and r.matches[0].d_end == 0.0


def test_unmatched_prediction_and_label_count_as_fp_and_fn():
    r = evaluate([tag(10, 12)], [tag(1, 5)])
    assert (r.tp, r.fp, r.fn) == (0, 1, 1)
    assert r.precision == 0.0 and r.recall == 0.0


def test_one_label_matches_at_most_one_prediction():
    r = evaluate([tag(1, 5), tag(2, 5)], [tag(1, 5)])
    assert (r.tp, r.fp, r.fn) == (1, 1, 0)
    assert r.matches[0].pred.start_s == 1  # best overlap wins


def test_small_overlap_below_threshold_is_not_a_match():
    r = evaluate([tag(4.8, 10)], [tag(0, 5)], min_tiou=0.1)
    assert (r.tp, r.fp, r.fn) == (0, 1, 1)


def test_different_tag_or_clip_never_match():
    r = evaluate([tag(1, 5, name="other"), tag(1, 5, clip="c2")], [tag(1, 5)])
    assert (r.tp, r.fp, r.fn) == (0, 2, 1)


def test_timing_errors_are_prediction_minus_label():
    r = evaluate([tag(1.5, 4.0, enter_s=3.0)], [tag(1.0, 5.0, enter_s=2.5)])
    m = r.matches[0]
    assert m.d_start == pytest.approx(0.5)
    assert m.d_end == pytest.approx(-1.0)
    assert m.d_enter == pytest.approx(0.5)


def test_missing_enter_gives_no_enter_error():
    r = evaluate([tag(1, 5)], [tag(1, 5)])
    assert r.matches[0].d_enter is None


def test_precision_recall_undefined_without_predictions_or_labels():
    r = evaluate([], [])
    assert r.precision is None and r.recall is None


def test_labels_load_from_yaml(tmp_path):
    p = tmp_path / "c1.yaml"
    p.write_text(
        "clip_id: c1\n"
        "labels:\n"
        "  - {tag: cut_in, start_s: 0.9, enter_s: 6.0, end_s: 8.5, cls: car, side: right, note: suv}\n"
        "  - {tag: cut_in, start_s: 4.0, end_s: 5.3}\n"
    )
    labels = load_labels(p)
    assert [(g.clip_id, g.tag, g.start_s, g.end_s) for g in labels] == [("c1", "cut_in", 0.9, 8.5), ("c1", "cut_in", 4.0, 5.3)]
    assert labels[0].attributes == {"enter_s": 6.0, "cls": "car", "side": "right", "note": "suv"}
    assert labels[0].source == "human"


def test_label_with_end_before_start_is_rejected(tmp_path):
    p = tmp_path / "c1.yaml"
    p.write_text("clip_id: c1\nlabels:\n  - {tag: cut_in, start_s: 5, end_s: 4}\n")
    with pytest.raises(ValueError, match="end_s"):
        load_labels(p)
