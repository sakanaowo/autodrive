from tagdrive.schema import Tag, read_jsonl, write_jsonl


def _tag(**kw):
    base = dict(
        clip_id="clip_a",
        tag="cut_in",
        start_s=3.8,
        end_s=8.3,
        confidence=0.82,
        source="cut_in_tracker@0.2.0",
        attributes={"track_id": 7, "side": "right", "extra": {"enter_s": 6.0}},
    )
    base.update(kw)
    return Tag(**base)


def test_jsonl_round_trip_keeps_tags_equal(tmp_path):
    tags = [_tag(), _tag(tag="ego.long.gentle_deceleration", attributes={})]
    path = tmp_path / "tags.jsonl"
    write_jsonl(tags, path)
    assert read_jsonl(path) == tags


def test_jsonl_writes_one_line_per_tag(tmp_path):
    path = tmp_path / "tags.jsonl"
    write_jsonl([_tag(), _tag()], path)
    assert len(path.read_text().splitlines()) == 2


def test_reading_empty_file_returns_empty_list(tmp_path):
    path = tmp_path / "tags.jsonl"
    path.write_text("")
    assert read_jsonl(path) == []
