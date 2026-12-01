import pytest

from tagdrive.evaluate import LABEL_TEMPLATE, is_labeled, load_labels, save_human_labels

SEG = {"tag": "cut_in", "start_s": 1.0, "enter_s": 2.0, "end_s": 3.5, "cls": "car", "side": "left", "note": "x"}


def test_save_human_labels_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(LABEL_TEMPLATE.format(clip_id="c"))
    assert not is_labeled(p)
    save_human_labels(p, "c", [SEG, {"tag": "cut_in", "start_s": 5.0, "end_s": 6.0}])
    tags = load_labels(p)
    assert len(tags) == 2 and tags[0].attributes["side"] == "left" and tags[0].clip_id == "c"
    assert is_labeled(p)
    assert "# Definitions" in p.read_text()
    assert [x.name for x in tmp_path.iterdir()] == ["c.yaml"]


def test_save_human_labels_empty_list_means_no_cut_ins(tmp_path):
    p = tmp_path / "c.yaml"
    save_human_labels(p, "c", [])
    assert is_labeled(p) and load_labels(p) == []


@pytest.mark.parametrize("bad", [
    {"tag": "cut_in", "start_s": 3.0, "end_s": 2.0},
    {"tag": "cut_in", "start_s": 1.0},
    {"tag": "cut_in", "start_s": 1.0, "enter_s": 0.5, "end_s": 2.0},
    {"tag": "cut_in", "start_s": 1.0, "enter_s": 2.5, "end_s": 2.0},
])
def test_save_human_labels_rejects_bad_and_keeps_old_file(tmp_path, bad):
    p = tmp_path / "c.yaml"
    save_human_labels(p, "c", [SEG])
    before = p.read_text()
    with pytest.raises(ValueError):
        save_human_labels(p, "c", [SEG, bad])
    assert p.read_text() == before


def test_save_human_labels_keeps_existing_comment_block(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("# my edited definitions\n# second\nclip_id: c\nlabeled: false\nlabels: []\n")
    save_human_labels(p, "c", [SEG])
    assert p.read_text().startswith("# my edited definitions\n# second\nclip_id: c")
    assert "# Definitions" not in p.read_text()
