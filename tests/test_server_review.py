import shutil

import pytest
import yaml

from tagdrive.coc.review import HEADER, load_review, review_for
from tagdrive.server.catalog import Catalog, DataError, NotFound
from tagdrive.server.review import save_review

OTHER = {"clip_id": "other_clip", "t_s": 3.0, "coc": "Other.", "verdict": "ok", "note": "keep me", "corrected_coc": ""}


@pytest.fixture
def ws(ui_ws, tmp_path):
    coc = tmp_path / "coc"
    shutil.copytree(ui_ws["cfg"].coc_dir, coc)
    cfg = ui_ws["cfg"].__class__(**{**ui_ws["cfg"].__dict__, "coc_dir": coc})
    return {**ui_ws, "cat": Catalog(cfg), "path": coc / ui_ws["run"] / "review.yaml"}


def test_creates_file_with_header(ws):
    assert not ws["path"].exists()
    e = save_review(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"], "wrong", "parallel car", "Follow the road.")
    assert e["verdict"] == "wrong" and e["coc"] == "Slow down for the car cutting in." and e["t_s"] == 2.5
    text = ws["path"].read_text(encoding="utf-8")
    assert text.startswith(HEADER)
    r = load_review(ws["path"])
    assert review_for(r, ws["clip_id"], ws["kf_us"]) == {
        "verdict": "wrong", "note": "parallel car", "corrected_coc": "Follow the road.", "reviewer": None}
    assert not ws["path"].with_suffix(".yaml.bak").exists()


def test_updates_entry_keeps_others_and_backs_up(ws):
    ws["path"].write_text(HEADER + yaml.safe_dump({"reviewer": "me", "labels": [
        OTHER, {"clip_id": ws["clip_id"], "t_s": 2.5, "coc": "Slow down for the car cutting in.", "verdict": None,
                "note": "", "corrected_coc": ""}]}, allow_unicode=True))
    before = ws["path"].read_text()
    save_review(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"], "ok", "", "")
    r = load_review(ws["path"])
    assert r["reviewer"] == "me" and len(r["labels"]) == 2
    assert next(e for e in r["labels"] if e["clip_id"] == "other_clip") == OTHER
    assert review_for(r, ws["clip_id"], ws["kf_us"])["verdict"] == "ok"
    assert ws["path"].with_suffix(".yaml.bak").read_text() == before


def test_null_verdict_clears(ws):
    save_review(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"], "ok", "x", "")
    save_review(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"], None, "x", "")
    assert review_for(load_review(ws["path"]), ws["clip_id"], ws["kf_us"]) is None


def test_bad_verdict_and_unknown_label(ws):
    with pytest.raises(ValueError):
        save_review(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"], "maybe", "", "")
    with pytest.raises(NotFound):
        save_review(ws["cat"], ws["run"], ws["clip_id"], 1_234_567, "ok", "", "")
    assert not ws["path"].exists()


def test_broken_file_is_not_overwritten(ws):
    ws["path"].write_text("labels:\n- {clip_id: a, t_s: 1.0, verdict: perhaps}\n")
    with pytest.raises(DataError):
        save_review(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"], "ok", "", "")
    assert "perhaps" in ws["path"].read_text()
