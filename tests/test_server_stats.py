import shutil

import pytest
import yaml

from tagdrive.server.catalog import Catalog
from tagdrive.server.graph import NODES
from tagdrive.server.stats import node_stats


@pytest.fixture(scope="module")
def ws(ui_ws):
    return {**ui_ws, "cat": Catalog(ui_ws["cfg"])}


def _with_review(ws, tmp_path, verdict):
    coc = tmp_path / "coc"
    shutil.copytree(ws["cfg"].coc_dir, coc)
    (coc / ws["run"] / "review.yaml").write_text(yaml.safe_dump({"reviewer": "me", "labels": [
        {"clip_id": ws["clip_id"], "t_s": ws["kf_us"] / 1e6, "coc": "x", "verdict": verdict, "note": "", "corrected_coc": ""}]}))
    cfg = ws["cfg"].__class__(**{**ws["cfg"].__dict__, "coc_dir": coc})
    return Catalog(cfg)


def test_every_node_has_stats(ws):
    st = node_stats(ws["cat"], ws["clip_id"], ws["run"])
    assert set(st) == {n.id for n in NODES}
    for s in st.values():
        assert s["status"] in {"done", "missing", "error", "todo"}
        assert isinstance(s["lines"], list)
    assert st["vqa"]["status"] == "todo" and st["split"]["status"] == "todo"


def test_clip_side_numbers(ws):
    st = node_stats(ws["cat"], ws["clip_id"], ws["run"])
    assert st["raw"]["lines"] == ["2 camera, 300 ảnh mỗi camera", "dài 10.0 s"]
    assert st["prep"]["steps"]["2"]["text"] == "2 camera"
    assert st["prep"]["steps"]["1"]["text"] == "clip dài 10.0 s"
    assert st["prep"]["steps"]["3"]["text"] == "bộ có hiệu lực từ 28/02/2026"
    assert st["prep"]["steps"]["4"]["text"].endswith("~100 Hz")
    assert set(st["a_to_b"]["steps"]) == {str(i) for i in range(1, 9)}
    assert st["prep"]["steps"]["5"]["text"].endswith("đoạn lỗi")
    n_b = int(st["a_to_b"]["steps"]["8"]["text"].split()[0])
    assert n_b > 0 and st["sample_b"]["lines"][0].startswith(f"{n_b} mẫu")


def test_a_to_c_steps_from_run(ws):
    a = node_stats(ws["cat"], ws["clip_id"], ws["run"])["a_to_c"]
    assert a["status"] == "done"
    s = a["steps"]
    assert s["0"]["text"] == "1 cut-in"
    assert s["2"]["text"].endswith(", 1 dùng")
    assert s["3"]["text"] == "1 × 16 ảnh"
    assert s["4"]["text"].startswith("1 câu, $")
    assert s["5"]["text"] == "3 lượt, thấp nhất 0.70"
    # not reviewed yet: the machine asks for a look, it never says right or wrong
    assert s["6"]["text"] == "0/1 đã duyệt" and s["6"]["warn"] and not s["6"]["bad"]
    assert a["badge"] == "1 cần người xem" and a["badge_kind"] == "warn" and a["callout"] is None
    assert a["lines"][0].startswith("1 keyframe → 1 câu CoC, $")


def test_wrong_review_is_reported_as_the_reviewers_verdict(ws, tmp_path):
    st = node_stats(_with_review(ws, tmp_path, "wrong"), ws["clip_id"], ws["run"])
    a = st["a_to_c"]
    assert a["steps"]["6"] == {"text": "1/1 đã duyệt; người duyệt chấm 1 sai", "bad": False, "warn": False}
    assert a["badge"] == "người duyệt: 1 sai" and a["badge_kind"] == "info"
    assert "0.70" in a["callout"] and "người duyệt chấm 1 sai/1" in a["callout"] and a["callout_step"] == "6"
    assert st["sample_c"]["badge"] is None
    assert st["sample_c"]["lines"] == ["1 mẫu C", "người duyệt: 0 đúng, 1 sai; 0 chưa duyệt"]


def test_unreviewed_disagreement_with_the_tracker_asks_for_a_look(ws, tmp_path):
    import dataclasses

    from tagdrive.server.catalog import Catalog

    cut = tmp_path / "cut_in"
    (cut / ws["clip_id"]).mkdir(parents=True)
    (cut / ws["clip_id"] / "tags.jsonl").write_text("")  # tracker: no cut-in, the sentence says "cutting in"
    cat = Catalog(dataclasses.replace(ws["cat"].cfg, cut_in_dir=cut))
    a = node_stats(cat, ws["clip_id"], ws["run"])["a_to_c"]
    assert a["steps"]["6"]["warn"] and a["badge_kind"] == "warn"
    assert "Máy không biết bên nào đúng" in a["callout"]


def test_without_run_a_to_c_is_missing_but_shows_clip_steps(ws):
    st = node_stats(ws["cat"], ws["clip_id"], None)
    a = st["a_to_c"]
    assert a["status"] == "missing"
    assert a["steps"]["0"]["text"] == "1 cut-in" and "dùng" in a["steps"]["2"]["text"]
    assert "4" not in a["steps"]
    assert st["sample_c"]["status"] == "missing"
