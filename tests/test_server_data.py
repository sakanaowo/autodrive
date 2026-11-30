import pytest

from tagdrive.server import data
from tagdrive.server.catalog import Catalog, NotFound


@pytest.fixture(scope="module")
def ws(ui_ws):
    return {**ui_ws, "cat": Catalog(ui_ws["cfg"])}


def test_timeline_from_run(ws):
    tl = data.timeline(ws["cat"], ws["clip_id"], ws["run"])
    assert tl["camera"] == "CAM_P_F"
    assert len(tl["frame_t"]) == 300 and tl["frame_t"][0] == 0.0
    assert tl["frame_t"][1] == pytest.approx(1 / 30, abs=1e-4)
    assert len(tl["speed"]["t"]) == len(tl["speed"]["v"]) > 90
    assert tl["speed"]["v"][50] == pytest.approx(10.0, abs=0.2)
    ego = tl["ego"]
    assert ego["x"][0] == 0.0 and ego["y"][0] == 0.0 and len(ego["x"]) == len(ego["t"])
    assert ego["x"][10] == pytest.approx(10.0, abs=0.3) and abs(ego["y"][10]) < 0.1  # east at 10 m/s
    assert abs(ego["heading_deg"][-1]) < 0.5
    assert tl["meta_action"] and {"tag", "start_s", "end_s"} <= set(tl["meta_action"][0])
    assert tl["cut_in"] == [{"start_s": 2.5, "end_s": 6.0, "track_id": 2, "side": "right", "enter_s": 4.0,
                            "confidence": 0.9, "source": "t@0"}]
    assert type(tl["cut_in"][0]["start_s"]) is float
    assert tl["window"] == pytest.approx([2.0, tl["frame_t"][-1] - 6.0], abs=1e-3)  # frame_t rounded to 0.1 ms
    assert tl["keyframes_source"] == "run"
    ok = [k for k in tl["keyframes"] if k["status"] == "ok"]
    assert [k["t_us"] for k in ok] == [ws["kf_us"]] and ok[0]["has_label"]


def test_timeline_without_run_computes_keyframes(ws):
    tl = data.timeline(ws["cat"], ws["clip_id"])
    assert tl["keyframes_source"] == "computed"
    assert [k["t_us"] for k in tl["keyframes"] if k["status"] == "ok"] == [ws["kf_us"]]


def test_tracks_columnar_on_clip_axis(ws):
    tr = data.tracks(ws["cat"], ws["clip_id"])
    assert tr["available"]
    by_id = {t["id"]: t for t in tr["tracks"]}
    assert set(by_id) == {1, 2}
    t2 = by_id[2]
    assert t2["cls"] == "suv" and t2["t"][0] == pytest.approx(2.0)
    assert len(t2["t"]) == len(t2["frame"]) == len(t2["box"]) == len(t2["y_lat"]) == 180
    assert t2["box"][0] == [900, 700, 1100, 850]
    assert tr["lane"]["left_m"] == [1.7, 1.8] and tr["lane"]["t"] == [0.0, 5.0]


def test_tracks_missing_is_empty(ws, tmp_path):
    cfg = ws["cfg"].__class__(**{**ws["cfg"].__dict__, "cut_in_dir": tmp_path})
    tr = data.tracks(Catalog(cfg), ws["clip_id"])
    assert tr == {"available": False, "tracks": [], "lane": None}


def test_keyframe_detail(ws):
    d = data.keyframe_detail(ws["cat"], ws["run"], ws["clip_id"], ws["kf_us"])
    lab = d["label"]
    assert lab["coc"] == "Slow down for the car cutting in."
    assert len(lab["frames"]) == 16 and {"file", "t_us", "frame_idx"} <= set(lab["frames"][0])
    assert lab["usage"]["cost_usd"] > 0 and lab["extra"]["model"]
    roles = [m["role"] for m in lab["prompt"]]
    assert roles[0] == "system"
    assert all(m["content"] is None for m in lab["prompt"] if m["m_type"] == "video")
    assert set(d["validation"]) == {"1", "2", "3"}
    assert d["validation"]["3"]["evaluation"]["causal_evidence_score"] == 0.75
    assert d["validation"]["1"]["ok"] and len(d["validation"]["1"]["frame_times_us"]) == 4
    c = d["sample_c"]
    assert c["meta"]["cot"] == lab["coc"]
    assert len(c["action"]) == 64 and len(c["action"][0]) == 2
    assert len(c["history_xyz"]) == 16 and len(c["future_xyz"]) == 64
    assert d["review"] is None
    assert d["keyframe"]["t_us"] == ws["kf_us"]


def test_keyframe_detail_unlabeled_keyframe(ws):
    kfs = data.timeline(ws["cat"], ws["clip_id"], ws["run"])["keyframes"]
    off = next(k for k in kfs if k["status"] != "ok")
    d = data.keyframe_detail(ws["cat"], ws["run"], ws["clip_id"], off["t_us"])
    assert d["label"] is None and d["sample_c"] is None
    assert d["validation"] == {"1": None, "2": None, "3": None}


def test_keyframe_detail_unknown_time(ws):
    with pytest.raises(NotFound):
        data.keyframe_detail(ws["cat"], ws["run"], ws["clip_id"], 1_234_567)


def test_note_read_only_inside_vault(ws):
    cfg = ws["cfg"]
    assert data.note(cfg, "04 - Notes/Dataset/A. Clip chuẩn.md").startswith("# A")
    for bad in ("../secret.txt", "/etc/passwd", "04 - Notes/../../secret.txt", "04 - Notes/Dataset/x.txt"):
        with pytest.raises(ValueError):
            data.note(cfg, bad)
    with pytest.raises(NotFound):
        data.note(cfg, "04 - Notes/Dataset/missing.md")


def test_vault_file_by_name(ws):
    cfg = ws["cfg"]
    assert data.vault_file(cfg, "pic.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(NotFound):
        data.vault_file(cfg, "secret.txt")
    with pytest.raises(ValueError):
        data.vault_file(cfg, "../secret.txt")


def test_label_parts_reads_both_label_kinds():
    from tagdrive.server.data import label_parts

    sentence = {"ego_behavior_schema": {"effect_on_ego_behavior": "Keep lane."}}
    assert label_parts(sentence) == ("Keep lane.", None)
    decision = {"longitudinal": "Yield (agent right-of-way)", "lateral": "None", "lateral_direction": "none"}
    comps = [{"category": "Critical objects", "description": "SUV cutting in from the right", "uncertainty": "low"}]
    structured = {"driving_decision": decision, "critical_components": comps, **sentence}
    assert label_parts(structured) == ("Keep lane.", {"driving_decision": decision, "critical_components": comps})
