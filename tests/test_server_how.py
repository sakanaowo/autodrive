import yaml

from tagdrive.server.catalog import Catalog
from tagdrive.server.graph import graph_dict
from tagdrive.server.how import fill_params, lookup


def _params(g, node_id, no):
    n = next(x for x in g["nodes"] if x["id"] == node_id)
    s = next(x for x in n["steps"] if x["no"] == no)
    return {p["source"]: p for p in s["how"]["params"]}


def test_prep_values_come_from_the_clip(ui_ws):
    g = fill_params(graph_dict(), Catalog(ui_ws["cfg"]), ui_ws["clip_id"])
    p = _params(g, "prep", "4")
    assert p["prep.camera_gap_factor"]["value"] == "1.5" and p["prep.camera_gap_factor"]["from"] == "meta.json của clip"
    assert _params(g, "prep", "3")["=18 s"]["value"] == "18 s"
    assert _params(g, "kf_select", "5")["coc.merge_keyframes_s"]["value"] is not None


def test_cut_in_values_from_tracker_run(ui_ws, tmp_path):
    src = {"cut_in": yaml.safe_load("ground_z: 0.003\nconfig: {min_in_s: 0.8, classes: [car, bus]}")}
    assert lookup(src, "cut_in.config.min_in_s") == ("0.8", "run.yaml của tracker")
    assert lookup(src, "cut_in.config.classes")[0] == "car, bus"
    assert lookup(src, "cut_in.ground_z")[0] == "0.003"
    assert lookup(src, "cut_in.config.missing")[0] is None
    assert lookup({}, "prep.pos_std_max_m")[0] is None


def test_graph_route_has_values(ui_ws):
    from fastapi.testclient import TestClient

    from tagdrive.server.app import create_app

    c = TestClient(create_app(ui_ws["cfg"]), base_url="http://127.0.0.1")
    g = c.get(f"/api/graph?clip={ui_ws['clip_id']}").json()
    assert _params(g, "prep", "4")["prep.pos_std_max_m"]["value"] == "0.1"


def test_vlm_values_from_the_run(ui_ws):
    g = fill_params(graph_dict(), Catalog(ui_ws["cfg"]), ui_ws["clip_id"], ui_ws["run"])
    p = _params(g, "coc_label", "2")
    assert p["run.model"]["value"] == "gpt-6.1-terra" and p["run.model"]["from"] == "run.yaml của lần chạy VLM"
    assert _params(g, "coc_label", "1")["coc.history_s"]["value"] == "2.0"
