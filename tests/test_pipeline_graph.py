import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from tagdrive.pipeline.graph import DATA_NODES, TRAINING, pipeline_graph
from tagdrive.pipeline.steps import STEPS
from tagdrive.server.app import create_app


def test_nodes_and_lanes():
    graph = pipeline_graph()
    assert graph["lanes"] == [
        {"id": "phase0"}, {"id": "preprocess"}, {"id": "phase1"}, {"id": "phase2"},
    ]
    assert graph["sinks"] == [{"lane": "phase1"}, {"lane": "phase2"}]
    assert [node["id"] for node in graph["nodes"]] == list(DATA_NODES)
    assert {node["id"]: node["lane"] for node in graph["nodes"]} == {
        "raw": "preprocess", "T1": "preprocess", "T2": "preprocess", "T3": "preprocess",
        "T3e": "preprocess", "P1.1": "phase1", "P1.2": "phase1",
        "E1": "phase1", "P2.1": "phase2", "P2.2": "phase2", "P2.3": "phase2",
        "P2.4": "phase2", "P2.5": "phase2", "E2": "phase2",
    }
    nodes = {node["id"]: node for node in graph["nodes"]}
    kinds = {"raw": "source", "E1": "export", "E2": "export"}
    costs = {"P2.2": "api", "P2.3": "api", "T3e": "human", "P2.4": "human"}
    for node_id, node in nodes.items():
        assert set(node) == {"id", "lane", "kind", "cost", "per_clip", "modes", "metrics", "checks"}
        assert node["kind"] == kinds.get(node_id, "step")
        assert node["cost"] == costs.get(node_id, "")
        assert node["metrics"] and len(node["metrics"]) == len(set(node["metrics"]))
        assert all(set(check) == {"key", "op", "threshold", "unit", "params"} for check in node["checks"])
    assert all(set(node["modes"]) == {"full", "smoke"} for node in nodes.values())
    for node_id in ("E1", "E2"):
        assert nodes[node_id]["metrics"] == ["samples_ready", "clips", "skipped", "est_size_mb", "exports"]


def test_edges():
    graph = pipeline_graph()
    assert {(edge["source"], edge["target"]) for edge in graph["edges"]} == {
        ("raw", "T1"), ("raw", "T3"),
        ("T1", "T2"), ("T1", "P1.1"), ("T1", "P2.1"),
        ("T1", "P2.2"), ("T1", "P2.3"), ("T1", "P2.5"),
        ("T2", "P2.1"), ("T2", "P2.2"),
        ("T3", "T3e"), ("T3", "P2.1"),
        ("P1.1", "P1.2"), ("P1.2", "E1"), ("P2.1", "P2.2"),
        ("P2.2", "P2.3"), ("P2.2", "P2.4"), ("P2.2", "P2.5"),
        ("P2.3", "P2.4"), ("P2.4", "P2.5"), ("P2.5", "E2"),
    }


def test_canvas_edge_fixture_matches_pipeline():
    path = Path(__file__).resolve().parents[1] / "web" / "src" / "canvas" / "edges.fixture.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    pairs = {(edge["source"], edge["target"]) for edge in fixture}
    assert len(pairs) == len(fixture)
    assert pairs == {(edge["source"], edge["target"]) for edge in pipeline_graph()["edges"]}


def test_no_training():
    graph = pipeline_graph()
    assert TRAINING.isdisjoint(node["id"] for node in graph["nodes"])
    assert TRAINING.isdisjoint(endpoint for edge in graph["edges"] for endpoint in edge.values())


def test_p2_1_graph_lists_keyframe_outcomes():
    node = next(node for node in pipeline_graph()["nodes"] if node["id"] == "P2.1")
    assert set(node["metrics"]) == {"keyframes", "dropped.outside_window", "dropped.invalid_sample", "dropped.frames"}


def test_p1_2_graph_uses_phase1_loss_token_count():
    from tagdrive.train.constants import PHASE1_LOSS_TOKENS

    node = next(node for node in pipeline_graph()["nodes"] if node["id"] == "P1.2")
    assert node["checks"][0]["threshold"] == PHASE1_LOSS_TOKENS == 130


def test_panel_step_artifacts_match_pipeline_steps():
    path = Path(__file__).resolve().parents[1] / "web" / "src" / "panel" / "steps.json"
    # Pipeline descriptions are used by the CLI. The panel refers to bilingual keys.
    artifact_keys = {
        "`raw/<clip>`: JPG 8 camera, NAV, calibration": "all_raw_cameras",
        "egomotion của T1": "t1_egomotion",
        "`raw/<clip>`: `CAM_P_F`, LiDAR, calibration": "cut_in_raw_inputs",
        "weights YOLO11s": "yolo_weights",
        "`tags.jsonl` của T3": "t3_tags",
        "nhãn cut-in do người gán (`human_labels/`)": "human_cut_in_labels",
        "`meta.json` của T1, mọi clip": "t1_clip_metadata",
        "clip chuẩn T1, mọi clip": "t1_clips",
        "`split.json` của T4 (mode full)": "t4_split",
        "mẫu của P1.1": "p11_sample",
        "điểm tự kiểm của P2.3": "p23_scores",
        "processor Qwen3-VL-8B (`data/hf`)": "vlm_processor",
        "clip chuẩn T1": "t1_clips",
        "meta-action T2": "t2_meta_actions",
        "tag cut-in T3": "t3_cut_in_tags",
        "keyframe P2.1": "p21_keyframes",
        "16 ảnh `CAM_P_F` (2 Hz)": "front_camera_images",
        "meta-action dạng chữ": "meta_action_text",
        "prompt CoC có cấu trúc": "structured_coc_prompt",
        "câu CoC của P2.2": "p22_traces",
        "cùng bộ ảnh": "p22_images",
        "câu CoC P2.2": "p22_traces",
        "kết quả duyệt P2.4": "p24_review",
        "pack/ (smoke)": "smoke_pack",
    }

    def panel_artifact(item):
        if item in artifact_keys:
            return f"artifact.{artifact_keys[item]}"
        machine_paths = {
            "`configs/prep.yaml`": "configs/prep.yaml",
            "`configs/cut_in.yaml`": "configs/cut_in.yaml",
            "`configs/coc.yaml`": "configs/coc.yaml",
        }
        if item in machine_paths:
            return machine_paths[item]
        assert "`" not in item and item.isascii(), f"Unmapped pipeline artifact: {item!r}"
        return item

    assert json.loads(path.read_text(encoding="utf-8")) == {
        step.id: {"inputs": [panel_artifact(item) for item in step.inputs],
                  "outputs": [panel_artifact(item) for item in step.outputs]}
        for step in STEPS if step.id not in TRAINING
    }


def test_panel_artifact_labels_exist_in_both_languages():
    src = Path(__file__).resolve().parents[1] / "web" / "src"
    panel = json.loads((src / "panel" / "steps.json").read_text(encoding="utf-8"))
    keys = {
        item for step in panel.values() for artifacts in step.values()
        for item in artifacts if item.startswith("artifact.")
    }
    assert keys
    for lang in ("vi", "en"):
        text = (src / "i18n" / f"{lang}.ts").read_text(encoding="utf-8")
        translated = set(re.findall(r'^\s*"(?P<key>artifact\.[^"]+)"\s*:', text, re.MULTILINE))
        assert keys <= translated, f"{lang} is missing: {sorted(keys - translated)}"


def test_get_pipeline(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/pipeline")

    assert response.status_code == 200
    assert len(response.json()["nodes"]) == 14
    assert response.json() == pipeline_graph()


def test_graph_reads_prep_thresholds_per_request(tmp_path, monkeypatch):
    config = tmp_path / "prep.yaml"
    monkeypatch.setattr("tagdrive.pipeline.graph.PREP_CONFIG", config)
    client = TestClient(create_app(tmp_path))
    for threshold in (0.14, 0.26):
        config.write_text(f"pos_std_max_m: {threshold}\n", encoding="utf-8")
        response = client.get("/api/pipeline")
        assert response.status_code == 200
        t1 = next(node for node in response.json()["nodes"] if node["id"] == "T1")
        nav = next(check for check in t1["checks"] if check["key"] == "nav_poor")
        assert nav["params"]["pos_std_max_m"] == threshold
