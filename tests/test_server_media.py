import pytest
import yaml
from fastapi.testclient import TestClient

from helpers import CLIP_ID
from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.server.app import create_app

BASE = f"/api/runs/{RUN_ID}/clips/{CLIP_ID}"


@pytest.fixture
def client(server_run):
    data_root, _ = server_run
    return TestClient(create_app(data_root))


def _width(content: bytes) -> int:
    import cv2
    import numpy as np
    return cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR).shape[1]


def test_frame_by_time_is_resized_jpeg_and_cached(client, server_run):
    _, run = server_run
    r = client.get(f"{BASE}/frame", params={"camera": "CAM_P_F", "t": 3.0, "w": 480})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert _width(r.content) == 480
    assert list((run.path / ".web" / "cache" / "frames" / CLIP_ID).glob("CAM_P_F_*_480.jpg"))
    assert client.get(f"{BASE}/frame", params={"camera": "CAM_P_F", "t": 3.0, "w": 480}).content == r.content


def test_frame_errors_are_404(client):
    for params in ({"camera": "CAM_P_F", "t": -1.0}, {"camera": "CAM_P_F", "t": 99.0},
                   {"camera": "NOPE", "t": 3.0}):
        assert client.get(f"{BASE}/frame", params=params).status_code == 404
    assert client.get(f"/api/runs/{RUN_ID}/clips/nope/frame", params={"camera": "CAM_P_F", "t": 3.0}).status_code == 404


def test_frame_by_idx(client):
    r = client.get(f"{BASE}/frame_by_idx", params={"camera": "CAM_P_F", "idx": 5, "w": 200})
    assert r.status_code == 200 and _width(r.content) == 200
    assert client.get(f"{BASE}/frame_by_idx", params={"camera": "CAM_P_F", "idx": 99999}).status_code == 404
    assert client.get(f"{BASE}/frame_by_idx", params={"camera": "CAM_P_F", "idx": -1}).status_code == 404


def test_timeline(client):
    r = client.get(f"{BASE}/timeline")
    assert r.status_code == 200
    body = r.json()
    assert 9.0 < body["duration_s"] <= 10.0 and "CAM_P_F" in body["cameras"]
    t = body["ego"]["t_s"]
    assert t == sorted(t) and t[0] == 0.0 and len(t) == len(body["ego"]["speed_mps"]) == len(body["ego"]["yaw_deg"])
    lanes = body["lanes"]
    assert set(lanes) == {"meta_long", "meta_lat", "cut_in", "human_cut_in", "keyframes", "keyframe_candidates"}
    assert [(s["start_s"], s["end_s"]) for s in lanes["cut_in"]] == [(2.5, 6.0)]
    assert lanes["cut_in"][0]["label"].startswith("cut_in")
    assert lanes["keyframes"][0]["t_s"] == 2.5 and "status" in lanes["keyframes"][0]
    assert lanes["human_cut_in"] == []
    for s in lanes["meta_long"] + lanes["meta_lat"]:
        assert set(s) == {"start_s", "end_s", "label"} and "." not in s["label"]


def test_timeline_human_labels(client, server_run):
    _, run = server_run
    d = run.step_dir("T3e") / "human_labels"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{CLIP_ID}.yaml").write_text(yaml.safe_dump({"clip_id": CLIP_ID, "labeled": True, "labels": [
        {"tag": "cut_in", "start_s": 3.0, "end_s": 7.0}]}))
    lane = client.get(f"{BASE}/timeline").json()["lanes"]["human_cut_in"]
    assert [(s["start_s"], s["end_s"]) for s in lane] == [(3.0, 7.0)]


def test_timeline_keyframe_candidates_keep_dropped_ones(client):
    lanes = client.get(f"{BASE}/timeline").json()["lanes"]
    cands = lanes["keyframe_candidates"]
    assert all(set(c) == {"t_s", "status", "sources", "clamped_from_s"} for c in cands)
    assert any(c["status"] == "outside_window" for c in cands)
    assert [c["t_s"] for c in cands if c["status"] == "ok"] == [k["t_s"] for k in lanes["keyframes"]] == [2.5]


def test_prepared_clip_built_once_for_repeated_frames(client, monkeypatch):
    from tagdrive.server import media
    media._prepared.cache_clear()
    calls = []
    real = media.PreparedClip
    monkeypatch.setattr(media, "PreparedClip", lambda d: calls.append(d) or real(d))
    for t in (3.0, 4.0):
        assert client.get(f"{BASE}/frame", params={"camera": "CAM_P_F", "t": t}).status_code == 200
    assert len(calls) == 1
