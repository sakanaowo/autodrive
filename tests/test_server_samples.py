import pytest
from fastapi.testclient import TestClient

from helpers import CLIP_ID
from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.server.app import create_app

BASE = f"/api/runs/{RUN_ID}/samples"


@pytest.fixture
def client(server_run):
    data_root, _ = server_run
    return TestClient(create_app(data_root))


def test_phase1_list_and_detail(client):
    body = client.get(BASE, params={"phase": 1}).json()
    assert body["count"] == len(body["items"]) > 0 and "per_sample" not in body["checks_summary"]
    assert body["checks_summary"]["num_samples"] == body["count"] and "skipped" not in body
    item = body["items"][0]
    assert item["clip_id"] == CLIP_ID and item["id"] == f"{CLIP_ID}/{round(item['t0_s'] * 1e6)}" and "cot" not in item
    d = client.get(f"{BASE}/1/{item['id']}")
    assert d.status_code == 200
    d = d.json()
    assert len(d["history_xyz"]) == 16 and len(d["future_xyz"]) == 64 and len(d["history_xyz"][0]) == 3
    assert len(d["history_tokens"]) == 45 and len(d["future_tokens"]) == 128 and "cot" not in d
    assert d["cameras"] and set(d["frames"]) == set(d["cameras"])
    for fr in d["frames"].values():
        assert len(fr) == 4 and [f["t_s"] for f in fr] == sorted(f["t_s"] for f in fr) and set(fr[0]) == {"idx", "t_s"}
    # the last frame of each camera is the one at t0 (within a frame period)
    assert abs(d["frames"]["CAM_P_F"][-1]["t_s"] - d["t0_s"]) < 0.1
    assert d["checks"]["saturated_tokens"] == 0
    dec = d["decoded_future_xyz"]
    assert dec is not None and d["decoded_error"] is None
    assert len(dec) == 64 and abs(dec[-1][0] - d["future_xyz"][-1][0]) < 0.2


def test_frames_of_a_sample_are_served(client):
    item = client.get(BASE, params={"phase": 1}).json()["items"][0]
    d = client.get(f"{BASE}/1/{item['id']}").json()
    fr = d["frames"]["CAM_P_F"][0]
    r = client.get(f"/api/runs/{RUN_ID}/clips/{CLIP_ID}/frame_by_idx",
                   params={"camera": "CAM_P_F", "idx": fr["idx"], "w": 240})
    assert r.status_code == 200


def test_phase2_has_cot_and_skipped(client):
    body = client.get(BASE, params={"phase": 2}).json()
    assert body["count"] == 1 and body["skipped"] == []
    item = body["items"][0]
    assert item["cot"] == "s2500000" and item["cot_source"] == "vlm"
    d = client.get(f"{BASE}/2/{item['id']}").json()
    assert d["cot"] == "s2500000" and len(d["future_tokens"]) == 128


def test_unknown_sample_run_or_phase_is_404(client):
    assert client.get(f"{BASE}/1/{CLIP_ID}/123").status_code == 404
    assert client.get(f"{BASE}/1/nope/1").status_code == 404
    assert client.get(f"{BASE}/3/{CLIP_ID}/2500000").status_code == 404
    assert client.get(BASE, params={"phase": 3}).status_code == 404
    assert client.get("/api/runs/nope/samples", params={"phase": 1}).status_code == 404


def test_decode_failure_keeps_the_sample(client, monkeypatch):
    from tagdrive.server import samples
    item = client.get(BASE, params={"phase": 1}).json()["items"][0]

    def boom(self, *a, **k):
        raise RuntimeError("bad tokens")

    monkeypatch.setattr(samples.TrajTokenizer, "decode_future", boom)
    r = client.get(f"{BASE}/1/{item['id']}")
    assert r.status_code == 200
    d = r.json()
    assert d["decoded_future_xyz"] is None and "bad tokens" in d["decoded_error"]
    assert len(d["future_xyz"]) == 64


def test_tokenizer_load_failure_is_reported(client, monkeypatch):
    from tagdrive.server import samples
    samples._tokenizer.cache_clear()

    def boom(settings):
        raise ImportError("no hydra")

    monkeypatch.setattr(samples, "TrajTokenizer", boom)
    item = client.get(BASE, params={"phase": 1}).json()["items"][0]
    d = client.get(f"{BASE}/1/{item['id']}").json()
    assert d["decoded_future_xyz"] is None and "no hydra" in d["decoded_error"]
    samples._tokenizer.cache_clear()
