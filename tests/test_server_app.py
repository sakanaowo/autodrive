import json
import shutil
import time

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tagdrive.server.app import create_app  # noqa: E402

BASE = "http://127.0.0.1:8000"


@pytest.fixture
def ws(ui_ws, tmp_path):
    coc = tmp_path / "coc"
    shutil.copytree(ui_ws["cfg"].coc_dir, coc)
    cfg = ui_ws["cfg"].__class__(**{**ui_ws["cfg"].__dict__, "coc_dir": coc})
    client = TestClient(create_app(cfg, web_dist=tmp_path / "no_dist"), base_url=BASE)
    return {**ui_ws, "client": client, "coc": coc}


def test_lists(ws):
    c = ws["client"]
    r = c.get("/api/clips", params={"limit": 1})
    assert r.status_code == 200 and r.json()["total"] == 1 and r.json()["items"][0]["id"] == ws["clip_id"]
    assert c.get("/api/runs").json()["items"][0]["name"] == "run1"
    assert c.get("/api/clips", params={"limit": 0}).status_code == 422  # FastAPI query validation


def test_graph_with_stats(ws):
    g = ws["client"].get("/api/graph", params={"clip": ws["clip_id"], "run": "run1"}).json()
    assert {n["id"] for n in g["nodes"]} >= {"clip", "kf_select", "coc_label"}
    assert g["stats"]["kf_select"]["steps"]["3"]["text"] == "1 cut-in"
    assert "stats" not in ws["client"].get("/api/graph").json()


def test_clip_routes(ws):
    c, cid = ws["client"], ws["clip_id"]
    assert c.get(f"/api/clips/{cid}/timeline", params={"run": "run1"}).json()["keyframes_source"] == "run"
    tr = c.get(f"/api/clips/{cid}/tracks")
    assert tr.status_code == 200
    t1 = next(t for t in tr.json()["tracks"] if t["id"] == 1)
    assert t1["y_lat"][5] is None and t1["y_lat"][4] == -2.2
    img = c.get(f"/api/clips/{cid}/frames/CAM_P_F/3", params={"w": 32})
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert "max-age" in img.headers["cache-control"]
    assert c.get(f"/api/clips/{cid}/frames/CAM_P_F/9999").status_code == 404
    b = c.get(f"/api/clips/{cid}/sample_b", params={"t0_us": ws["kf_us"]}).json()
    assert b["valid"] and len(b["future_xyz"]) == 64
    assert not c.get(f"/api/clips/{cid}/sample_b", params={"t0_us": 0}).json()["valid"]
    dr = c.get(f"/api/clips/{cid}/dry-run").json()
    assert [e["t_us"] for e in dr["estimates"]] == [ws["kf_us"]] and dr["cost_usd"] > 0


def test_raw_routes(ws):
    c, cid = ws["client"], ws["clip_id"]
    names = {x["name"] for x in c.get(f"/api/clips/{cid}/raw/sensors").json()["sensors"]}
    assert {"CAM_P_F", "LIDAR_TOP", "NAV", "IMU"} <= names
    assert c.get(f"/api/clips/{cid}/raw/nav").json()["available"]
    lid = c.get(f"/api/clips/{cid}/raw/lidar", params={"t": 0.1, "max_points": 100}).json()
    assert lid["available"] and len(lid["points"]) == 100
    assert c.get(f"/api/clips/{cid}/raw/lidar", params={"t": 0.1, "max_points": 1}).status_code == 422
    assert set(c.get(f"/api/clips/{cid}/cameras").json()["frame_t"]) == {"CAM_P_F", "CAM_P_L"}
    secs = c.get(f"/api/clips/{cid}/fields", params={"t": 1.0}).json()["sections"]
    assert {"meta", "egomotion", "frames", "quality", "nav", "lidar"} <= set(secs)


def test_unknown_and_escaping_names(ws):
    c = ws["client"]
    assert c.get("/api/clips/nope/timeline").status_code == 404
    assert c.get("/api/clips/..%2F..%2Fetc/timeline").status_code in (400, 404)
    assert c.get("/api/notes", params={"path": "../secret.txt"}).status_code == 400
    assert c.get("/api/vault-file", params={"name": "../secret.txt"}).status_code == 400


def test_keyframes_and_detail(ws):
    c, cid = ws["client"], ws["clip_id"]
    items = c.get(f"/api/runs/run1/{cid}/keyframes").json()["items"]
    assert any(k["has_label"] for k in items)
    d = c.get(f"/api/runs/run1/{cid}/keyframes/{ws['kf_us']}").json()
    assert d["label"]["coc"].startswith("Slow down") and d["validation"]["2"]["ok"]
    assert c.get(f"/api/runs/run1/{cid}/keyframes/1").status_code == 404


def test_review_then_rebuild_job(ws):
    c, cid, kf = ws["client"], ws["clip_id"], ws["kf_us"]
    r = c.put(f"/api/runs/run1/review/{cid}/{kf}", json={"verdict": "wrong", "note": "n", "corrected_coc": ""})
    assert r.status_code == 200 and r.json()["verdict"] == "wrong"
    assert c.put(f"/api/runs/run1/review/{cid}/{kf}", json={"verdict": "meh"}).status_code == 400
    jid = c.post("/api/runs/run1/rebuild").json()["job_id"]
    for _ in range(100):
        job = c.get(f"/api/jobs/{jid}").json()
        if job["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job["state"] == "done", job["error"]
    meta = json.loads((ws["coc"] / "run1" / cid / "samples" / f"{kf}.json").read_text())
    assert meta["human_review"]["verdict"] == "wrong"
    assert c.get("/api/jobs/nope").status_code == 404


def test_broken_review_file_is_409(ws):
    (ws["coc"] / "run1" / "review.yaml").write_text("labels:\n- {clip_id: a, t_s: 1.0, verdict: perhaps}\n")
    r = ws["client"].put(f"/api/runs/run1/review/{ws['clip_id']}/{ws['kf_us']}", json={"verdict": "ok"})
    assert r.status_code == 409 and "review.yaml" in r.json()["detail"]


def test_notes(ws):
    c = ws["client"]
    r = c.get("/api/notes", params={"path": "04 - Notes/Dataset/A. Clip chuẩn.md"})
    assert r.status_code == 200 and r.json()["text"].startswith("# A")
    f = c.get("/api/vault-file", params={"name": "pic.png"})
    assert f.status_code == 200 and f.content.startswith(b"\x89PNG")


def test_foreign_host_and_cross_origin_writes_rejected(ws):
    c, cid, kf = ws["client"], ws["clip_id"], ws["kf_us"]
    assert c.get("/api/clips", headers={"host": "evil.example"}).status_code == 400
    r = c.put(f"/api/runs/run1/review/{cid}/{kf}", json={"verdict": "ok"}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    r = c.put(f"/api/runs/run1/review/{cid}/{kf}", json={"verdict": "ok"}, headers={"origin": BASE})
    assert r.status_code == 200
