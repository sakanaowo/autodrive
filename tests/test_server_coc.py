import pytest
import yaml
from fastapi.testclient import TestClient

from helpers import CLIP_ID
from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.server.app import create_app

BASE = f"/api/runs/{RUN_ID}"


@pytest.fixture
def client(server_run):
    data_root, run = server_run
    return TestClient(create_app(data_root)), run


def _put(c, t_us, **kw):
    return c.put(f"{BASE}/review", json={"clip_id": CLIP_ID, "t_us": t_us, "verdict": "wrong", "note": "n",
                                          "corrected_coc": "Fixed.", "reviewer": "ann", **kw})


def test_coc_list_has_16_frames(client):
    c, _ = client
    items = c.get(f"{BASE}/coc").json()
    assert len(items) == 1
    it = items[0]
    assert it["clip_id"] == CLIP_ID and it["sentence"] == f"s{it['t_us']}" and "structured" not in it
    assert len(it["frames"]) == 16 and set(it["frames"][0]) == {"idx", "t_s"}
    assert [f["t_s"] for f in it["frames"]] == sorted(f["t_s"] for f in it["frames"])
    assert abs(it["frames"][4]["t_s"] - it["t_s"]) < 0.1  # frame 4 is the keyframe (history 2 s at 2 Hz)
    assert it["meta_action_text"].count("(t=") == 16
    assert set(it["scores"]) == {"stage1", "stage2", "stage3"} and it["scores"]["stage1"]["visual_evidence_score"] == 0.9
    assert set(it["explanations"]) == {"stage1", "stage2", "stage3"}
    assert it["review"]["verdict"] == "ok"
    assert c.get(f"{BASE}/clips/{CLIP_ID}/frame_by_idx", params={"camera": "CAM_P_F", "idx": it["frames"][0]["idx"]}).status_code == 200


def test_put_wrong_with_correction_updates_entry_and_note(client):
    c, run = client
    t_us = c.get(f"{BASE}/coc").json()[0]["t_us"]
    r = _put(c, t_us)
    assert r.status_code == 200 and r.json()["verdict"] == "wrong"
    saved = yaml.safe_load((run.step_dir("P2.4") / "review.yaml").read_text())["labels"]
    assert len(saved) == 1 and saved[0]["verdict"] == "wrong" and saved[0]["corrected_coc"] == "Fixed."
    assert saved[0]["reviewer"] == "ann"
    assert "1/1 câu đã duyệt (wrong 1)" in run.record["steps"]["P2.4"]["note"]
    rev = c.get(f"{BASE}/coc").json()[0]["review"]
    assert rev == {"verdict": "wrong", "note": "n", "corrected_coc": "Fixed.", "reviewer": "ann"}


def test_put_invalid_is_422_and_file_unchanged(client):
    c, run = client
    path = run.step_dir("P2.4") / "review.yaml"
    before = path.read_bytes()
    t_us = c.get(f"{BASE}/coc").json()[0]["t_us"]
    assert _put(c, t_us, verdict="bad").status_code == 422
    assert _put(c, t_us + 3_000_000).status_code == 422
    assert c.put(f"{BASE}/review", json={"clip_id": "nope", "t_us": t_us, "verdict": "ok"}).status_code == 422
    assert path.read_bytes() == before


def test_conditional_review_rejects_stale_drafts_and_allows_the_latest_base(client):
    c, run = client
    item = c.get(f"{BASE}/coc").json()[0]
    t_us = item["t_us"]
    first = _put(c, t_us, note="Other reviewer", base_review=item["review"])
    assert first.status_code == 200
    latest = c.get(f"{BASE}/coc").json()[0]["review"]
    assert first.json()["review"] == latest
    assert latest["note"] == "Other reviewer"

    path = run.step_dir("P2.4") / "review.yaml"
    snapshot = path.read_bytes()
    history = list((path.parent / ".history").glob("*.yaml"))
    stale = _put(c, t_us, note="Stale draft", base_review=item["review"])
    assert stale.status_code == 409
    assert stale.json()["detail"] == {"code": "review_changed", "review": latest}
    assert path.read_bytes() == snapshot
    assert list((path.parent / ".history").glob("*.yaml")) == history

    saved = _put(c, t_us, note="New draft", base_review=latest)
    assert saved.status_code == 200
    assert saved.json()["review"]["note"] == "New draft"


def test_unknown_run_is_404(client):
    c, _ = client
    assert c.get("/api/runs/2020-01-01_smoke/coc").status_code == 404
    assert c.put("/api/runs/2020-01-01_smoke/review", json={"clip_id": CLIP_ID, "t_us": 1}).status_code == 404
