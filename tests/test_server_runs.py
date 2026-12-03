import pytest
from fastapi.testclient import TestClient

from helpers import CLIP_ID
from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.server.app import create_app
from tagdrive.server.paths import safe_join


@pytest.fixture
def client(server_run):
    data_root, _ = server_run
    return TestClient(create_app(data_root))


def test_list_runs(client):
    r = client.get("/api/runs")
    assert r.status_code == 200
    (row,) = r.json()
    assert row["run_id"] == RUN_ID and row["mode"] == "smoke" and row["clips"] == [CLIP_ID] and row["created"]


def test_runs_newest_first(server_run, client):
    from tagdrive.pipeline import Run
    data_root, _ = server_run
    Run.open(data_root, "2026-12-02_smoke", [CLIP_ID])
    assert [r["run_id"] for r in client.get("/api/runs").json()][0] == "2026-12-02_smoke"


def test_run_detail_hides_web_hidden_steps_and_has_status(client):
    d = client.get(f"/api/runs/{RUN_ID}").json()
    ids = [s["id"] for s in d["steps"]]
    assert ids[0] == "T1" and "P1.3" not in ids and "P2.6" not in ids and "P2.2" in ids
    assert not {"P1.3", "P1.4", "P1.5", "P2.6", "P2.7"} & set(ids)
    by = {s["id"]: s for s in d["steps"]}
    assert by["T1"]["status"]["how"] == "run" and by["T1"]["status"]["date"]
    assert by["P2.2"]["status"]["how"] == "reuse" and by["P2.2"]["status"]["source"]
    assert by["T3e"]["status"] == {"how": None, "date": None, "source": None, "note": None}
    assert by["T1"]["per_clip"] is True and by["T1"]["block_title"]


def test_unknown_run_and_bad_ids_404(client):
    assert client.get("/api/runs/2026-12-09_smoke").status_code == 404
    assert client.get("/api/runs/..%2F..").status_code == 404
    assert client.get("/api/runs/nope").status_code == 404


def test_files_of_t1(client):
    r = client.get(f"/api/runs/{RUN_ID}/steps/T1/files", params={"clip": CLIP_ID})
    assert r.status_code == 200
    rows = {f["path"]: f for f in r.json()}
    p = f"preprocess/01_standard_clip/{CLIP_ID}/checks/checks.json"
    assert rows[p]["kind"] == "json" and rows[p]["size"] > 0
    assert not any(k.endswith("README.md") or "/.web/" in k for k in rows)
    first = r.json()[0]["path"]
    assert first.endswith("checks/checks.json")  # view patterns first


def test_files_need_clip_for_per_clip_step_and_unknown_step(client):
    assert client.get(f"/api/runs/{RUN_ID}/steps/T1/files").status_code == 422
    assert client.get(f"/api/runs/{RUN_ID}/steps/ZZ/files").status_code == 404


def test_file_serving_and_traversal(client):
    ok = client.get(f"/api/runs/{RUN_ID}/file/preprocess/01_standard_clip/{CLIP_ID}/meta.json")
    assert ok.status_code == 200
    assert client.get(f"/api/runs/{RUN_ID}/file/../../raw/x").status_code == 404
    assert client.get(f"/api/runs/{RUN_ID}/file/%2e%2e/%2e%2e/raw/x").status_code == 404
    assert client.get(f"/api/runs/{RUN_ID}/file/%2Fetc%2Fpasswd").status_code == 404


def test_range_request_gives_206(client):
    p = f"preprocess/03_scenario_tagger/{CLIP_ID}/cut_in/annotated.mp4"
    r = client.get(f"/api/runs/{RUN_ID}/file/{p}", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and len(r.content) == 10


def test_safe_join_rejects_symlink_escape_and_absolute(tmp_path):
    from fastapi import HTTPException
    base = tmp_path / "base"
    base.mkdir()
    (tmp_path / "secret.txt").write_text("x")
    (base / "link").symlink_to(tmp_path)
    (base / "a.txt").write_text("a")
    assert safe_join(base, "a.txt") == (base / "a.txt").resolve()
    for bad in ("link/secret.txt", "/etc/passwd", "../secret.txt"):
        with pytest.raises(HTTPException) as e:
            safe_join(base, bad)
        assert e.value.status_code == 404
