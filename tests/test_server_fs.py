import pytest
from fastapi.testclient import TestClient

from helpers import CLIP_ID, make_raw_clip
from tagdrive.pipeline import Run
from tagdrive.server.app import create_app
from tagdrive.train.conversation import VF_CAMERAS


@pytest.fixture
def app_dirs(tmp_path):
    home, data, outside = [tmp_path / name for name in ("home", "data", "outside")]
    for path in (home, data, outside):
        path.mkdir()
    app = create_app(data)
    app.state.fs_home = home
    return TestClient(app), home, data, outside


def test_browse_sorted_directories_only_and_classifies_without_scanning_images(app_dirs, monkeypatch):
    client, home, data, outside = app_dirs
    good = make_raw_clip(data / "raw", cams=tuple(VF_CAMERAS), seconds=0)
    bad = data / "raw" / "20260304_bad"
    (bad / "CAMERA").mkdir(parents=True)
    for name in ("folder", ".hidden"):
        (good.parent / name).mkdir()
    (good.parent / "file.csv").touch()
    (good.parent / "escape").symlink_to(outside, target_is_directory=True)

    def no_images(*args):
        pytest.fail("directory browse scanned images")

    monkeypatch.setattr("tagdrive.server.clips.stamped_images", no_images)
    response = client.get("/api/fs/dirs", params={"purpose": "clip"})
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "path": str(data / "raw"), "parent": str(data),
        "crumbs": [{"name": "data", "path": str(data)}, {"name": "raw", "path": str(data / "raw")}],
        "entries": [
            {"name": good.name, "path": str(good), "kind": "clip_ok"},
            {"name": bad.name, "path": str(bad), "kind": "clip_bad"},
            {"name": "folder", "path": str(good.parent / "folder"), "kind": "dir"},
        ],
    }

    assert client.get("/api/fs/dirs", params={"purpose": "clip", "path": str(good.parent / "escape")}).status_code == 403
    assert client.get("/api/clips/inspect", params={"path": str(outside)}).status_code == 403
    assert client.post("/api/clips", json={"path": str(outside)}).status_code == 403
    assert client.get("/api/fs/dirs", params={"purpose": "clip", "root": "home"}).json()["parent"] is None


def test_export_default_and_mkdir_cannot_escape_allowed_roots(app_dirs):
    client, home, data, outside = app_dirs
    run = Run.open(data, "2026-12-02_full", [])
    base = data / "exports" / run.run_id
    response = client.get("/api/fs/dirs", params={"purpose": "export", "run": run.run_id})
    assert response.json()["path"] == str(base)
    assert response.json()["entries"] == []
    assert not base.exists()
    url = "/api/fs/mkdir"
    response = client.post(url, json={"parent": str(base), "name": "mentor packs"})
    assert response.status_code == 201 and response.json()["path"] == str(base / "mentor packs")
    assert (base / "mentor packs").is_dir()
    assert client.post(url, json={"parent": str(base), "name": "mentor packs"}).status_code == 409
    for name in (".", "a..b", "a/b", "a\\b", ".hidden", ""):
        assert client.post(url, json={"parent": str(base), "name": name}).status_code == 422
    link = home / "outside"
    link.symlink_to(outside, target_is_directory=True)
    assert client.post(url, json={"parent": str(link), "name": "blocked"}).status_code == 403
    assert client.post(url, json={"parent": str(home), "name": "outside"}).status_code == 403
    assert not list(outside.iterdir())


def test_export_browser_excludes_raw_and_pipeline_trees(app_dirs):
    client, home, data, _ = app_dirs
    (data / "raw" / "clip").mkdir(parents=True)
    (data / "pipeline" / "run").mkdir(parents=True)
    (data / "exports").mkdir()
    (data / "input-alias").symlink_to(data / "raw" / "clip", target_is_directory=True)
    url = "/api/fs/dirs"
    response = client.get(url, params={"purpose": "export", "root": "data"})
    assert [entry["name"] for entry in response.json()["entries"]] == ["exports"]
    for path in (data / "raw", data / "raw" / "clip", data / "pipeline", data / "input-alias"):
        response = client.get(url, params={"purpose": "export", "path": str(path)})
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "export_destination_reserved"
    assert client.get(url, params={"purpose": "clip", "path": str(data / "raw")}).status_code == 200
