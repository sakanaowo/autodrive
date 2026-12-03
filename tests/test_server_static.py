from fastapi.testclient import TestClient

from tagdrive.server.app import create_app


def make_client(tmp_path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>app</html>")
    (static / "assets" / "a.js").write_text("console.log(1)")
    (static / "assets" / "index-Ba54p86q.js").write_text("console.log(2)")
    return TestClient(create_app(tmp_path / "data", static_dir=static))


def test_index_and_spa_fallback(tmp_path):
    c = make_client(tmp_path)
    assert c.get("/").text == "<html>app</html>"
    assert c.get("/run/x/step/T1").text == "<html>app</html>"
    assert c.get("/assets/a.js").text == "console.log(1)"


def test_api_unknown_is_json_404_and_no_escape(tmp_path):
    c = make_client(tmp_path)
    r = c.get("/api/nothing")
    assert r.status_code == 404 and r.json()
    (tmp_path / "secret.txt").write_text("s")
    assert c.get("/..%2Fsecret.txt").status_code == 404


def test_without_static_dir(tmp_path):
    assert TestClient(create_app(tmp_path)).get("/").status_code == 404


def test_missing_asset_and_extension_paths_404_index_no_cache(tmp_path):
    c = make_client(tmp_path)
    assert c.get("/assets/old-hash.js").status_code == 404
    assert c.get("/favicon.ico").status_code == 404
    assert c.get("/run/x").status_code == 200
    assert c.get("/").headers["cache-control"] == "no-cache"
    assert c.get("/index.html").headers["cache-control"] == "no-cache"
    assert c.get("/run/x").headers["cache-control"] == "no-cache"
    assert c.get("/assets/index-Ba54p86q.js").headers["cache-control"] == "public, max-age=31536000, immutable"
    assert "cache-control" not in c.get("/assets/a.js").headers
