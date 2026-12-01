from fastapi.testclient import TestClient

from tagdrive.server.app import create_app


def make_client(tmp_path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>app</html>")
    (static / "assets" / "a.js").write_text("console.log(1)")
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
    assert c.get("/..%2Fsecret.txt").text == "<html>app</html>"


def test_without_static_dir(tmp_path):
    assert TestClient(create_app(tmp_path)).get("/").status_code == 404
