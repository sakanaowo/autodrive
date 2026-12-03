import shutil
import subprocess

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.server import video as video_mod
from tagdrive.server.app import create_app

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="no ffmpeg")


@pytest.fixture
def client_run(server_run):
    data_root, run = server_run
    src = run.path / "vid" / "a.mp4"
    src.parent.mkdir()
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(10):
        w.write(np.full((48, 48 + 16, 3), i * 20, np.uint8))
    w.release()
    return TestClient(create_app(data_root)), run


@needs_ffmpeg
def test_transcodes_to_h264_and_caches(client_run):
    c, run = client_run
    r = c.get(f"/api/runs/{RUN_ID}/video/vid/a.mp4")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    (cached,) = (run.path / ".web" / "cache" / "video").glob("*.mp4")
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                            "-of", "default=nw=1:nk=1", str(cached)], capture_output=True, text=True).stdout.strip()
    assert codec == "h264"
    assert c.get(f"/api/runs/{RUN_ID}/video/vid/a.mp4", headers={"Range": "bytes=0-9"}).status_code == 206


def test_no_ffmpeg_503(client_run, monkeypatch):
    c, _ = client_run
    monkeypatch.setattr(video_mod.shutil, "which", lambda _: None)
    r = c.get(f"/api/runs/{RUN_ID}/video/vid/a.mp4")
    assert r.status_code == 503 and r.json() == {"detail": "Cần cài ffmpeg để xem video"}


def test_video_path_escape_404(client_run):
    c, _ = client_run
    assert c.get(f"/api/runs/{RUN_ID}/video/..%2F..%2Fx.mp4").status_code == 404
    assert c.get(f"/api/runs/{RUN_ID}/video/vid/missing.mp4").status_code == 404
