import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from helpers import make_raw_clip
from tagdrive.pipeline import Run
from tagdrive.server import native_dialog
from tagdrive.server.app import create_app
from tagdrive.train.conversation import VF_CAMERAS

PICK = "/api/fs/pick"


@pytest.mark.parametrize("platform, tools, expected", [
    ("linux", {"zenity": "/bin/zenity", "kdialog": "/bin/kdialog"}, "zenity"),
    ("linux", {"kdialog": "/bin/kdialog"}, "kdialog"),
    ("linux", {}, "tkinter"),
    ("win32", {"zenity": "/bin/zenity"}, "tkinter"),
    ("darwin", {"osascript": "/usr/bin/osascript"}, "osascript"),
    ("darwin", {}, None),
    ("freebsd", {}, None),
])
def test_dialog_command(platform, tools, expected):
    title, start = 'Chọn "thư mục"', Path("/tmp/a folder")
    command = native_dialog.dialog_command(platform, tools.get, title, start)
    if expected == "zenity":
        assert command == [tools[expected], "--file-selection", "--directory", f"--title={title}",
                           f"--filename={start}{os.sep}"]
    elif expected == "kdialog":
        assert command == [tools[expected], "--getexistingdirectory", str(start), "--title", title]
    elif expected == "tkinter":
        assert command[:2] == [sys.executable, "-c"]
        assert "askdirectory" in command[2] and "-topmost" in command[2]
        assert command[3:] == [title, str(start)]
    elif expected == "osascript":
        assert command[:2] == [tools[expected], "-e"]
        assert "POSIX path of (choose folder" in command[2]
        assert command[3:] == [title, str(start)]
    else:
        assert command is None


@pytest.mark.parametrize("platform, tool, code, stdout, stderr, expected", [
    ("linux", "zenity", 0, "/tmp/selected folder\n", "", "/tmp/selected folder"),
    ("linux", "zenity", 1, "", "", None),
    ("linux", "kdialog", 1, "", "", None),
    ("linux", "zenity", 1, "", "Cannot open display", "unavailable"),
    ("linux", "kdialog", 2, "", "", "unavailable"),
    ("win32", None, 0, "", "", None),
    ("win32", None, 1, "", "", "unavailable"),
    ("darwin", "osascript", 0, "\n", "", None),
    ("darwin", "osascript", 1, "", "", "unavailable"),
])
def test_run_native_dialog(monkeypatch, platform, tool, code, stdout, stderr, expected):
    monkeypatch.setattr(native_dialog.sys, "platform", platform)
    monkeypatch.setenv("WAYLAND_DISPLAY", "test")
    monkeypatch.setattr(native_dialog.shutil, "which", lambda name: name if name == tool else None)
    monkeypatch.setattr(native_dialog.subprocess, "run",
                        lambda command, **kwargs: subprocess.CompletedProcess(command, code, stdout, stderr))
    if expected == "unavailable":
        with pytest.raises(native_dialog.NativeDialogUnavailable):
            native_dialog.run_native_dialog("Choose folder", Path("/tmp"))
    else:
        assert native_dialog.run_native_dialog("Choose folder", Path("/tmp")) == expected


@pytest.mark.parametrize("headless", [False, True])
def test_cannot_launch_native_dialog(monkeypatch, headless):
    monkeypatch.setattr(native_dialog.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    if not headless:
        monkeypatch.setenv("DISPLAY", "test")

    def fake_launch(*args, **kwargs):
        assert not headless
        raise FileNotFoundError

    monkeypatch.setattr(native_dialog.subprocess, "run", fake_launch)
    with pytest.raises(native_dialog.NativeDialogUnavailable):
        native_dialog.run_native_dialog("Choose folder", Path("/tmp"))


@pytest.fixture
def picker(tmp_path):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    app = create_app(data)
    app.state.fs_home = tmp_path / "home"
    app.state.fs_home.mkdir()
    # Every route test installs a fake before making a pick request.
    app.state.native_dialog_runner = lambda *_: pytest.fail("No fake response configured")
    return TestClient(app, base_url="http://localhost"), data


def test_pick_resolves_and_remembers_external_directory(picker, tmp_path):
    client, data = picker
    target = tmp_path / "external"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)

    def fake_pick(title, start):
        assert title == "Chọn thư mục clip"
        assert start == data / "raw"
        return str(alias)

    client.app.state.native_dialog_runner = fake_pick
    response = client.post(PICK, json={"purpose": "clip", "start": str(target), "lang": "vi"})
    assert response.status_code == 200
    assert response.json() == {"path": str(target)}
    assert client.app.state.picked_paths == {target}
    assert create_app(data).state.picked_paths == set()


def test_pick_export_defaults_to_existing_ancestor_and_honors_start(picker, tmp_path):
    client, data = picker
    run = Run.open(data, "2026-12-02_full", [])
    seen = []
    client.app.state.native_dialog_runner = lambda title, start: seen.append((title, start))
    body = {"purpose": "export", "run": run.run_id, "lang": "en"}
    assert client.post(PICK, json=body).json() == {"path": None}
    base = data / "exports" / run.run_id
    base.mkdir(parents=True)
    assert client.post(PICK, json=body).json() == {"path": None}
    assert client.post(PICK, json={**body, "start": str(tmp_path / "missing" / "child")}).json() == {"path": None}
    assert seen == [("Choose export folder", data), ("Choose export folder", base),
                    ("Choose export folder", tmp_path)]
    assert client.app.state.picked_paths == set()


def test_pick_unavailable_and_slot_is_released(picker, tmp_path):
    client, _ = picker

    def unavailable(*_):
        raise native_dialog.NativeDialogUnavailable

    client.app.state.native_dialog_runner = unavailable
    response = client.post(PICK, json={"purpose": "clip"})
    assert response.status_code == 501
    assert response.json() == {"reason": "native_dialog_unavailable"}
    client.app.state.native_dialog_runner = lambda *_: str(tmp_path / "missing")
    assert client.post(PICK, json={"purpose": "clip"}).status_code == 501
    client.app.state.native_dialog_runner = lambda *_: None
    assert client.post(PICK, json={"purpose": "clip"}).json() == {"path": None}


def test_parallel_pick_is_busy_but_other_routes_can_run(picker):
    client, _ = picker
    opened, close = Event(), Event()

    def fake_pick(*_):
        opened.set()
        assert close.wait(5)

    client.app.state.native_dialog_runner = fake_pick
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, PICK, json={"purpose": "clip"})
        try:
            assert opened.wait(5)
            response = client.post(PICK, json={"purpose": "export"})
            assert response.status_code == 409
            assert response.json() == {"detail": "Hộp chọn thư mục đang mở"}
            assert client.get("/api/clips").status_code == 200
        finally:
            close.set()
        assert pending.result().json() == {"path": None}


def test_cross_origin_request_cannot_launch_picker(picker):
    client, _ = picker
    body = {"purpose": "clip"}
    assert client.post(PICK, json=body, headers={"Origin": "https://example.com"}).status_code == 403
    client.app.state.native_dialog_runner = lambda *_: None
    assert client.post(PICK, json=body, headers={"Origin": "http://localhost"}).status_code == 200


def test_add_clip_requires_exact_pick_outside_roots(picker, tmp_path):
    client, data = picker
    outside = tmp_path / "external"
    clip = make_raw_clip(outside, cams=tuple(VF_CAMERAS), seconds=0)
    body = {"path": str(clip)}
    assert client.post("/api/clips", json=body).status_code == 403
    client.app.state.native_dialog_runner = lambda *_: str(outside)
    assert client.post(PICK, json={"purpose": "clip"}).status_code == 200
    assert client.post("/api/clips", json=body).status_code == 403
    client.app.state.native_dialog_runner = lambda *_: str(clip)
    assert client.post(PICK, json={"purpose": "clip"}).status_code == 200
    assert client.get("/api/fs/dirs", params={**body, "purpose": "clip"}).status_code == 403
    assert client.get("/api/clips/inspect", params=body).status_code == 403
    assert client.post("/api/clips", json=body).json() == {"clip_id": clip.name}
    assert (data / "raw" / clip.name).resolve() == clip


def test_add_clip_reports_specific_missing_cameras(picker, tmp_path):
    client, _ = picker
    clip = make_raw_clip(tmp_path / "external",
                         cams=tuple(cam for cam in VF_CAMERAS if cam != "CAM_P_R"), seconds=0)
    (clip / "OTHERS" / "NAV" / "nav.csv").unlink()
    client.app.state.native_dialog_runner = lambda *_: str(clip)
    assert client.post(PICK, json={"purpose": "clip"}).status_code == 200
    response = client.post("/api/clips", json={"path": str(clip)})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "OTHERS/*NAV*.csv" in detail["missing"]
    assert detail["missing_cameras"] == ["CAM_P_R"]
