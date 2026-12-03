import os

import pytest

from tagdrive import fileio
from tagdrive.fileio import write_atomic


def test_write_atomic_writes_and_replaces(tmp_path):
    p = tmp_path / "a.yaml"
    write_atomic(p, "one\n")
    write_atomic(p, "two\n")
    assert p.read_text() == "two\n"
    assert [x.name for x in tmp_path.iterdir()] == ["a.yaml"]


def test_write_atomic_leaves_no_partial_file(tmp_path, monkeypatch):
    p = tmp_path / "a.yaml"
    p.write_text("old\n")

    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        write_atomic(p, "new\n")
    assert p.read_text() == "old\n"
    assert [x.name for x in tmp_path.iterdir()] == ["a.yaml"]


def test_write_atomic_keeps_file_mode(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("old\n")
    os.chmod(p, 0o644)
    write_atomic(p, "new\n")
    assert oct(p.stat().st_mode & 0o777) == "0o644"


def test_write_atomic_new_file_follows_umask(tmp_path, monkeypatch):
    monkeypatch.setattr(fileio, "_UMASK", 0o022)  # the umask is read once at import
    write_atomic(tmp_path / "b.yaml", "x\n")
    assert oct((tmp_path / "b.yaml").stat().st_mode & 0o777) == "0o644"


def test_write_atomic_accepts_bytes(tmp_path):
    p = tmp_path / "a.bin"
    write_atomic(p, bytes(range(256)))
    assert p.read_bytes() == bytes(range(256))
