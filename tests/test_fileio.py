import os

import pytest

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
