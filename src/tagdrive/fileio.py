"""Atomic file writes: a reader never sees a half-written file, a failed write leaves the old file as it was."""

from __future__ import annotations

import datetime as dt
import os
import shutil
import stat
import tempfile
from pathlib import Path

_UMASK = os.umask(0)  # read once at import; os.umask is process-wide, so never toggled in request threads
os.umask(_UMASK)


def write_atomic(path: str | Path, data: str | bytes) -> None:
    """Write `data` (str as utf-8, bytes as is) to a temp file in the same directory, then `os.replace` it over `path`."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        if path.exists():
            mode = stat.S_IMODE(path.stat().st_mode)
        else:
            mode = 0o666 & ~_UMASK
        os.chmod(tmp, mode)
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode("utf-8") if isinstance(data, str) else data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def leading_comments(path: str | Path) -> str:
    """The leading block of `#` lines of a text file, verbatim ("" for a missing file or no such block)."""
    path = Path(path)
    if not path.is_file():
        return ""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if not line.startswith("#"):
            break
        out.append(line)
    return "".join(out)


def archive_copy(path: str | Path, stem: str | None = None) -> Path | None:
    """Copy a file to `<dir>/.history/<stem>_<YYYYmmdd-HHMMSS>[_N].yaml` before it is rewritten (None when it does not
    exist). Code never deletes these copies."""
    path = Path(path)
    if not path.is_file():
        return None
    hist = path.parent / ".history"
    hist.mkdir(exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    base = stem or path.stem
    dst, n = hist / f"{base}_{stamp}.yaml", 1
    while dst.exists():
        n += 1
        dst = hist / f"{base}_{stamp}_{n}.yaml"
    shutil.copy2(path, dst)
    return dst
