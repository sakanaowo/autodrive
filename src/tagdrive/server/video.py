"""Browser-playable video: pipeline mp4s are MPEG-4 Part 2 (cv2 'mp4v'), which Chrome cannot decode, so they
are transcoded once to H.264 into `<run>/.web/cache/video/`. Pipeline outputs are never modified."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from .paths import get_run, safe_join

router = APIRouter(prefix="/api/runs")
TIMEOUT_S = 300
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _codec(ffprobe: str, src: Path) -> str:
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                          "-of", "default=nw=1:nk=1", str(src)], capture_output=True, text=True, timeout=60)
    return out.stdout.strip()


@router.get("/{run_id}/video/{path:path}")
def video(request: Request, run_id: str, path: str):
    run = get_run(request, run_id)
    src = safe_join(run.path, path)
    if not src.is_file():
        raise HTTPException(404)
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return JSONResponse({"detail": "Cần cài ffmpeg để xem video"}, status_code=503)
    try:
        if _codec(ffprobe, src) == "h264":
            return FileResponse(src, media_type="video/mp4")
    except (subprocess.SubprocessError, OSError):
        raise HTTPException(500, "ffprobe failed") from None
    st = src.stat()
    key = hashlib.sha1(f"{src.relative_to(run.path.resolve())}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    out_dir = run.path / ".web" / "cache" / "video"
    out = out_dir / f"{key}.mp4"
    with _lock_for(key):
        if not out.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = out_dir / f"{key}.{os.getpid()}.tmp.mp4"
            try:
                subprocess.run([ffmpeg, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", "-an", str(tmp)],
                               capture_output=True, check=True, timeout=TIMEOUT_S)
                os.replace(tmp, out)
            except (subprocess.SubprocessError, OSError):
                tmp.unlink(missing_ok=True)
                raise HTTPException(500, "transcode failed") from None
    return FileResponse(out, media_type="video/mp4")
