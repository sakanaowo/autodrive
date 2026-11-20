"""Camera frames for the UI: original JPG bytes, or a downscaled copy for the player (cached)."""

from __future__ import annotations

from functools import lru_cache

import cv2

from .catalog import BadRequest, Catalog, NotFound
from .data import prepared

MAX_W = 4096
JPEG_QUALITY = 75  # 640 px: ~70 KB, 960 px: ~150 KB on VF frames


@lru_cache(maxsize=600)  # one 20 s clip of CAM_P_F; <= ~90 MB at 960 px
def _scaled(path: str, w: int) -> bytes:
    img = cv2.imread(path)
    if img is None:
        raise NotFound(f"cannot read {path} (source_dir moved? re-run the converter)")
    h0, w0 = img.shape[:2]
    if w >= w0:
        return _original(path)
    img = cv2.resize(img, (w, max(1, round(h0 * w / w0))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"cannot encode {path}")
    return buf.tobytes()


def _original(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError as e:
        raise NotFound(f"cannot read {path} (source_dir moved? re-run the converter)") from e


def frame_jpeg(cat: Catalog, clip_id: str, camera: str, idx: int, w: int | None = None) -> bytes:
    clip = prepared(cat, clip_id)
    if camera not in clip.frame_name or not 0 <= idx < len(clip.frame_name[camera]):
        raise NotFound(f"{clip_id}: no frame {idx} of {camera}")
    if w is not None and not 1 <= w <= MAX_W:
        raise BadRequest(f"w must be 1..{MAX_W}")
    path = str(clip.source / "CAMERA" / camera / clip.frame_name[camera][idx])
    return _original(path) if w is None else _scaled(path, w)
