"""Raw clips: list the folders of data/raw, check a clip folder on disk, link one into data/raw (never a copy)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from tagdrive.data.calib import load_calibration_period
from tagdrive.data.frames import stamped_images
from tagdrive.data.loaders.image_folder import clip_date, clip_vehicle

NUM_CAMERAS = 8

router = APIRouter(prefix="/api/clips")


def check_raw_clip(path: str | Path) -> list[str]:
    """What a raw VF clip folder lacks, one line each; an empty list means it can enter data/raw.

    Needs the 8 `CAMERA/CAM_P_*` folders, a NAV csv under `OTHERS`, and calibration files whose extrinsics period
    covers the date in the folder name (the calibration is shared per vehicle and split by date)."""
    path = Path(path)
    return _raw_clip_issues(path, _camera_count(path))


def _camera_count(path: Path) -> int:
    return sum(p.is_dir() for p in (path / "CAMERA").glob("CAM_P_*"))


def _raw_clip_issues(path: Path, camera_count: int) -> list[str]:
    missing: list[str] = []
    if camera_count < NUM_CAMERAS:
        missing.append(f"CAMERA/CAM_P_* (có {camera_count}/{NUM_CAMERAS} camera)")
    others = path / "OTHERS"
    if not others.is_dir() or not any("NAV" in p.relative_to(others).as_posix() for p in others.rglob("*.csv")):
        missing.append("OTHERS/*NAV*.csv")
    calib_dir = path / "Calibration_params"
    if not calib_dir.is_dir():
        missing.append("Calibration_params/")
        return missing
    try:
        load_calibration_period(calib_dir, clip_date(path))
    except (FileNotFoundError, ValueError, KeyError) as e:
        missing.append(f"Calibration_params: {e}")
    return missing


def _checked_clip(path: Path) -> dict:
    try:
        date = clip_date(path).isoformat()
    except ValueError:
        date = None
    try:
        frames = stamped_images(path / "CAMERA" / "CAM_P_F")
        duration = round((frames[-1][0] - frames[0][0]) / 1e9, 3)
    except OSError:
        duration = None
    camera_count = _camera_count(path)
    return {
        "date": date,
        "vehicle": clip_vehicle(path.name),
        "duration_s": duration,
        "camera_count": camera_count,
        "expected_camera_count": NUM_CAMERAS,
        "missing": _raw_clip_issues(path, camera_count),
    }


def raw_clips(data_root: Path) -> list[str]:
    raw = Path(data_root) / "raw"
    return sorted(p.name for p in raw.iterdir() if p.is_dir()) if raw.is_dir() else []


class ClipBody(BaseModel):
    path: str


@router.get("")
def list_clips(request: Request, check: bool = False, clip: list[str] | None = Query(None)) -> list[dict]:
    root = request.app.state.data_root
    selected = set(clip) if clip is not None else None
    rows = []
    for clip_id in raw_clips(root):
        if selected is not None and clip_id not in selected:
            continue
        row = {"clip_id": clip_id}
        if check:
            row.update(_checked_clip(root / "raw" / clip_id))
        rows.append(row)
    return rows


@router.post("")
def add_clip(request: Request, body: ClipBody) -> dict:
    src = Path(body.path)
    if not src.is_absolute():
        raise HTTPException(422, {"message": "Đường dẫn phải là đường dẫn tuyệt đối", "missing": []})
    if not src.is_dir():
        raise HTTPException(422, {"message": "Không có thư mục này", "missing": []})
    if not src.name:
        raise HTTPException(422, {"message": "Thư mục không có tên", "missing": []})
    missing = check_raw_clip(src)
    if missing:
        raise HTTPException(422, {"message": "Thư mục clip còn thiếu", "missing": missing})
    raw = Path(request.app.state.data_root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    link = raw / src.name
    if link.exists() or link.is_symlink():
        raise HTTPException(409, f"data/raw đã có clip tên {src.name}")
    link.symlink_to(src.resolve(), target_is_directory=True)
    return {"clip_id": src.name}
