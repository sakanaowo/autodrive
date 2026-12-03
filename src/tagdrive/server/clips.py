"""Raw clips: list the folders of data/raw, check a clip folder on disk, link one into data/raw (never a copy)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from tagdrive.data.calib import load_calibration_period
from tagdrive.data.frames import stamped_images
from tagdrive.data.loaders.image_folder import clip_date, clip_vehicle

from tagdrive.train.conversation import VF_CAMERAS

from .paths import allowed_directory

NUM_CAMERAS = len(VF_CAMERAS)

router = APIRouter(prefix="/api/clips")


def check_raw_clip(path: str | Path) -> list[str]:
    """What a raw VF clip folder lacks, one line each; an empty list means it can enter data/raw.

    Needs the 8 `CAMERA/CAM_P_*` folders, a NAV csv under `OTHERS`, and calibration files whose extrinsics period
    covers the date in the folder name (the calibration is shared per vehicle and split by date)."""
    path = Path(path)
    return _raw_clip_issues(path, _camera_count(path))


def _camera_count(path: Path) -> int:
    return len(VF_CAMERAS) - len(_missing_cameras(path))


def _missing_cameras(path: Path) -> list[str]:
    return [camera for camera in VF_CAMERAS if not (path / "CAMERA" / camera).is_dir()]


def quick_clip_issues(path: Path, camera_count: int | None = None) -> list[str]:
    missing: list[str] = []
    if camera_count is None:
        camera_count = _camera_count(path)
    if camera_count < NUM_CAMERAS:
        missing.append(f"CAMERA/CAM_P_* (có {camera_count}/{NUM_CAMERAS} camera)")
    others = path / "OTHERS"
    if not others.is_dir() or not any("NAV" in p.relative_to(others).as_posix() and p.is_file()
                                      for p in others.rglob("*.csv")):
        missing.append("OTHERS/*NAV*.csv")
    return missing


def _raw_clip_issues(path: Path, camera_count: int) -> list[str]:
    missing = quick_clip_issues(path, camera_count)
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


@router.get("/inspect")
def inspect_clip(request: Request, path: str) -> dict:
    src = allowed_directory(request, path)
    return {"clip_id": src.name, **_checked_clip(src)}


@router.post("")
def add_clip(request: Request, body: ClipBody) -> dict:
    src = allowed_directory(request, body.path, allow_picked=True)
    if not src.name:
        raise HTTPException(422, {"message": "Thư mục không có tên", "missing": []})
    missing = check_raw_clip(src)
    if missing:
        raise HTTPException(422, {"message": "Thư mục clip còn thiếu", "missing": missing,
                                  "missing_cameras": _missing_cameras(src)})
    raw = allowed_directory(request, request.app.state.data_root.resolve() / "raw", allow_missing=True)
    raw.mkdir(parents=True, exist_ok=True)
    link = raw / src.name
    try:
        link.symlink_to(src, target_is_directory=True)
    except FileExistsError:
        raise HTTPException(409, {"code": "clip_already_added"}) from None
    return {"clip_id": src.name}
