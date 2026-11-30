"""Raw VF clip folder -> standard clip folder (see docs/ai/design/*-feature-vf-dataset-prep.md).

<out_root>/<clip_id>/
  meta.json  calibration.json  egomotion.parquet  quality.json
  camera/<CAM>.timestamps.parquet   (frame_idx, t_us, src_name)

Images stay as the raw JPGs: the timestamp tables index them and meta.json records source_dir, relative to the
clip folder, so a copy of the whole data tree keeps working.
The clip is written to a hidden temp folder and renamed at the end, so a failed run leaves nothing.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import tagdrive
from tagdrive.data.calib import load_calibration_period, load_sensor_extrinsic
from tagdrive.data.frames import stamped_images
from tagdrive.data.loaders.image_folder import clip_date
from tagdrive.data.nav import epoch_ns

from . import quality
from .config import PrepConfig
from .egomotion import load_nav_egomotion


def _one_csv(folder: Path) -> Path:
    found = sorted(folder.glob("*.csv"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one CSV in {folder}, found {len(found)}")
    return found[0]


def index_camera(jpg_dir: Path, t_origin_ns: int) -> pd.DataFrame:
    """Every stamped image of a camera folder, oldest first, on the clip time base."""
    stamped = stamped_images(jpg_dir)
    return pd.DataFrame(
        {
            "frame_idx": np.arange(len(stamped), dtype=np.int32),
            "t_us": np.array([(ns - t_origin_ns) // 1000 for ns, _ in stamped], dtype=np.int64),
            "src_name": [p.name for _, p in stamped],
        }
    )


def raw_cameras(raw_dir: Path) -> list[str]:
    """Pinhole cameras (CAM_P_*) present in the raw clip."""
    return sorted(p.name for p in (raw_dir / "CAMERA").glob("CAM_P_*") if p.is_dir())


def convert_clip(raw_dir: str | Path, out_root: str | Path, cfg: PrepConfig,
                 cameras: list[str] | None = None, overwrite: bool = False) -> Path:
    raw_dir, out_root = Path(raw_dir), Path(out_root)
    clip_id = raw_dir.name
    final, tmp = out_root / clip_id, out_root / f".{clip_id}.tmp"
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} exists (pass overwrite=True to replace it)")
    cameras = sorted(cameras or raw_cameras(raw_dir))
    if not cameras:
        raise FileNotFoundError(f"no CAM_P_* folders in {raw_dir / 'CAMERA'}")

    out_root.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        _write_clip(raw_dir, tmp, cfg, cameras)
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return final


def _write_clip(raw_dir: Path, out: Path, cfg: PrepConfig, cameras: list[str]) -> None:
    day = clip_date(raw_dir)
    calib_dir = raw_dir / "Calibration_params"
    nav_csv = _one_csv(raw_dir / "OTHERS" / "NAV")
    vi_csv = _one_csv(raw_dir / "OTHERS" / "VEHICLE_INFO")
    t_origin_ns = min(stamped_images(raw_dir / "CAMERA" / cam)[0][0] for cam in cameras)
    out.mkdir(parents=True)

    calib = load_calibration_period(calib_dir, day)
    (out / "calibration.json").write_text(json.dumps(calib, indent=1))

    ego, nav_info = load_nav_egomotion(nav_csv, load_sensor_extrinsic(calib_dir, day, "NAV"), t_origin_ns)
    ego.to_parquet(out / "egomotion.parquet", index=False)

    (out / "camera").mkdir()
    stamps = {cam: index_camera(raw_dir / "CAMERA" / cam, t_origin_ns) for cam in cameras}
    for cam, ts in stamps.items():
        ts.to_parquet(out / "camera" / f"{cam}.timestamps.parquet", index=False)

    vi = pd.read_csv(vi_csv, dtype={"Timestamp": str}, usecols=["Timestamp", "vehicle_speed"])
    vi_t = (epoch_ns(vi["Timestamp"]) - t_origin_ns) // 1000
    order = np.argsort(vi_t, kind="stable")
    intervals = [iv for cam in cameras for iv in quality.camera_gaps(stamps[cam]["t_us"].to_numpy(), cam,
                                                                      cfg.camera_gap_factor)]
    intervals += quality.nav_poor(ego, cfg.pos_std_max_m, cfg.heading_std_max_deg)
    intervals += quality.speed_mismatch(ego, vi_t[order], vi["vehicle_speed"].to_numpy()[order] / 3.6,
                                        cfg.speed_diff_max_mps, cfg.speed_mismatch_min_s)
    (out / "quality.json").write_text(json.dumps({"thresholds": cfg.thresholds(), "intervals": intervals}, indent=1))

    meta = {
        "clip_id": raw_dir.name,
        "source_dir": os.path.relpath(raw_dir.resolve(), out.resolve().parent / raw_dir.name),
        "vehicle": calib["vehicle"],
        "t_origin_epoch_ns": int(t_origin_ns),
        "duration_us": int(max(s["t_us"].iloc[-1] for s in stamps.values())),
        "cameras": cameras,
        "frames": {cam: len(s) for cam, s in stamps.items()},
        "local_origin": nav_info["local_origin"],
        "nav_clock_offset_s": nav_info["nav_clock_offset_s"],
        "sensor_offset_ms": calib["sensor_offset_ms"],
        "prep_version": tagdrive.__version__,
        "config": asdict(cfg),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
