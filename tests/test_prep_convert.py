import json
import os
import shutil

import pandas as pd
import pytest

from helpers import CLIP_ID, NAV_T_ORIGIN_NS, make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.egomotion import EGO_COLUMNS

def test_convert_writes_the_standard_clip(tmp_path):
    raw = make_raw_clip(tmp_path / "raw", drop={"CAM_P_L": {40}})
    out = convert_clip(raw, tmp_path / "processed", PrepConfig())
    assert out == tmp_path / "processed" / CLIP_ID
    for name in ["meta.json", "calibration.json", "egomotion.parquet", "quality.json"]:
        assert (out / name).is_file()
    for cam in ["CAM_P_F", "CAM_P_L"]:
        assert (out / "camera" / f"{cam}.timestamps.parquet").is_file()
    assert not list(out.rglob("*.mp4")) and not list(out.rglob("*.jpg"))  # images stay in the raw clip

    ts = pd.read_parquet(out / "camera" / "CAM_P_L.timestamps.parquet")
    assert list(ts.columns) == ["frame_idx", "t_us", "src_name"]
    assert len(ts) == 89 and ts["frame_idx"].tolist() == list(range(89))
    assert ts["t_us"].iloc[0] == 0 and ts["t_us"].is_monotonic_increasing
    assert all((raw / "CAMERA" / "CAM_P_L" / n).is_file() for n in ts["src_name"])

    meta = json.loads((out / "meta.json").read_text())
    assert meta["clip_id"] == CLIP_ID and meta["vehicle"] == "VF6_01"
    assert meta["t_origin_epoch_ns"] == NAV_T_ORIGIN_NS
    assert meta["cameras"] == ["CAM_P_F", "CAM_P_L"]
    assert meta["duration_us"] == pytest.approx(89 / 30 * 1e6, abs=1)
    assert meta["nav_clock_offset_s"] == pytest.approx(-18.0 + 0.028, abs=1e-3)
    assert meta["local_origin"]["lat"] == pytest.approx(21.0)
    assert meta["sensor_offset_ms"] == {"CAM_P_F": -33.33}
    assert meta["source_dir"] == os.path.relpath(raw.resolve(), out.resolve())
    assert meta["frames"] == {"CAM_P_F": 90, "CAM_P_L": 89}
    assert "prep_version" in meta and meta["config"]["camera_gap_factor"] == 1.5

    ego = pd.read_parquet(out / "egomotion.parquet")
    assert list(ego.columns) == EGO_COLUMNS

    cal = json.loads((out / "calibration.json").read_text())
    assert cal["period_id"] == "new" and "NAV" in cal["extrinsics"]

    quality = json.loads((out / "quality.json").read_text())
    assert quality["thresholds"] == PrepConfig().thresholds()
    assert [(iv["kind"], iv.get("camera")) for iv in quality["intervals"]] == [("camera_gap", "CAM_P_L")]
    assert not list((tmp_path / "processed").glob(".*"))  # no temp folder left


def test_wheel_speed_mismatch_is_reported(tmp_path):
    raw = make_raw_clip(tmp_path / "raw", cams=("CAM_P_F",), speed_kmh=50.0)
    out = convert_clip(raw, tmp_path / "processed", PrepConfig())
    kinds = [iv["kind"] for iv in json.loads((out / "quality.json").read_text())["intervals"]]
    assert kinds == ["speed_mismatch"]


def test_camera_subset(tmp_path):
    raw = make_raw_clip(tmp_path / "raw")
    out = convert_clip(raw, tmp_path / "processed", PrepConfig(), cameras=["CAM_P_L"])
    assert json.loads((out / "meta.json").read_text())["cameras"] == ["CAM_P_L"]
    assert not (out / "camera" / "CAM_P_F.timestamps.parquet").exists()


def test_existing_output_needs_overwrite(tmp_path):
    raw = make_raw_clip(tmp_path / "raw", cams=("CAM_P_F",))
    convert_clip(raw, tmp_path / "processed", PrepConfig())
    with pytest.raises(FileExistsError):
        convert_clip(raw, tmp_path / "processed", PrepConfig())
    convert_clip(raw, tmp_path / "processed", PrepConfig(), overwrite=True)


def test_failure_leaves_no_partial_clip(tmp_path):
    raw = make_raw_clip(tmp_path / "raw", cams=("CAM_P_F",))
    shutil.rmtree(raw / "OTHERS" / "NAV")
    with pytest.raises(FileNotFoundError):
        convert_clip(raw, tmp_path / "processed", PrepConfig())
    assert not any((tmp_path / "processed").iterdir())


def test_clip_without_pinhole_cameras_raises(tmp_path):
    raw = make_raw_clip(tmp_path / "raw", cams=("CAM_F_F",))
    with pytest.raises(FileNotFoundError, match="CAM_P_"):
        convert_clip(raw, tmp_path / "processed", PrepConfig())
