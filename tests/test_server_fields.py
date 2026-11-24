import pytest

from tagdrive.server.catalog import Catalog
from tagdrive.server.fields import fields


@pytest.fixture(scope="module")
def ws(ui_ws):
    return {**ui_ws, "cat": Catalog(ui_ws["cfg"])}


def _rows(sec):
    return {r["name"]: r for r in sec["rows"]}


def test_egomotion_row_at_t(ws):
    f = fields(ws["cat"], ws["clip_id"], 2.0)["sections"]
    ego = _rows(f["egomotion"])
    assert set(ego) >= {"t_us", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "pos_std", "heading_std"}
    assert ego["t_us"]["value"] == pytest.approx(2_000_000, abs=10_000) and ego["t_us"]["unit"] == "µs"
    assert ego["(tính) tốc độ"]["value"] == pytest.approx(10.0, abs=0.1)
    assert ego["(tính) yaw"]["value"] == pytest.approx(0.0, abs=1.0)  # driving east
    assert ego["x"]["desc"].startswith("vị trí")


def test_raw_csv_rows_and_files(ws):
    f = fields(ws["cat"], ws["clip_id"], 0.16)["sections"]
    nav = _rows(f["nav"])
    assert nav["V_2D" if "V_2D" in nav else "Ve"]["value"] == pytest.approx(10.0, abs=0.01)
    assert nav["Latitude"]["unit"] == "độ" and "Timestamp" in nav
    assert "imu" in f and "vehicle_info" in f
    assert _rows(f["lidar"])["t"]["value"] == pytest.approx(0.15)
    frames = _rows(f["frames"])
    assert frames["CAM_P_F"]["value"] == "frame 4"  # 0.16 s at 30 Hz
    assert _rows(f["meta"])["clip_id"]["value"] == ws["clip_id"]


def test_values_are_json_safe(ws):
    import json

    json.dumps(fields(ws["cat"], ws["clip_id"], 5.0), allow_nan=False)


def test_calibration_positions(ws):
    cal = _rows(fields(ws["cat"], ws["clip_id"], 1.0)["sections"]["calibration"])
    assert "period_id" in cal and "LIDAR_TOP" in cal
    assert cal["LIDAR_TOP"]["unit"] == "m" and len(cal["LIDAR_TOP"]["value"].split(", ")) == 3
    assert "hướng nhìn" in cal["LIDAR_TOP"]["desc"]
