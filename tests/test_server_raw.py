import pytest

from tagdrive.server import raw
from tagdrive.server.catalog import Catalog


@pytest.fixture(scope="module")
def ws(ui_ws):
    return {**ui_ws, "cat": Catalog(ui_ws["cfg"])}


def test_sensor_timing(ws):
    s = raw.sensors(ws["cat"], ws["clip_id"])
    by = {x["name"]: x for x in s["sensors"]}
    assert {"CAM_P_F", "CAM_P_L", "LIDAR_TOP", "NAV", "IMU", "VEHICLE_INFO"} <= set(by)
    assert by["CAM_P_F"]["kind"] == "camera" and by["CAM_P_F"]["rate_hz"] == pytest.approx(30, rel=0.02)
    assert by["CAM_P_F"]["n"] == 300 and by["CAM_P_F"]["start_s"] == pytest.approx(0.0)
    assert by["LIDAR_TOP"]["kind"] == "lidar" and by["LIDAR_TOP"]["rate_hz"] == pytest.approx(10, rel=0.02)
    assert by["LIDAR_TOP"]["start_s"] == pytest.approx(0.05)
    assert by["NAV"]["rate_hz"] == pytest.approx(100, rel=0.02)
    assert by["NAV"]["start_s"] == pytest.approx(-2.0, abs=0.05) and by["NAV"]["end_s"] == pytest.approx(18.0, abs=0.05)
    assert by["IMU"]["rate_hz"] == pytest.approx(400, rel=0.02)
    assert s["camera_span"] == pytest.approx([0.0, 299 / 30], abs=1e-3)


def test_nav_path_whole_file(ws):
    p = raw.nav_path(ws["cat"], ws["clip_id"])
    assert p["t"][0] == pytest.approx(-2.0, abs=0.05) and p["t"][-1] > 17.5
    assert len(p["t"]) == len(p["east"]) == len(p["north"]) == len(p["speed"])
    assert 150 < len(p["t"]) < 250  # ~10 Hz
    i = len(p["t"]) // 2
    v_east = (p["east"][i + 10] - p["east"][i]) / (p["t"][i + 10] - p["t"][i])
    assert v_east == pytest.approx(10.0, rel=0.05) and abs(p["north"][i]) < 1.0
    assert p["speed"][i] == pytest.approx(10.0, abs=0.2)


def test_lidar_nearest_sweep_in_vehicle_frame(ws):
    d = raw.lidar(ws["cat"], ws["clip_id"], 0.16)
    assert d["available"] and d["t"] == pytest.approx(0.15)
    assert d["n_sweeps"] == 3
    pts = d["points"]
    assert len(pts) == 400  # the 200 m point is outside the radius
    xs = [p[0] for p in pts]
    assert min(xs) == pytest.approx(9.9, abs=0.01) and max(xs) == pytest.approx(11.9, abs=0.01)  # + LIDAR_POS x
    assert pts[0][2] == pytest.approx(1.9, abs=0.01)


def test_lidar_downsamples(ws):
    d = raw.lidar(ws["cat"], ws["clip_id"], 0.0, max_points=50)
    assert len(d["points"]) == 50


def test_camera_frame_times(ws):
    c = raw.cameras(ws["cat"], ws["clip_id"])
    assert set(c["frame_t"]) == {"CAM_P_F", "CAM_P_L"}
    assert len(c["frame_t"]["CAM_P_F"]) == 300 and c["frame_t"]["CAM_P_F"][1] == pytest.approx(1 / 30, abs=1e-4)
