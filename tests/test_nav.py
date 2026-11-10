import numpy as np
import pandas as pd
import pytest

from tagdrive.data.nav import load_nav_ego

T0 = 1772503935.0


def write_nav(path, heading_deg=0.0, speed=10.0, start=T0 - 5, seconds=20.0, hz=100.0):
    """Vehicle driving straight from (21.0 N, 105.8 E) at a constant compass heading."""
    ep = start + np.arange(int(seconds * hz)) / hz
    d = speed * (ep - ep[0])
    north, east = d * np.cos(np.radians(heading_deg)), d * np.sin(np.radians(heading_deg))
    lat = 21.0 + north / 6378137.0 * 180 / np.pi
    lon = 105.8 + east / (6378137.0 * np.cos(np.radians(21.0))) * 180 / np.pi
    ts = [f"{int(e)}-{int(round((e % 1) * 1e9)):09d}" for e in ep]
    pd.DataFrame({"Timestamp": ts, "Latitude": lat, "Longitude": lon, "Heading": heading_deg,
                  "V_2D": speed}).to_csv(path, index=False)
    return path


def test_nav_is_resampled_to_10hz_over_requested_window(tmp_path):
    ego = load_nav_ego(write_nav(tmp_path / "nav.csv"), t0_epoch=T0, t_end=4.0)
    np.testing.assert_allclose(ego.t, np.arange(0, 4.0 + 1e-9, 0.1), atol=1e-9)
    np.testing.assert_allclose(ego.speed, 10.0)


def test_driving_north_moves_along_local_y_with_heading_pi_over_2(tmp_path):
    ego = load_nav_ego(write_nav(tmp_path / "nav.csv", heading_deg=0.0), t0_epoch=T0, t_end=4.0)
    np.testing.assert_allclose(np.diff(ego.y) / 0.1, 10.0, rtol=1e-3)
    np.testing.assert_allclose(ego.x - ego.x[0], 0.0, atol=1e-3)
    np.testing.assert_allclose(ego.heading, np.pi / 2, atol=1e-6)


def test_driving_east_has_heading_zero(tmp_path):
    ego = load_nav_ego(write_nav(tmp_path / "nav.csv", heading_deg=90.0), t0_epoch=T0, t_end=4.0)
    np.testing.assert_allclose(np.diff(ego.x) / 0.1, 10.0, rtol=1e-3)
    np.testing.assert_allclose(ego.heading, 0.0, atol=1e-6)


def test_heading_is_unwrapped_across_north(tmp_path):
    path = write_nav(tmp_path / "nav.csv")
    df = pd.read_csv(path, dtype={"Timestamp": str})
    df["Heading"] = np.where(np.arange(len(df)) % 2, 359.0, 1.0)  # jitter around north
    df.to_csv(path, index=False)
    ego = load_nav_ego(path, t0_epoch=T0, t_end=2.0)
    assert np.ptp(ego.heading) < 0.05  # no 2*pi jumps


def test_window_outside_nav_coverage_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="NAV"):
        load_nav_ego(write_nav(tmp_path / "nav.csv", seconds=6.0), t0_epoch=T0, t_end=4.0)
