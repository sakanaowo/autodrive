import json

import pytest

from tagdrive.prep.sample import InvalidSample, PreparedClip
from tagdrive.server.catalog import Catalog
from tagdrive.server.samples import sample_b, t0s


@pytest.fixture(scope="module")
def ws(ui_ws):
    return {**ui_ws, "cat": Catalog(ui_ws["cfg"])}


def test_t0s_match_valid_t0s(ws):
    r = t0s(ws["cat"], ws["clip_id"])
    clip = PreparedClip(ws["cat"].clip_dir(ws["clip_id"]))
    ok = [t for t, s in zip(r["t0_us"], r["status"]) if s == "ok"]
    assert ok == clip.valid_t0s(cameras=clip.cameras).tolist()
    assert r["status"][0] == "image_window" and r["camera"][0]  # no 4 frames before 0 s
    assert sum(r["counts"].values()) == len(r["t0_us"])
    json.dumps(r)


def test_invalid_sample_says_why(ws):
    clip = PreparedClip(ws["cat"].clip_dir(ws["clip_id"]))
    with pytest.raises(InvalidSample) as e:
        clip.check(0, clip.cameras)
    assert e.value.kind == "image_window" and e.value.camera in clip.cameras


def test_sample_b_times_and_keys(ws):
    s = sample_b(ws["cat"], ws["clip_id"], ws["kf_us"])
    assert s["valid"] and len(s["times_us"]["history"]) == 16 and len(s["times_us"]["future"]) == 64
    assert s["times_us"]["images"][-1] == ws["kf_us"] and s["history_xyz"][-1] == [0.0, 0.0, 0.0]
    keys = {k["name"]: k for k in s["keys"]}
    assert keys["ego_future_xyz"]["shape"] == [64, 3] and keys["image_frames"]["shape"][:3] == [2, 4, 3]
    assert keys["ego_t0_frame_idx"]["value"] == 3 and isinstance(keys["t0_us"]["value"], int)
    assert len(s["absolute_timestamps"]) == len(s["camera_names"]) and s["ego_t_us"]
    json.dumps(s, allow_nan=False)
    bad = sample_b(ws["cat"], ws["clip_id"], 0)
    assert not bad["valid"] and bad["kind"] == "image_window"


def test_t0s_report_egomotion_and_camera_spans(ui_ws):
    from tagdrive.server.catalog import Catalog
    from tagdrive.server.samples import t0s

    r = t0s(Catalog(ui_ws["cfg"]), ui_ws["clip_id"])
    (e0, e1), (c0, c1) = r["ego_span_s"], r["camera_span_s"]
    assert e0 <= c0 < c1 <= e1  # NAV runs longer than the cameras: the trajectory may reach outside the images
