import json

import numpy as np
import pandas as pd
import pytest

from helpers import NAV_T_ORIGIN_NS, FakeOpenAI, _stamp, make_raw_clip, write_laz

COC = json.dumps({"ego_behavior_schema": {"effect_on_ego_behavior": "Slow down for the car cutting in."}})
S1 = json.dumps({"visual_evidence_score": 0.9, "scene_factor_hallucination_score": 0.1, "explanation": "a"})
S2 = json.dumps({"behavior_match_score": 0.8, "longitudinal_match_score": 0.9, "lateral_match_score": 0.7,
                 "behavior_hallucination_score": 0.1, "explanation": "b"})
S3 = json.dumps({"decision_supported_by_video": 1.0, "causal_evidence_score": 0.75, "causal_consistency_score": 0.85,
                 "causal_hallucination_score": 0.05, "explanation": "c"})
NOTES = {
    "Quy trình A -> C.md": "Intro\n0. Chọn clip\n1. Meta action\n2. Chọn keyframe\n3. Cửa sổ\n4. VLM\n5. Kiểm tra\n",
    "A. Clip chuẩn.md": "# A\n![[pic.png]]\n",
}


def _add_raw_sensors(raw):
    """LiDAR sweeps at 0.05 / 0.15 / 0.25 s (a 2x2 m patch 10 m ahead + one point 200 m away) and an IMU CSV."""
    lid = raw / "LIDAR" / "LIDAR_TOP"
    lid.mkdir(parents=True)
    xs, ys = np.meshgrid(np.linspace(9, 11, 20), np.linspace(-1, 1, 20))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    pts = np.vstack([pts, [[200.0, 0.0, 0.0]]])
    for t in (0.05, 0.15, 0.25):
        write_laz(lid / f"{_stamp(NAV_T_ORIGIN_NS + int(t * 1e9))}.laz", pts)
    imu = raw / "OTHERS" / "IMU"
    imu.mkdir(parents=True)
    t = NAV_T_ORIGIN_NS + (np.arange(-2.0, 18.0, 1 / 400) * 1e9).astype(np.int64)
    pd.DataFrame({"Timestamp": [_stamp(v) for v in t], "ax": 0.0}).to_csv(imu / "imu.csv", index=False)


def _write_tracker_outputs(d, n_frames=300):
    """Two cars on CAM_P_F (30 Hz from t = 0): id 1 parallel at -2.2 m, id 2 cutting in from +3 m to 0."""
    d.mkdir(parents=True)
    rows = []
    for i in range(n_frames):
        t = i / 30
        rows.append({"frame": i, "t": t, "id": 1, "cls": "car", "conf": 0.9, "x1": 100, "y1": 800, "x2": 200,
                     "y2": 900, "x_fwd": 15.0, "y_lat": -2.2, "y_lat_l": -1.6, "y_lat_r": -2.8, "cut_bottom": False})
        if 60 <= i < 240:
            y = float(np.interp(t, [2.0, 6.0], [3.0, 0.0]))
            rows.append({"frame": i, "t": t, "id": 2, "cls": "suv", "conf": 0.8, "x1": 900, "y1": 700, "x2": 1100,
                         "y2": 850, "x_fwd": 12.0, "y_lat": y, "y_lat_l": y + 0.9, "y_lat_r": y - 0.9,
                         "cut_bottom": False})
    df = pd.DataFrame(rows)
    df.loc[(df.id == 1) & (df.frame == 5), ["x_fwd", "y_lat"]] = np.nan  # not projectable (real CSVs have these)
    df.to_csv(d / "tracks.csv", index=False)
    pd.DataFrame({"t": [0.0, 5.0], "left_m": [1.7, 1.8], "right_m": [-1.7, -1.6], "width_m": [3.4, 3.4],
                  "source": ["paint", "paint"]}).to_csv(d / "lane.csv", index=False)


@pytest.fixture(scope="session")
def ui_ws(tmp_path_factory):
    """Workspace like VF/: processed clip, cut-in outputs, one CoC run (fake OpenAI), review.yaml, vault."""
    pytest.importorskip("alpamayo2_super")
    from tagdrive.coc.config import CocConfig, Price
    from tagdrive.coc.openai_client import ResponsesClient
    from tagdrive.coc.pipeline import run_clip
    from tagdrive.prep.config import PrepConfig
    from tagdrive.prep.convert import convert_clip
    from tagdrive.schema import Tag, write_jsonl
    from tagdrive.server.config import UiConfig

    root = tmp_path_factory.mktemp("ws")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    _add_raw_sensors(raw)
    clip_dir = convert_clip(raw, root / "processed", PrepConfig())
    cid = clip_dir.name
    cut = root / "cut_in" / cid
    _write_tracker_outputs(cut)
    write_jsonl([Tag(cid, "cut_in", 2.5, 6.0, 0.9, "t@0", {"track_id": 2, "side": "right", "enter_s": 4.0})],
                cut / "tags.jsonl")
    sdk = FakeOpenAI([COC, S1, S2, S3])
    client = ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)})
    run_clip(clip_dir, root / "coc" / "run1", cut / "tags.jsonl", client, CocConfig())
    notes = root / "vault" / "04 - Notes" / "Dataset"
    notes.mkdir(parents=True)
    for name, text in NOTES.items():
        (notes / name).write_text(text)
    (root / "vault" / "98 - Attachments").mkdir()
    (root / "vault" / "98 - Attachments" / "pic.png").write_bytes(b"\x89PNG fake")
    (root / "secret.txt").write_text("outside the vault")
    cfg = UiConfig(processed_dir=root / "processed", coc_dir=root / "coc", cut_in_dir=root / "cut_in",
                   vault_dir=root / "vault")
    return {"cfg": cfg, "clip_id": cid, "run": "run1", "kf_us": 2_500_000, "root": root}
