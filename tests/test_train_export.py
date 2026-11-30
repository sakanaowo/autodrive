import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from helpers import make_raw_clip
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.train.conversation import build_messages, image_items, ordered_cameras
from tagdrive.train.export import evenly_spaced, export_phase1, pack_phase1, read_samples, resolve
from tagdrive.train.tokens import TrajTokenizer

pytest.importorskip("alpamayo2_super")
pytest.importorskip("hydra")

# trajectory tokenizer settings of nvidia/Alpamayo2-Super config.json (checked 2026-11-24)
CKPT = {
    "hist_traj_tokenizer_cfg": {"_target_": "alpamayo2_super.models.delta_tokenizer.DeltaTrajectoryTokenizer",
                                "pad_origin_at_beginning": False},
    "future_traj_tokenizer_cfg": {
        "_recursive_": False,
        "_target_": "alpamayo2_super.action_space.discrete_action_space.DiscreteTrajectoryTokenizer",
        "action_space_cfg": {"_target_": "alpamayo2_super.action_space.UnicycleAccelCurvatureActionSpace",
                             "a_lambda": 1e-4, "a_ridge": 1e-4, "accel_bounds": [-9.8, 9.8],
                             "accel_mean": 0.02902694707164455, "accel_std": 0.6810426736454882,
                             "curvature_bounds": [-0.33, 0.33], "curvature_mean": 0.0002692167976330542,
                             "curvature_std": 0.026148280660833106, "dt": 0.1, "kappa_lambda": 1e-4,
                             "kappa_ridge": 1e-4, "n_waypoints": 64, "theta_lambda": 1e-6, "theta_ridge": 1e-8,
                             "v_lambda": 1e-6, "v_ridge": 1e-4},
        "dims_max": [10, 10], "dims_min": [-10, -10], "num_bins": 3000},
    "history_vocab_size": 1000, "future_vocab_size": 3000,
    "tokens_per_history_traj": 45, "tokens_per_future_traj": 128,
}


@pytest.fixture(scope="module")
def ckpt_config(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "config.json"
    path.write_text(json.dumps(CKPT))
    return path


@pytest.fixture(scope="module")
def tok(ckpt_config):
    return TrajTokenizer.from_config(ckpt_config)


def _turn(t, speed=10.0, radius=40.0):
    """Left turn at constant speed through the origin at t = 0, poses in the t0 frame."""
    yaw = speed * t / radius
    xyz = np.stack([radius * np.sin(yaw), radius * (1 - np.cos(yaw)), np.zeros_like(t)], axis=1)
    return xyz, Rotation.from_euler("z", yaw[:, None]).as_matrix()


# tokens


def test_token_counts_and_range(tok):
    hx, hr = _turn(np.arange(-15, 1) * 0.1)
    fx, fr = _turn(np.arange(1, 65) * 0.1)
    h = tok.encode_history(hx, hr)
    f = tok.encode_future(hx, hr, fx, fr)
    assert h.shape == (45,) and 0 <= h.min() and h.max() < 1000
    assert f.shape == (128,) and 0 <= f.min() and f.max() < 3000


def test_round_trip_is_close(tok):
    hx, hr = _turn(np.arange(-15, 1) * 0.1)
    fx, fr = _turn(np.arange(1, 65) * 0.1)
    dec, _ = tok.decode_future(hx, hr, tok.encode_future(hx, hr, fx, fr))
    # 64 m of a 40 m-radius turn: curvature bins (~1.7e-4 1/m) add up to ~0.11 m at the end
    assert np.linalg.norm(dec[:, :2] - fx[:, :2], axis=1).max() < 0.2
    err = np.abs(tok.decode_history(tok.encode_history(hx, hr)) - hx).max(axis=0)
    assert err[0] < 0.02 and err[1] < 0.02
    # z: a 0 m step falls between two bins (range +-10 m, 1000 bins) and decodes as +1 cm, 15 steps add up
    assert err[2] == pytest.approx(0.15, abs=0.01)


def test_missing_settings_raise(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"history_vocab_size": 1000}))
    with pytest.raises(KeyError):
        TrajTokenizer.from_config(path)


# conversation


def test_cameras_follow_alpamayo_order():
    assert ordered_cameras(["CAM_P_R", "CAM_P_F", "CAM_P_FL"]) == ["CAM_P_FL", "CAM_P_F", "CAM_P_R"]
    with pytest.raises(KeyError):
        ordered_cameras(["CAM_X"])


def test_messages_layout():
    images = {"CAM_P_F": ["f0.jpg", "f1.jpg"], "CAM_P_FL": ["l0.jpg", "l1.jpg"]}
    system, user, assistant = build_messages(images, 45, 128)
    assert [m["role"] for m in (system, user, assistant)] == ["system", "user", "assistant"]
    content = user["content"]
    assert content[:4] == [{"type": "text", "text": "Front left camera: "}, {"type": "text", "text": "frame 0 "},
                           {"type": "image", "image": "l0.jpg"}, {"type": "text", "text": "frame 1 "}]
    assert [c["image"] for c in content if c["type"] == "image"] == ["l0.jpg", "l1.jpg", "f0.jpg", "f1.jpg"]
    texts = [c["text"] for c in content if c["type"] == "text"]
    assert texts[-2].count("<|traj_history|>") == 45
    assert texts[-1] == "output the future trajectory."
    assert assistant["content"][0]["text"].count("<|traj_future|>") == 128


def test_camera_subset():
    images = {"CAM_P_F": ["f0.jpg"], "CAM_P_B": ["b0.jpg"]}
    assert [c["image"] for c in image_items(images, ["CAM_P_F"]) if c["type"] == "image"] == ["f0.jpg"]


# export on a synthetic clip (driving east at 10 m/s)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, ckpt_config):
    root = tmp_path_factory.mktemp("phase1")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    prepared = convert_clip(raw, root / "processed", PrepConfig())
    out = root / "samples"
    meta = export_phase1([prepared], out, config_path=ckpt_config)
    return out, meta, prepared


def test_export_writes_every_valid_t0(dataset):
    out, meta, prepared = dataset
    from tagdrive.prep.sample import PreparedClip

    meta2, records = read_samples(out)
    assert meta2 == meta and meta["format"] == "tagdrive-phase1/v1"
    assert len(records) == meta["num_samples"] == len(PreparedClip(prepared).valid_t0s()) > 0
    assert meta["traj_tokenizer"]["tokens_per_history_traj"] == 45


def test_record_content(dataset):
    out, meta, _ = dataset
    _, records = read_samples(out)
    r = records[0]
    clip = meta["clips"][r["clip_id"]]
    # only what training reads: the collate rebuilds the conversation, the split is per clip in dataset.json
    assert set(r) == {"id", "clip_id", "t0_us", "cameras", "images", "history_tokens", "future_tokens", "arrays"}
    assert r["cameras"] == ["CAM_P_F", "CAM_P_L"] and "split" not in clip
    assert all(len(v) == 4 for v in r["images"].values())
    assert not Path(clip["source_dir"]).is_absolute() and not Path(clip["prepared_dir"]).is_absolute()
    assert all((resolve(out, clip["source_dir"]) / p).exists() for v in r["images"].values() for p in v)
    assert len(r["history_tokens"]) == 45 and len(r["future_tokens"]) == 128
    a = np.load(out / r["arrays"])
    assert a["ego_history_xyz"].shape == (16, 3) and a["ego_future_rot"].shape == (64, 3, 3)
    assert "action" not in a
    np.testing.assert_allclose(a["ego_future_xyz"][-1], [64.0, 0.0, 0.0], atol=0.05)  # 6.4 s at 10 m/s


def test_checks_file(dataset):
    out, meta, _ = dataset
    checks = json.loads((out / "checks.json").read_text())
    _, records = read_samples(out)
    assert checks["num_samples"] == meta["num_samples"] and set(checks["per_sample"]) == {r["id"] for r in records}
    assert checks["future_xy_err_max_m"]["max"] < 0.1 and checks["saturated_tokens"] == 0


def test_splits_go_per_clip(dataset, ckpt_config, tmp_path):
    _, _, prepared = dataset
    cid = prepared.name
    meta = export_phase1([prepared], tmp_path / "s", config_path=ckpt_config, splits={cid: "test"})
    assert meta["clips"][cid]["split"] == "test"


def test_tokens_match_arrays(dataset, tok):
    out, _, _ = dataset
    _, records = read_samples(out)
    r = records[len(records) // 2]
    a = np.load(out / r["arrays"])
    assert tok.encode_future(a["ego_history_xyz"], a["ego_history_rot"], a["ego_future_xyz"],
                             a["ego_future_rot"]).tolist() == r["future_tokens"]


# pack


def test_evenly_spaced_keeps_ends():
    records = [{"id": i} for i in range(10)]
    assert [r["id"] for r in evenly_spaced(records, 4)] == [0, 3, 6, 9]
    assert len(evenly_spaced(records, 50)) == 10


def test_pack_is_self_contained(dataset, tmp_path):
    import shutil

    out, _, _ = dataset
    _, records = read_samples(out)
    ids = [records[0]["id"], records[-1]["id"]]
    pack = tmp_path / "pack"
    pack_phase1(out, pack, ids)

    moved = tmp_path / "elsewhere"
    shutil.move(pack, moved)
    meta, packed = read_samples(moved)
    assert [r["id"] for r in packed] == ids and meta["num_samples"] == 2
    (cid, clip), = meta["clips"].items()
    assert clip["source_dir"] == f"clips/{cid}" and clip["num_samples"] == 2
    root = resolve(moved, clip["source_dir"])
    assert all((root / p).exists() for r in packed for v in r["images"].values() for p in v)
    assert (resolve(moved, clip["prepared_dir"]) / "calibration.json").exists()
    np.testing.assert_array_equal(np.load(moved / packed[0]["arrays"])["ego_future_xyz"],
                                  np.load(out / records[0]["arrays"])["ego_future_xyz"])
    assert meta["packed_from"] == os.path.relpath(out.resolve(), moved.resolve())


def test_pack_rejects_unknown_ids(dataset, tmp_path):
    out, _, _ = dataset
    with pytest.raises(KeyError):
        pack_phase1(out, tmp_path / "pack", ["nope/0"])


# actions of the future tokenizer


def test_actions_from_tokens_match_the_real_path(dataset, tok):
    out, _, _ = dataset
    _, records = read_samples(out)
    r = records[len(records) // 2]
    a = np.load(out / r["arrays"])
    real = tok.future_actions(a["ego_history_xyz"], a["ego_history_rot"], a["ego_future_xyz"], a["ego_future_rot"])
    dec = tok.actions_from_tokens(r["future_tokens"])
    assert real.shape == dec.shape == (64, 2)
    np.testing.assert_allclose(real[5:-5], 0.0, atol=0.05)  # synthetic clip: straight at constant speed
    s = tok.future.action_space
    half_bin = np.array([float(s.accel_std), float(s.curvature_std)]) * 20 / 2999 / 2  # bins over [-10, 10] std
    assert (np.abs(real - dec) <= half_bin + 1e-6).all()
