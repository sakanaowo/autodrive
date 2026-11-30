import json

import pytest

from helpers import CLIP_ID, make_raw_clip
from tagdrive.pipeline import Run, StepExists
from tagdrive.pipeline.phase1 import p1_1_samples
from tagdrive.pipeline.preprocess import t1_standard_clip, t4_split
from tagdrive.train.export import read_samples
from test_train_export import CKPT


@pytest.fixture
def setup(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CKPT))
    return tmp_path, cfg


def test_smoke_samples_and_pack(setup):
    data, cfg = setup
    run = Run.open(data, "2026-11-26_smoke", [CLIP_ID])
    t1_standard_clip(run)
    p1_1_samples(run, config=cfg, pack_size=3)
    out = run.step_dir("P1.1")
    meta, records = read_samples(out)
    assert meta["num_samples"] == len(records) > 3 and "split" not in meta["clips"][CLIP_ID]
    assert json.loads((out / "checks.json").read_text())["num_samples"] == len(records)
    pmeta, packed = read_samples(out / "pack")
    assert len(packed) == 3 and packed[0]["id"] == records[0]["id"] and packed[-1]["id"] == records[-1]["id"]
    assert "pack/ gồm 3 mẫu" in run.record["steps"]["P1.1"]["note"]
    with pytest.raises(StepExists):
        p1_1_samples(run, config=cfg)

    # a reused train run: the pack holds exactly the samples it was trained on
    trained = data / "samples.txt"
    trained.write_text(f"{records[2]['id']}\n{records[1]['id']}  extra words\n")
    p1_1_samples(run, overwrite=True, config=cfg, pack_ids=trained)
    _, packed = read_samples(out / "pack")
    assert [r["id"] for r in packed] == [records[2]["id"], records[1]["id"]]


def test_full_has_splits_and_no_pack(setup):
    data, cfg = setup
    run = Run.open(data, "2026-11-26_full", [CLIP_ID])
    t1_standard_clip(run)
    t4_split(run)
    p1_1_samples(run, config=cfg)
    meta, _ = read_samples(run.step_dir("P1.1"))
    assert meta["clips"][CLIP_ID]["split"] == "train"
    assert not (run.step_dir("P1.1") / "pack").exists()
