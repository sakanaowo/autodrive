import json

import pytest
import yaml

from helpers import CLIP_ID, make_raw_clip
from tagdrive.pipeline import Run
from tagdrive.pipeline.phase1 import p1_1_samples
from tagdrive.pipeline.preprocess import t1_standard_clip
from tagdrive.prep.sample import PreparedClip
from tagdrive.train.export import export_phase1, read_samples
from tagdrive.train.phase2 import export_phase2
from tagdrive.train.tokens import TrajTokenizer
from test_train_export import CKPT


@pytest.fixture
def prepared_run(tmp_path):
    make_raw_clip(tmp_path / "raw", seconds=10.0, nav_end_s=18.0)
    run = Run.open(tmp_path, "2026-12-02_smoke", [CLIP_ID])
    t1_standard_clip(run)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CKPT))
    return run, config


def saturate_at(monkeypatch, target_us, target_vocab):
    sample = PreparedClip.sample
    saturated = TrajTokenizer.saturated
    current_us = None

    def track_sample(clip, t0_us, *args, **kwargs):
        nonlocal current_us
        current_us = t0_us
        return sample(clip, t0_us, *args, **kwargs)

    def saturated_for_sample(tokens, vocab):
        if current_us == target_us and vocab == target_vocab:
            return 1
        return saturated(tokens, vocab)

    monkeypatch.setattr(PreparedClip, "sample", track_sample)
    monkeypatch.setattr(TrajTokenizer, "saturated", staticmethod(saturated_for_sample))


def test_phase1_drops_saturated_sample(prepared_run, tmp_path, monkeypatch):
    run, config = prepared_run
    prepared = run.step_dir("T1", CLIP_ID)
    out = tmp_path / "phase1_samples"
    export_phase1([prepared], out, config_path=config)
    _, before = read_samples(out)
    checks_before = json.loads((out / "checks.json").read_text())
    assert [record["t0_us"] for record in before] == PreparedClip(prepared).valid_t0s().tolist()
    assert checks_before["saturated_tokens"] == 0

    target_us = 3_000_000
    dropped = next(record for record in before if record["t0_us"] == target_us)
    assert (out / dropped["arrays"]).is_file()
    saturate_at(monkeypatch, target_us, CKPT["history_vocab_size"])
    export_phase1([prepared], out, config_path=config)
    meta, records = read_samples(out)
    checks = json.loads((out / "checks.json").read_text())

    assert records == [record for record in before if record["t0_us"] != target_us]
    assert checks["skipped"] == [{"clip_id": CLIP_ID, "t0_us": target_us, "reason": "saturated_tokens"}]
    assert checks["num_samples"] == checks_before["num_samples"] - 1
    assert meta["num_samples"] == meta["clips"][CLIP_ID]["num_samples"] == len(records)
    assert checks["saturated_tokens"] == 0
    assert set(checks["per_sample"]) == {record["id"] for record in records}
    assert not (out / dropped["arrays"]).exists()
    assert checks_before["skipped"] == []


def test_phase2_drops_saturated_sample(prepared_run, tmp_path, monkeypatch):
    run, config = prepared_run
    prepared = run.step_dir("T1", CLIP_ID)
    labels = tmp_path / "labels"
    (labels / CLIP_ID).mkdir(parents=True)
    review = tmp_path / "review.yaml"
    for t0_us in (3_000_000, 4_000_000, 5_000_000):
        (labels / CLIP_ID / f"cot_{t0_us}.yaml").write_text(yaml.safe_dump({
            "event_start_timestamp": t0_us,
            "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": f"CoC {t0_us}"}},
        }))
    review.write_text(yaml.safe_dump({"labels": [
        {"clip_id": CLIP_ID, "t_s": t_s, "verdict": verdict}
        for t_s, verdict in [(3.0, "ok"), (4.0, "ok"), (5.0, "wrong")]
    ]}))
    out = tmp_path / "phase2_samples"
    export_phase2(labels, review, [prepared], out, config_path=config)
    meta_before, before = read_samples(out)
    checks_before = json.loads((out / "checks.json").read_text())
    assert [record["t0_us"] for record in before] == [3_000_000, 4_000_000]
    assert checks_before["saturated_tokens"] == 0
    assert [skip["reason"] for skip in checks_before["skipped"]] == ["verdict_wrong"]

    dropped = before[0]
    target_us = dropped["t0_us"]
    assert (out / dropped["arrays"]).is_file()
    saturate_at(monkeypatch, target_us, CKPT["future_vocab_size"])
    export_phase2(labels, review, [prepared], out, config_path=config)
    meta, records = read_samples(out)
    checks = json.loads((out / "checks.json").read_text())

    assert records == before[1:]
    assert checks["skipped"] == [
        {"clip_id": CLIP_ID, "t0_us": target_us, "reason": "saturated_tokens"},
        *checks_before["skipped"],
    ]
    assert checks["num_samples"] == checks_before["num_samples"] - 1
    assert meta["num_samples"] == meta["clips"][CLIP_ID]["num_samples"] == len(records)
    assert meta["used"] == meta_before["used"][1:]
    assert meta["skipped"] == meta_before["skipped"]
    assert checks["saturated_tokens"] == 0
    assert set(checks["per_sample"]) == {record["id"] for record in records}
    assert not (out / dropped["arrays"]).exists()


def test_phase1_pipeline_completes_when_all_samples_are_saturated(prepared_run, monkeypatch):
    run, config = prepared_run
    t0s = PreparedClip(run.step_dir("T1", CLIP_ID)).valid_t0s()
    assert len(t0s) > 0
    monkeypatch.setattr(TrajTokenizer, "saturated", staticmethod(lambda tokens, vocab: 1))

    p1_1_samples(run, config=config)

    out = run.step_dir("P1.1")
    assert read_samples(out)[1] == []
    assert not (out / "pack").exists()
    checks = json.loads((out / "checks.json").read_text())
    assert checks["num_samples"] == 0 and checks["future_xy_err_max_m"] is None
    assert [entry["t0_us"] for entry in checks["skipped"]] == t0s.tolist()
    assert run.record["steps"]["P1.1"]["how"] == "run"
