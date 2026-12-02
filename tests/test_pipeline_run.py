import datetime as dt
import json

import pytest
import yaml

from tagdrive.pipeline import STEPS, HumanFile, Run, StepExists, next_run_id, parse_run_id, step
from tagdrive.pipeline.steps import BLOCKS, MODES

CLIPS = ["20260303_0900_VF6_01_x", "20260228_1251_VF6_01_y"]


@pytest.fixture
def data(tmp_path):
    for c in CLIPS:
        (tmp_path / "raw" / c).mkdir(parents=True)
    return tmp_path


def test_step_table_is_consistent():
    ids = [s.id for s in STEPS]
    assert len(ids) == len(set(ids))
    seen = set()
    for s in STEPS:
        assert s.block in BLOCKS
        assert set(s.modes) <= set(MODES)
        assert set(s.needs) <= seen, f"{s.id} needs a later step"
        assert s.outputs and s.inputs
        seen.add(s.id)
    homes = [s.home for s in STEPS]
    assert len(homes) == len(set(homes))
    assert step("T4").modes == ("full",)
    assert step("P2.4").human == ("review.yaml",)


def test_run_id():
    assert parse_run_id("2026-11-26_smoke") == ("2026-11-26", "smoke")
    assert parse_run_id("2026-11-26_full_b") == ("2026-11-26", "full")
    for bad in ("2026-11-26", "2026-11-26_lora", "2026-13-01_full", "2026-11-26_full_a", "26-11-26_full"):
        with pytest.raises(ValueError):
            parse_run_id(bad)


def test_next_run_id(data):
    assert next_run_id(data, "2026-11-26", "smoke") == "2026-11-26_smoke"
    (data / "pipeline" / "2026-11-26_smoke").mkdir(parents=True)
    assert next_run_id(data, "2026-11-26", "smoke") == "2026-11-26_smoke_b"
    (data / "pipeline" / "2026-11-26_smoke_b").mkdir()
    assert next_run_id(data, "2026-11-26", "smoke") == "2026-11-26_smoke_c"
    assert next_run_id(data, "2026-11-26", "full") == "2026-11-26_full"


def test_create_writes_record_steps_and_readmes(data):
    run = Run.open(data, "2026-11-26_smoke", CLIPS)
    rec = yaml.safe_load((run.path / "run.yaml").read_text())
    assert rec["mode"] == "smoke" and rec["clips"] == sorted(CLIPS)
    assert rec["steps"] == {"T4": {"how": "skipped", "note": "chỉ chạy ở mode full"}}

    doc = json.loads((run.path / "steps.json").read_text())
    assert [s["id"] for s in doc["steps"]] == [s.id for s in STEPS]
    assert doc["steps"][0]["per_clip"] and doc["steps"][0]["home"] == "preprocess/01_standard_clip"

    top = (run.path / "README.md").read_text()
    assert "[Clip chuẩn](preprocess/01_standard_clip/README.md)" in top
    assert "| T4 | Chia tập |" in top and "bỏ qua" in top
    for s in STEPS:
        assert (run.path / s.home / "README.md").exists() == (s.id != "T4")


def test_open_existing_and_mismatched_clips(data):
    Run.open(data, "2026-11-26_smoke", CLIPS)
    assert Run.open(data, "2026-11-26_smoke").clips == sorted(CLIPS)
    with pytest.raises(ValueError):
        Run.open(data, "2026-11-26_smoke", CLIPS[:1])
    with pytest.raises(FileNotFoundError):
        Run.open(data, "2026-11-27_smoke")
    with pytest.raises(FileNotFoundError):
        Run.open(data, "2026-11-27_smoke", ["no_such_clip"])


def test_full_run_keeps_split_step(data):
    run = Run.open(data, "2026-11-26_full", CLIPS)
    assert run.record["steps"] == {}
    assert run.in_mode("T4") and (run.path / "preprocess/04_split/README.md").exists()


def test_step_dir(data):
    run = Run.open(data, "2026-11-26_smoke", CLIPS)
    c = CLIPS[0]
    assert run.step_dir("T1", c) == run.path / "preprocess/01_standard_clip" / c
    assert run.step_dir("T3", c) == run.path / "preprocess/03_scenario_tagger" / c / "cut_in"
    assert run.step_dir("P1.3") == run.path / "phase1/03_train_vlm"
    with pytest.raises(ValueError):
        run.step_dir("T1")
    with pytest.raises(ValueError):
        run.step_dir("P1.3", c)
    with pytest.raises(KeyError):
        run.step_dir("P9")


def test_prepare_refuses_existing_output(data):
    run = Run.open(data, "2026-11-26_smoke", CLIPS)
    out = run.prepare("P1.1")  # only README.md inside: not output yet
    (out / "samples.jsonl").write_text("{}\n")
    with pytest.raises(StepExists):
        run.prepare("P1.1")
    assert run.prepare("P1.1", overwrite=True) == out
    with pytest.raises(ValueError):
        run.prepare("T4")  # smoke run


def test_human_files_are_never_overwritten(data):
    run = Run.open(data, "2026-11-26_smoke", CLIPS)
    out = run.prepare("P2.4")
    review = out / "review.yaml"
    assert run.guard("P2.4", review) == review  # not there yet: code may write the skeleton
    review.write_text("labels: []\n")
    run.prepare("P2.4")  # a human file alone does not count as output
    with pytest.raises(HumanFile):
        run.guard("P2.4", review)

    labels = run.prepare("T3e") / "human_labels"
    labels.mkdir()
    (labels / "clip.yaml").write_text("x: 1\n")
    with pytest.raises(HumanFile):
        run.guard("T3e", labels / "clip.yaml")
    assert run.guard("T3e", run.step_dir("T3e") / "results.json")


def test_record_step_and_readme_view(data):
    run = Run.open(data, "2026-11-26_smoke", CLIPS)
    run.record_step("P1.3", "reuse", source="data/runs/stage1", date="2026-11-26")
    run.record_step("T2", "run", note="so khớp bản cũ")
    e = run.record["steps"]
    assert {key: e["P1.3"][key] for key in ("how", "date", "source")} == {
        "how": "reuse", "date": "2026-11-26", "source": "data/runs/stage1",
    }
    assert dt.datetime.fromisoformat(e["P1.3"]["recorded_at"]) <= dt.datetime.fromisoformat(e["T2"]["recorded_at"])
    assert e["T2"]["how"] == "run" and "commit" in e["T2"]
    with pytest.raises(ValueError):
        run.record_step("P1.4", "reuse")  # no source
    with pytest.raises(ValueError):
        run.record_step("T4", "run")  # not in smoke
    with pytest.raises(ValueError):
        run.record_step("T1", "copied")

    d = run.prepare("T2", CLIPS[0])
    (d / "ego.png").write_bytes(b"png")
    run.write_readmes()
    md = (run.path / "preprocess/02_meta_action/README.md").read_text()
    assert f"![ego.png]({CLIPS[0]}/ego.png)" in md
    assert "### Clip 28/02" in md and "(chưa có)" in md
    assert "[T1. Clip chuẩn](../01_standard_clip/README.md)" in md
    assert "dùng lại 2026-11-26, từ `data/runs/stage1`" in (run.path / "README.md").read_text()


def test_run_save_uses_atomic_write(tmp_path, monkeypatch):
    import tagdrive.pipeline.run as run_mod
    calls = []
    real = run_mod.write_atomic
    monkeypatch.setattr(run_mod, "write_atomic", lambda p, t: (calls.append(p), real(p, t)))
    from helpers import CLIP_ID, make_raw_clip
    make_raw_clip(tmp_path / "raw", seconds=2.0, nav_end_s=4.0)
    run = run_mod.Run.open(tmp_path, "2026-12-01_smoke", [CLIP_ID])
    run.record_step("T1", "run")
    assert run.yaml_path in calls
