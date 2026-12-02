"""Check sample selection and training CLI modes with local fixtures and a tiny CPU model."""

import json
import runpy
import sys
from pathlib import Path

import pytest

from tagdrive.pipeline import Run, phase1, phase2
from tagdrive.pipeline.phase1 import p1_3_train_vlm
from tagdrive.pipeline.phase2 import p2_6_train
from tagdrive.pipeline.preprocess import FUNCS, t4_split


@pytest.mark.parametrize(("source", "target", "invoke"), [
    ("P1.1", "P1.3", p1_3_train_vlm),
    ("P2.5", "P2.6", p2_6_train),
])
def test_full_training_uses_same_regional_split_as_t4(tmp_path, source, target, invoke):
    assert "t4" not in FUNCS
    starts = {"a": (21.0, 105.0), "b": (21.001, 105.001), "c": (21.5, 105.0)}
    for clip in starts:
        (tmp_path / "raw" / clip).mkdir(parents=True)
    run = Run.open(tmp_path, "2026-12-02_full", list(starts))
    for clip, (lat, lon) in starts.items():
        (run.prepare("T1", clip) / "meta.json").write_text(json.dumps({"local_origin": {"lat": lat, "lon": lon}}))
    t4_split(run)
    split_path = run.step_dir("T4") / "split.json"
    assignments = json.loads(split_path.read_text())["clips"]
    split_path.unlink()
    dataset = run.step_dir(source)
    (dataset / "dataset.json").write_text(json.dumps({"clips": {c: {"split": "val"} for c in starts}}))
    (dataset / "samples.jsonl").write_text("".join(json.dumps({"id": c, "clip_id": c}) + "\n" for c in starts))
    expected = [c for c in starts if assignments[c]["split"] == "train"]
    assert expected and len(expected) < len(starts)
    reuse = tmp_path / "reuse"
    (reuse / "checkpoint").mkdir(parents=True)
    for name, data in {"samples.txt": "\n".join(expected), "loss.csv": "", "generations.json": "[]",
                       "predictions.npz": ""}.items():
        (reuse / name).write_text(data)
    invoke(run, reuse=reuse, mode="full")
    assert (run.step_dir(target) / "samples.txt").read_text().splitlines() == expected
    assert run.record["steps"][target]["mode"] == "full"


@pytest.mark.parametrize("source", ["P1.1", "P2.5"])
def test_smoke_training_selects_16_and_honors_legacy_pack_and_explicit_ids(tmp_path, source):
    from tagdrive.pipeline.phase1 import train_set

    run = Run.open(tmp_path, "2026-12-02_smoke", [])
    dataset = run.step_dir(source)
    rows = [{"id": str(i)} for i in range(30)]

    def write_samples(path, records):
        path.mkdir(exist_ok=True)
        (path / "dataset.json").write_text("{}")
        (path / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    write_samples(dataset, rows)
    directory, selected = train_set(run, source)
    assert directory == dataset and len(selected) == 16 and selected[0] == rows[0] and selected[-1] == rows[-1]
    pack = dataset / "pack"
    write_samples(pack, rows[3:5])
    assert train_set(run, source) == (pack, rows[3:5])
    ids = tmp_path / "ids.txt"
    ids.write_text("12 extra\n2\n")
    assert train_set(run, source, pack_ids=ids) == (dataset, [rows[12], rows[2]])


@pytest.mark.parametrize(("source", "invoke"), [
    ("P1.1", p1_3_train_vlm), ("P2.5", p2_6_train),
])
def test_pack_ids_names_missing_samples_before_training(tmp_path, source, invoke):
    run = Run.open(tmp_path, "2026-12-02_smoke", [])
    dataset = run.step_dir(source)
    (dataset / "dataset.json").write_text("{}")
    (dataset / "samples.jsonl").write_text('{"id": "known/1000"}\n')
    pack_ids = tmp_path / "requested.txt"
    pack_ids.write_text("missing/2000\nknown/1000\nmissing/3000\nmissing/2000\n")
    with pytest.raises(ValueError) as error:
        invoke(run, pack_ids=pack_ids, reuse=tmp_path / "unused")
    assert "--pack-ids" in str(error.value)
    assert "missing/2000" in str(error.value) and "missing/3000" in str(error.value)
    assert "known/1000" not in str(error.value)


def test_pack_without_current_manifest_cannot_supply_training_samples(tmp_path):
    run = Run.open(tmp_path, "2026-12-02_smoke", [])
    pack = run.step_dir("P1.1") / "pack"
    pack.mkdir()
    (pack / "dataset.json").write_text("{}")
    (pack / "samples.jsonl").write_text('{"id": "known/1000"}\n')
    with pytest.raises(FileNotFoundError):
        phase1.train_set(run)


def write_manifest(directory, rows):
    directory.mkdir(exist_ok=True)
    (directory / "dataset.json").write_text('{}')
    (directory / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize(("source", "module", "step", "exporter"), [
    ("P1.1", phase1, phase1.p1_1_samples, "export_phase1"),
    ("P2.5", phase2, phase2.p2_5_samples, "export_phase2"),
])
def test_rerunning_sample_source_removes_legacy_pack(tmp_path, monkeypatch, source, module, step, exporter):
    run = Run.open(tmp_path, "2026-12-02_smoke", [])
    dataset = run.step_dir(source)
    pack = dataset / "pack"
    write_manifest(dataset, [{"id": "same"}])
    write_manifest(pack, [{"id": "same", "version": "old"}])
    assert phase1.train_set(run, source)[0] == pack

    def regenerate(*args, **kwargs):
        write_manifest(args[-1], [{"id": "same", "version": "new"}, {"id": "added"}])
        (args[-1] / "checks.json").write_text('{"future_xy_err_max_m": null, "skipped": []}')
        return {"num_samples": 2, "clips": {}, "used": [], "skipped": []}

    monkeypatch.setattr(module, exporter, regenerate)
    step(run, overwrite=True)
    assert not pack.exists()
    assert phase1.train_set(run, source) == (dataset, [{"id": "same", "version": "new"}, {"id": "added"}])


def test_pack_with_missing_ids_falls_back_to_current_samples(tmp_path, capsys):
    run = Run.open(tmp_path, "2026-12-02_smoke", [])
    dataset = run.step_dir("P1.1")
    rows = [{"id": str(i)} for i in range(30)]
    write_manifest(dataset, rows)
    write_manifest(dataset / "pack", [{"id": "removed"}, {"id": "4"}])
    directory, selected = phase1.train_set(run)
    assert directory == dataset and len(selected) == 16 and selected[0] == rows[0] and selected[-1] == rows[-1]
    assert "pack" in capsys.readouterr().err
    ids = tmp_path / "ids.txt"
    ids.write_text("4\n")
    assert phase1.train_set(run, pack_ids=ids) == (dataset, [rows[4]])


@pytest.mark.parametrize(("suffix", "option", "expected"), [
    ("full", [], "smoke"), ("smoke", ["--mode", "full"], "full"), ("full", ["--mode", "full"], "full"),
])
def test_p1_3_cli_mode_uses_flag_and_writes_training_provenance(tmp_path, monkeypatch, suffix, option, expected):
    import torch

    from tagdrive.train import stage1
    from test_train_stage1 import tiny_model

    class TextCollator:
        tokenizer = range(128)
        ids = {"history_id0": 100}

        def __call__(self, records):
            return {"input_ids": torch.tensor([[10, 11, 12]]), "labels": torch.tensor([[-100, 11, 12]])}

    clip = "clip"
    (tmp_path / "raw" / clip).mkdir(parents=True)
    run = Run.open(tmp_path, f"2026-12-02_{suffix}", [clip])
    prepared = run.prepare("T1", clip)
    (prepared / "meta.json").write_text('{"local_origin": {"lat": 21.0, "lon": 105.0}}')
    dataset = run.step_dir("P1.1")
    write_manifest(dataset, [{"id": f"{clip}/0", "clip_id": clip}])
    (dataset / "dataset.json").write_text(json.dumps({"clips": {clip: {}}}))
    collator = TextCollator()
    monkeypatch.setattr(phase1.Phase1Collator, "from_pretrained", lambda *args: collator)
    # This text-only batch stays on the CPU and has no vision tensor to cast.
    monkeypatch.setattr(stage1, "to_device", lambda batch, device, dtype: batch)
    train_stage1 = stage1.train_stage1
    calls = []

    def train_on_cpu(collator, records, out, mode, model_id, steps):
        calls.append((mode, steps))
        if mode == "full":
            train_stage1(collator, records, out, mode, model_id, steps, device="cpu", model=tiny_model(collator))
        else:
            (out / "adapter").mkdir()

    monkeypatch.setattr(stage1, "train_stage1", train_on_cpu)
    script = Path(__file__).resolve().parents[1] / "scripts" / "phase1.py"
    monkeypatch.setattr(sys, "argv", [str(script), "p1.3", "--run", run.run_id, "--data", str(tmp_path),
                                     "--steps", "1", *option])
    runpy.run_path(str(script), run_name="__main__")
    assert calls == [(expected, 1)]
    output = run.step_dir("P1.3")
    assert run.record["steps"]["P1.3"]["mode"] == expected
    assert json.loads((output / "training.json").read_text())["mode"] == expected
    if expected == "full":
        assert (output / "checkpoint" / "config.json").is_file()
        assert len((output / "loss.csv").read_text().splitlines()) == 2
