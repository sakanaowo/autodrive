"""Check selection via the training entry points using only reused fixture outputs."""

import json

import pytest

from tagdrive.pipeline import Run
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
    invoke(run, reuse=reuse)
    assert (run.step_dir(target) / "samples.txt").read_text().splitlines() == expected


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


def test_pack_ids_names_missing_samples_when_only_legacy_pack_exists(tmp_path):
    from tagdrive.pipeline.phase1 import train_set

    run = Run.open(tmp_path, "2026-12-02_smoke", [])
    pack = run.step_dir("P1.1") / "pack"
    pack.mkdir()
    (pack / "dataset.json").write_text("{}")
    (pack / "samples.jsonl").write_text('{"id": "known/1000"}\n')
    pack_ids = tmp_path / "requested.txt"
    pack_ids.write_text("known/1000\nmissing/2000\n")
    with pytest.raises(ValueError, match=r"--pack-ids .*P1\.1: missing/2000$"):
        train_set(run, pack_ids=pack_ids)
