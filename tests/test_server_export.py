import datetime as dt
import json
import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server_fixtures import RUN_ID, make_server_run
from tagdrive.pipeline import Run
from tagdrive.pipeline.sample_validation import phase1_manifest_stamp, validate_phase1_samples, write_validation
from tagdrive.server.app import create_app
from tagdrive.train.conversation import VF_CAMERAS
from tagdrive.train.export import read_samples, resolve

URL = f"/api/runs/{RUN_ID}/export"
HISTORY = f"{URL}s"
PREVIEW = f"{HISTORY}/preview"


@pytest.fixture
def client(tmp_path):
    data_root, run = make_server_run(tmp_path, cams=tuple(VF_CAMERAS))
    source = run.step_dir("P1.1")
    meta, records = read_samples(source)
    out = run.prepare("P1.2")
    validation = validate_phase1_samples(source, meta, records)
    write_validation(out, phase1_manifest_stamp(source), len(records), validation)
    run.record_step("P1.2", "run")
    return TestClient(create_app(data_root)), data_root


def _ids(c, phase):
    return [i["id"] for i in c.get(f"/api/runs/{RUN_ID}/samples", params={"phase": phase}).json()["items"]]


def _check_pack(out: Path, count: int):
    meta, records = read_samples(out)  # a dataset.json + samples.jsonl of its own
    assert len(records) == count == meta["num_samples"]
    for r in records:
        assert (out / r["arrays"]).is_file()
        for rels in r["images"].values():
            for rel in rels:
                assert (out / "clips" / r["clip_id"] / rel).is_file()
    return meta, records


def test_phase1_exports_all_to_an_allowed_external_folder(client, tmp_path_factory):
    c, root = client
    home = tmp_path_factory.mktemp("home")
    c.app.state.fs_home = home
    parent = home / "mentor"
    parent.mkdir()
    count = len(_ids(c, 1))
    r = c.post(URL, json={"phase": 1, "out_parent": str(parent)})
    assert r.status_code == 200 and r.json()["count"] == count
    out = Path(r.json()["out_dir"])
    assert out.parent == parent and out.name.startswith(f"{RUN_ID}_phase1_")
    row = json.loads((root / "exports" / "index.jsonl").read_text())
    assert row == {"run": RUN_ID, "phase": 1, "path": str(out), "created": row["created"], "samples": count}
    history, = c.get(HISTORY, params={"phase": 1}).json()
    assert history["path"] == str(out) and history["missing"] is False and history["samples"] == count
    elsewhere = tmp_path_factory.mktemp("other") / "pack"
    shutil.move(out, elsewhere)
    history, = c.get(HISTORY, params={"phase": 1}).json()
    assert history["path"] == str(out) and history["missing"] is True
    shutil.rmtree(root / "pipeline")
    _check_pack(elsewhere, count)


def test_export_preview_and_export_refuse_raw_and_pipeline(client):
    c, root = client
    step = Run(root, RUN_ID).step_dir("P1.1")
    alias = root / "step-alias"
    alias.symlink_to(step, target_is_directory=True)
    for reserved in (root / "raw", root / "pipeline", step, alias):
        body = {"phase": 1, "out_parent": str(reserved)}
        for response in (c.get(PREVIEW, params=body), c.post(URL, json=body)):
            assert response.status_code == 403
            assert response.json()["detail"]["code"] == "export_destination_reserved"


def test_legacy_export_in_symlinked_exports_root_stays_in_history(tmp_path):
    root = tmp_path / "data"
    run = Run.open(root, RUN_ID, [])
    real_exports = tmp_path / "exports"
    legacy = real_exports / RUN_ID / "phase1_20261202-074500"
    legacy.mkdir(parents=True)
    (legacy / "dataset.json").write_text("{}")
    (legacy / "samples.jsonl").write_text('{"id": "clip/1000"}\n')
    (root / "exports").symlink_to(real_exports, target_is_directory=True)
    c = TestClient(create_app(root))
    history, = c.get(HISTORY, params={"phase": 1}).json()
    assert history["path"] == str(legacy) and history["samples"] == 1
    nodes = c.get(f"/api/runs/{RUN_ID}/report").json()["nodes"]
    assert nodes["E1"]["status"] == "run"


def test_export_rejects_outside_root_and_releases_slot(client, tmp_path_factory):
    c, root = client
    c.app.state.fs_home = root
    outside = tmp_path_factory.mktemp("outside")
    link = root / "outside"
    link.symlink_to(outside, target_is_directory=True)
    for target in (outside, link):
        r = c.post(URL, json={"phase": 1, "out_parent": str(target)})
        assert r.status_code == 403
        assert c.app.state.jobs.current() is None
    assert not list(outside.iterdir())


def test_preview_and_export_allow_only_exact_native_pick_and_still_refuse_reserved(client, tmp_path_factory):
    c, data = client
    c.app.state.fs_home = data
    outside = tmp_path_factory.mktemp("external")
    child = outside / "child"
    child.mkdir()

    def pick(path):
        c.app.state.native_dialog_runner = lambda *_: str(path)
        assert c.post("/api/fs/pick", json={"purpose": "export", "run": RUN_ID}).status_code == 200

    for parent in (outside, child):
        body = {"phase": 1, "out_parent": str(parent)}
        assert c.get(PREVIEW, params=body).status_code == 403
        assert c.post(URL, json=body).status_code == 403
    pick(outside)
    body = {"phase": 1, "out_parent": str(child)}
    assert c.get(PREVIEW, params=body).status_code == 403
    assert c.post(URL, json=body).status_code == 403
    for reserved in (data / "raw", data / "pipeline"):
        pick(reserved)
        body = {"phase": 1, "out_parent": str(reserved)}
        assert c.get(PREVIEW, params=body).json()["detail"]["code"] == "export_destination_reserved"
        assert c.post(URL, json=body).json()["detail"]["code"] == "export_destination_reserved"
    body = {"phase": 1, "out_parent": str(outside)}
    assert c.get(PREVIEW, params=body).json()["out_parent"] == str(outside)
    result = c.post(URL, json=body)
    assert result.status_code == 200
    assert Path(result.json()["out_dir"]).parent == outside


def test_phase2_keeps_cot_and_everything_by_default(client):
    c, _ = client
    r = c.post(URL, json={"phase": 2})
    ids = _ids(c, 2)
    assert r.status_code == 200 and r.json()["count"] == len(ids) > 0
    _, records = _check_pack(Path(r.json()["out_dir"]), len(ids))
    assert all(rec.get("cot") for rec in records)


@pytest.mark.parametrize("body", [
    {"phase": 0}, {"phase": 3}, {"phase": 1, "ids": ["some_id"]},
    {"phase": 1, "n": 1}, {"phase": 1, "scope": "even"},
])
def test_refusals_are_422_and_write_nothing(client, body):
    c, data_root = client
    assert c.post(URL, json=body).status_code == 422
    assert not (data_root / "exports").exists()


def test_busy_runner_refuses_then_frees(client):
    c, data_root = client
    token = c.app.state.jobs.claim(RUN_ID, "other")
    r = c.post(URL, json={"phase": 1})
    assert r.status_code == 409 and not (data_root / "exports").exists()
    c.app.state.jobs.release(token)
    assert c.post(URL, json={"phase": 1}).status_code == 200
    assert c.app.state.jobs.current() is None  # the slot is given back


def test_unknown_run_is_404(client):
    c, _ = client
    assert c.post("/api/runs/2020-01-01_smoke/export", json={"phase": 1}).status_code == 404
    assert c.get("/api/runs/2020-01-01_smoke/exports", params={"phase": 1}).status_code == 404
    assert c.get("/api/runs/2020-01-01_smoke/exports/preview", params={"phase": 1}).status_code == 404


def test_history_metadata_legacy_and_corrupt_packs(client, monkeypatch):
    from types import SimpleNamespace

    class FixedClock:
        @staticmethod
        def now():
            return dt.datetime(2026, 12, 2, 16, 0)

    monkeypatch.setattr("tagdrive.server.export.dt", SimpleNamespace(datetime=FixedClock))
    c, data_root = client
    assert c.get(HISTORY, params={"phase": 1}).json() == []
    old = Path(c.post(URL, json={"phase": 1}).json()["out_dir"])
    legacy = old.with_name("phase1_20261201-070809")
    old.rename(legacy)
    (legacy / "export.json").unlink()
    corrupt = legacy.with_name("phase1_20991231-235959")
    shutil.copytree(legacy, corrupt)
    (corrupt / "samples.jsonl").write_text("{")
    incomplete = legacy.with_name("phase1_20991231-235958")
    shutil.copytree(legacy, incomplete)
    next((incomplete / "arrays").rglob("*.npz")).unlink()
    c.post(URL, json={"phase": 2})

    out = Path(c.post(URL, json={"phase": 1}).json()["out_dir"])
    assert out != old
    metadata = json.loads((out / "export.json").read_text())
    assert metadata == {"phase": 1, "samples": len(_ids(c, 1)), "created": metadata["created"]}
    dt.datetime.fromisoformat(metadata["created"])
    history = c.get(HISTORY, params={"phase": 1}).json()
    assert [(row["path"], row["missing"]) for row in history] == [
        (str(out), False), (str(old), True), (str(legacy), False),
    ]
    assert not list((data_root / "exports" / RUN_ID).glob(".export_*"))
    assert len(c.get(HISTORY, params={"phase": 2}).json()) == 1


@pytest.mark.parametrize("phase", [1, 2])
def test_preview_includes_unique_copied_files_and_manifests(client, phase):
    c, data_root = client
    body = {"phase": phase}
    preview = c.get(PREVIEW, params=body)
    assert preview.status_code == 200
    assert not (data_root / "exports").exists()
    result = c.post(URL, json=body).json()
    pack = Path(result["out_dir"])
    files = [p for p in pack.rglob("*") if p.is_file()]
    assert preview.json() == {"samples": result["count"], "clips": 1, "out_parent": str(pack.parent),
                              "est_size_mb": pytest.approx(sum(p.stat().st_size for p in files) / 1_000_000,
                                                           abs=0.000002)}


def test_preview_reports_missing_unique_images(client):
    c, data_root = client
    source_dir = Run.open(data_root, RUN_ID).step_dir("P1.1")
    meta, records = read_samples(source_dir)
    sample = records[0]
    original = resolve(source_dir, meta["clips"][sample["clip_id"]]["source_dir"])
    images = next(iter(sample["images"].values()))
    for path in images[:2]:
        (original / path).unlink()

    all_samples = c.get(PREVIEW, params={"phase": 1})
    assert all_samples.status_code == 422
    assert all_samples.json()["detail"] == {"code": "missing_source_images", "count": 2}
    node = c.get(f"/api/runs/{RUN_ID}/report").json()["nodes"]["E1"]
    assert node["available"]
    assert next(metric["value"] for metric in node["metrics"] if metric["key"] == "est_size_mb") == ""
    assert not (data_root / "exports").exists()


def test_report_size_refreshes_when_a_source_image_is_removed_and_restored(client, monkeypatch):
    c, data_root = client
    monkeypatch.setattr("tagdrive.pipeline.report.monotonic", lambda: 12, raising=False)
    source_dir = Run.open(data_root, RUN_ID).step_dir("P1.1")
    meta, records = read_samples(source_dir)
    sample = records[0]
    source = resolve(source_dir, meta["clips"][sample["clip_id"]]["source_dir"])
    image = source / next(iter(sample["images"].values()))[0]
    content = image.read_bytes()

    def size():
        response = c.get(f"/api/runs/{RUN_ID}/report")
        assert response.status_code == 200
        node = response.json()["nodes"]["E1"]
        assert node["available"]
        return next(metric["value"] for metric in node["metrics"] if metric["key"] == "est_size_mb")

    params = {"phase": 1}
    initial = size()
    assert initial > 0
    assert initial == c.get(PREVIEW, params=params).json()["est_size_mb"]
    image.unlink()
    assert size() == ""
    preview = c.get(PREVIEW, params=params)
    assert preview.status_code == 422
    assert preview.json()["detail"] == {"code": "missing_source_images", "count": 1}

    image.write_bytes(content)
    assert size() == initial == c.get(PREVIEW, params=params).json()["est_size_mb"]


def test_history_and_report_cache_package_scan(client, monkeypatch):
    c, _ = client
    path = Path(c.post(URL, json={"phase": 1}).json()["out_dir"])
    history = c.get(HISTORY, params={"phase": 1}).json()
    asset = next((path / "arrays").rglob("*.npz"))
    original = Path.stat
    scanned = []

    def track_assets(self, *args, **kwargs):
        if self.is_relative_to(path) and self.suffix in (".jpg", ".npz"):
            scanned.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", track_assets)
    assert c.get(HISTORY, params={"phase": 1}).json() == history
    assert c.get(f"/api/runs/{RUN_ID}/report").status_code == 200
    assert scanned == []

    # Writing a manifest in place can leave the package directory's mtime unchanged.
    asset.write_bytes(asset.read_bytes() + b"extra")
    with (path / "dataset.json").open("a") as manifest:
        manifest.write(" ")
    refreshed = c.get(HISTORY, params={"phase": 1}).json()
    assert scanned
    assert refreshed[0]["size_mb"] == pytest.approx(history[0]["size_mb"] + 0.000006)
    scanned.clear()

    (path / "extra.txt").write_text("new")
    assert c.get(HISTORY, params={"phase": 1}).json()[0]["size_mb"] == pytest.approx(
        refreshed[0]["size_mb"] + 0.000003
    )
    assert scanned


def test_preview_validation(client):
    c, _ = client
    for params in ({"phase": 3}, {"phase": 1, "scope": "even"}, {"phase": 1, "n": 1}):
        assert c.get(PREVIEW, params=params).status_code == 422
    assert c.post(PREVIEW, json={"phase": 1, "ids": ["missing"]}).status_code == 405


def test_collator_reads_the_pack(client):
    pytest.importorskip("transformers")
    vlm = Path(os.environ.get("TAGDRIVE_TEST_VLM", Path(__file__).resolve().parents[2] / "data/hf/Qwen3-VL-8B-Instruct"))
    if not (vlm / "tokenizer.json").exists():
        pytest.skip("no Qwen3-VL processor files")
    from tagdrive.train.collate import Phase1Collator

    c, _ = client
    out = Path(c.post(URL, json={"phase": 2}).json()["out_dir"])
    batch = Phase1Collator.from_pretrained(out, str(vlm))(read_samples(out)[1])
    assert batch["input_ids"].shape == batch["labels"].shape and batch["input_ids"].shape[0] == 1
