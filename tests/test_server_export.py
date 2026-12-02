import datetime as dt
import json
import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.pipeline import Run
from tagdrive.server.app import create_app
from tagdrive.train.export import read_samples, resolve

URL = f"/api/runs/{RUN_ID}/export"
HISTORY = f"{URL}s"
PREVIEW = f"{HISTORY}/preview"


@pytest.fixture
def client(server_run):
    data_root, _ = server_run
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


def test_phase1_n_is_readable_elsewhere(client, tmp_path_factory):
    c, data_root = client
    r = c.post(URL, json={"phase": 1, "n": 2})
    assert r.status_code == 200 and r.json()["count"] == 2
    out = Path(r.json()["out_dir"])
    assert out.parent == data_root / "exports" / RUN_ID and out.name.startswith("phase1_")
    elsewhere = tmp_path_factory.mktemp("other") / "pack"
    shutil.copytree(out, elsewhere)  # moved to another directory, nothing refers back to the run
    shutil.rmtree(data_root / "pipeline")
    _check_pack(elsewhere, 2)


def test_phase2_keeps_cot_and_everything_by_default(client):
    c, _ = client
    r = c.post(URL, json={"phase": 2})
    ids = _ids(c, 2)
    assert r.status_code == 200 and r.json()["count"] == len(ids) > 0
    _, records = _check_pack(Path(r.json()["out_dir"]), len(ids))
    assert all(rec.get("cot") for rec in records)


def test_ids_pick_and_dedupe(client):
    c, _ = client
    ids = _ids(c, 1)
    r = c.post(URL, json={"phase": 1, "ids": [ids[-1], ids[-1]]})
    assert r.status_code == 200 and r.json()["count"] == 1
    _, records = _check_pack(Path(r.json()["out_dir"]), 1)
    assert records[0]["id"] == ids[-1]
    assert json.loads((Path(r.json()["out_dir"]) / "export.json").read_text())["n_requested"] == 1


@pytest.mark.parametrize("body, text", [
    ({"phase": 0}, "chưa có mẫu phase 0"),
    ({"phase": 3}, "phase"),
    ({"phase": 1, "ids": ["nope/1"]}, "id không có"),
    ({"phase": 1, "ids": []}, "rỗng"),
    ({"phase": 1, "ids": ["a"], "n": 1}, "không chọn cả hai"),
    ({"phase": 1, "n": 0}, "n phải"),
    ({"phase": 1, "n": 10_000}, "n phải"),
])
def test_refusals_are_422_and_write_nothing(client, body, text):
    c, data_root = client
    r = c.post(URL, json=body)
    assert r.status_code == 422 and text in str(r.json()["detail"])
    assert not (data_root / "exports").exists()


def test_busy_runner_refuses_then_frees(client):
    c, data_root = client
    token = c.app.state.jobs.claim(RUN_ID, "other")
    r = c.post(URL, json={"phase": 1, "n": 1})
    assert r.status_code == 409 and not (data_root / "exports").exists()
    c.app.state.jobs.release(token)
    assert c.post(URL, json={"phase": 1, "n": 1}).status_code == 200
    assert c.app.state.jobs.current() is None  # the slot is given back


def test_unknown_run_is_404(client):
    c, _ = client
    assert c.post("/api/runs/2020-01-01_smoke/export", json={"phase": 1}).status_code == 404
    assert c.get("/api/runs/2020-01-01_smoke/exports", params={"phase": 1}).status_code == 404
    assert c.get("/api/runs/2020-01-01_smoke/exports/preview", params={"phase": 1, "scope": "all"}).status_code == 404


def test_history_metadata_legacy_and_corrupt_packs(client):
    c, data_root = client
    assert c.get(HISTORY, params={"phase": 1}).json() == []
    old = Path(c.post(URL, json={"phase": 1, "n": 1}).json()["out_dir"])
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

    out = Path(c.post(URL, json={"phase": 1, "n": 2}).json()["out_dir"])
    metadata = json.loads((out / "export.json").read_text())
    assert metadata == {"phase": 1, "scope": "even", "n_requested": 2, "samples": 2,
                        "created": metadata["created"]}
    dt.datetime.fromisoformat(metadata["created"])
    history = c.get(HISTORY, params={"phase": 1}).json()
    assert history == [
        {"name": pack.name, "created": created, "scope": scope, "samples": samples,
         "size_mb": sum(p.stat().st_size for p in pack.rglob("*") if p.is_file()) / 1_000_000,
         "path": str(pack.resolve())}
        for pack, created, scope, samples in [
            (out, metadata["created"], "even", 2), (legacy, "2026-12-01T07:08:09", None, 1),
        ]
    ]
    assert not list((data_root / "exports" / RUN_ID).glob(".export_*"))
    assert [row["scope"] for row in c.get(HISTORY, params={"phase": 2}).json()] == ["all"]


@pytest.mark.parametrize("phase,scope", [(1, "all"), (1, "even"), (2, "pick")])
def test_preview_includes_unique_copied_files_and_manifests(client, phase, scope):
    c, data_root = client
    ids = _ids(c, phase)
    body = {"phase": phase}
    if scope == "even":
        body["n"] = 2
    if scope == "pick":
        body["ids"] = [ids[0], ids[0]]
        preview = c.post(PREVIEW, json=body)
    else:
        preview = c.get(PREVIEW, params={**body, "scope": scope})
    assert preview.status_code == 200
    assert not (data_root / "exports").exists()
    result = c.post(URL, json=body).json()
    pack = Path(result["out_dir"])
    files = [p for p in pack.rglob("*") if p.is_file()]
    assert preview.json() == {"samples": result["count"], "clips": 1,
                              "est_size_mb": pytest.approx(sum(p.stat().st_size for p in files) / 1_000_000,
                                                           abs=0.000002)}
    metadata = json.loads((pack / "export.json").read_text())
    assert metadata["scope"] == scope
    assert metadata["n_requested"] == {"all": None, "even": 2, "pick": 1}[scope]


def test_preview_reports_missing_unique_images(client):
    c, data_root = client
    source_dir = Run.open(data_root, RUN_ID).step_dir("P1.1")
    meta, records = read_samples(source_dir)
    sample = records[0]
    original = resolve(source_dir, meta["clips"][sample["clip_id"]]["source_dir"])
    images = next(iter(sample["images"].values()))
    for path in images[:2]:
        (original / path).unlink()

    picked = c.post(PREVIEW, json={"phase": 1, "ids": [sample["id"], sample["id"]]})
    assert picked.status_code == 422
    assert picked.json()["detail"] == {"code": "missing_source_images", "count": 2}
    all_samples = c.get(PREVIEW, params={"phase": 1, "scope": "all"})
    assert all_samples.status_code == 422
    assert all_samples.json() == picked.json()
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

    params = {"phase": 1, "scope": "all"}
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
    path = Path(c.post(URL, json={"phase": 1, "n": 1}).json()["out_dir"])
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
    for params in ({"phase": 3, "scope": "all"}, {"phase": 1, "scope": "even"},
                   {"phase": 1, "scope": "even", "n": 0}, {"phase": 1, "scope": "unknown"}):
        assert c.get(PREVIEW, params=params).status_code == 422
    assert c.post(PREVIEW, json={"phase": 1, "ids": ["missing"]}).status_code == 422


def test_collator_reads_the_pack(client):
    pytest.importorskip("transformers")
    vlm = Path(os.environ.get("TAGDRIVE_TEST_VLM", Path(__file__).resolve().parents[2] / "data/hf/Qwen3-VL-8B-Instruct"))
    if not (vlm / "tokenizer.json").exists():
        pytest.skip("no Qwen3-VL processor files")
    from tagdrive.train.collate import Phase1Collator

    c, _ = client
    out = Path(c.post(URL, json={"phase": 2, "n": 1}).json()["out_dir"])
    batch = Phase1Collator.from_pretrained(out, str(vlm))(read_samples(out)[1])
    assert batch["input_ids"].shape == batch["labels"].shape and batch["input_ids"].shape[0] == 1
