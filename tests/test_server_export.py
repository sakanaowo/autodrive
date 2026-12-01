import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server_fixtures import RUN_ID, server_run  # noqa: F401
from tagdrive.server.app import create_app
from tagdrive.train.export import read_samples

URL = f"/api/runs/{RUN_ID}/export"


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
