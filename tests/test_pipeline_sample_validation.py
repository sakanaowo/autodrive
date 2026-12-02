import json

import pytest
from fastapi.testclient import TestClient

from server_fixtures import RUN_ID, make_server_run
from tagdrive.pipeline.report import step_report
from tagdrive.server.app import create_app
from tagdrive.train.conversation import VF_CAMERAS
from tagdrive.train.export import read_samples


@pytest.mark.parametrize(("damage", "reason"), [
    (None, None), ("camera", "camera_count"), ("image", "missing_image"), ("history", "past_tokens"),
    ("future", "future_tokens"), ("cot", "loss_tokens"),
])
def test_p1_2_checks_every_sample_before_permitting_e1(tmp_path, damage, reason, monkeypatch):
    from tagdrive.pipeline.phase1 import p1_2_conversation
    from tagdrive.train.collate import Phase1Collator

    root, run = make_server_run(tmp_path, cams=tuple(VF_CAMERAS))
    client = TestClient(create_app(root))
    url = f"/api/runs/{RUN_ID}/export"
    report_url = f"/api/runs/{RUN_ID}/report"
    pending = client.post(url, json={"phase": 1})
    assert pending.status_code == 409
    assert pending.json()["detail"] == {
        "code": "phase1_validation_required",
        "message": "Chưa xuất được vì Kiểm tra mẫu đầu vào chưa chạy.",
    }

    out = run.step_dir("P1.1")
    _, records = read_samples(out)
    last = records[-1]
    if damage == "camera":
        last["images"]["CAM_P_F"].pop()
    elif damage == "image":
        last["images"]["CAM_P_F"][0] = "missing.jpg"
    elif damage == "history":
        last["history_tokens"][0] = -1
    elif damage == "future":
        last["future_tokens"].pop()
    elif damage == "cot":
        last["cot"] = "extra supervised text"
    if damage:
        (out / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    # Drive the real structural pass, with a deliberate failure at the only processor call.
    calls = []
    def no_processor(*args):
        calls.append(args)
        raise RuntimeError("processor stub")

    monkeypatch.setattr(Phase1Collator, "from_pretrained", no_processor)
    with pytest.raises(RuntimeError, match="processor stub"):
        p1_2_conversation(run)
    assert len(calls) == 1
    report = step_report(run, "P1.2")
    assert next(m["value"] for m in report["metrics"] if m["key"] == "samples_checked") == len(records)
    check = next(c for c in report["checks"] if c["key"] == "all_samples_valid")
    assert check["passed"] == (damage is None)
    run.record_step("P1.2", "run")
    response = client.post(url, json={"phase": 1})
    if damage:
        expected = [{"id": last["id"], "clip_id": last["clip_id"], "t0_us": last["t0_us"], "reason": reason}]
        assert report["sample_errors"] == expected
        nodes = client.get(report_url).json()["nodes"]
        assert nodes["P1.2"]["sample_errors"] == expected
        assert nodes["E1"]["blocked_reason"] == "phase1_validation_failed"
        assert nodes["E1"]["blocked_count"] == 1
        assert response.status_code == 409
        assert response.json()["detail"] == {
            "code": "phase1_validation_failed", "count": 1,
            "message": "Chưa xuất được vì Kiểm tra mẫu đầu vào báo 1 mẫu lỗi cấu trúc.",
        }
        en = client.post(url, json={"phase": 1}, headers={"Accept-Language": "en-US,en;q=0.9"})
        assert en.json()["detail"]["message"] == "Export is blocked because Sample inspection found 1 structural error."
        assert "sample_errors" not in nodes["E1"]
    else:
        assert response.status_code == 200
        assert response.json()["count"] == len(records)
        with (out / "samples.jsonl").open("a") as stream:
            stream.write("\n")
        stale = client.post(url, json={"phase": 1})
        assert stale.status_code == 409
        assert stale.json()["detail"] == {
            "code": "phase1_validation_stale",
            "message": "Chưa xuất được vì kết quả Kiểm tra mẫu đầu vào đã cũ. Hãy chạy lại bước kiểm tra.",
        }
        assert client.get(report_url).json()["nodes"]["E1"]["blocked_reason"] == "phase1_validation_stale"


def test_validation_reports_full_failure_count_and_caps_examples(tmp_path):
    from tagdrive.pipeline import Run
    from tagdrive.pipeline.phase1 import p1_2_conversation

    run = Run.open(tmp_path, "2026-12-02_full", [])
    directory = run.step_dir("P1.1")
    records = [{"id": f"clip/{i}", "clip_id": "clip", "t0_us": i, "cameras": [], "images": {}}
               for i in range(61)]
    (directory / "dataset.json").write_text(json.dumps({"traj_tokenizer": {}}))
    (directory / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    p1_2_conversation(run)

    report = step_report(run, "P1.2")
    check, = report["checks"]
    assert check["key"] == "all_samples_valid" and check["value"] == 61
    assert len(report["sample_errors"]) == 50
    assert [row["id"] for row in report["sample_errors"]] == [row["id"] for row in records[:50]]
    assert {row["reason"] for row in report["sample_errors"]} == {"camera_count"}
