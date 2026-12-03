import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tagdrive.pipeline import Run, phase1
from tagdrive.pipeline.report import step_report
from tagdrive.pipeline.sample_validation import SampleValidation, phase1_manifest_stamp, write_validation


UNAVAILABLE = {"available": False, "metrics": [], "checks": []}


@pytest.fixture
def run(tmp_path):
    clips = ["clip_a", "clip_b"]
    for clip in clips:
        (tmp_path / "raw" / clip).mkdir(parents=True)
    return Run.open(tmp_path, "2026-12-02_smoke", clips)


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _json(path, value):
    _write(path, json.dumps(value))


def _values(report):
    assert report["available"] is True
    return {m["key"]: m["value"] for m in report["metrics"]}


def test_p1_2_loss_tokens_check(run):
    summary = run.step_dir("P1.2") / "sample_summary.json"
    for loss_tokens in (130, 129):
        values = {"total_tokens": 6192, "image_tokens": 5760, "loss_tokens": loss_tokens}
        _json(summary, values)
        report = step_report(run, "P1.2")
        assert _values(report) == values
        assert report["checks"] == [{"key": "loss_tokens", "op": "==", "threshold": 130,
                                     "passed": loss_tokens == 130, "value": loss_tokens,
                                     "unit": "count", "params": {}}]


def test_p1_2_legacy_tokens_txt(run):
    _write(run.step_dir("P1.2") / "sample_tokens.txt", (
        "# Chuỗi token của mẫu clip_a/2000000: 6192 token, 130 vị trí tính loss (các vị trí khác có nhãn -100)\n"
        "\n       vị trí  số token  loại               loss  nội dung\n"
        "     0-9              10  text                     image in the prompt\n"
        "    10-2889         2880  image                    <|image_pad|> (token ảnh)\n"
        "  2890-5769         2880  image                    <|image_pad|> (token ảnh)\n"
        "  6064-6191          128  future trajectory  có    bin [0, 1]\n"
        "\n# 128 token tương lai\n[0, 1]\n"
    ))
    report = step_report(run, "P1.2")
    assert _values(report) == {"total_tokens": 6192, "image_tokens": 5760, "loss_tokens": 130}
    assert report["checks"][0]["passed"] is True


def test_p1_2_hides_stale_check_and_example(run):
    source = run.step_dir("P1.1")
    _json(source / "dataset.json", {})
    _write(source / "samples.jsonl", '{}\n')
    output = run.step_dir("P1.2")
    summary = "sample_summary.json"
    _json(output / summary, {"total_tokens": 200, "image_tokens": 50, "loss_tokens": 130})
    write_validation(output, phase1_manifest_stamp(source), 1, SampleValidation(), example_summary=summary)
    current = step_report(run, "P1.2")
    assert current["example_summary"] == (output / summary).relative_to(run.path).as_posix()
    assert {check["key"] for check in current["checks"]} == {"all_samples_valid", "loss_tokens"}

    _write(source / "samples.jsonl", '{}\n{}\n')
    stale = step_report(run, "P1.2")
    assert stale["checks"] == [] and stale["metrics"] == [] and stale["example_summary"] is None


def test_p1_2_writes_summary(run, monkeypatch):
    src = run.step_dir("P1.1")
    record = {"id": "clip_a/2000000", "clip_id": "clip_a", "t0_us": 2_000_000, "arrays": "sample.npz"}
    _json(src / "checks.json", {"per_sample": {record["id"]: {}}})
    _json(src / "calibration.json", {})
    np.savez(src / record["arrays"])

    class Collator:
        records = [record]
        meta = {"clips": {"clip_a": {"prepared_dir": "."}}, "traj_tokenizer": {}}
        processor = SimpleNamespace(image_token_id=3, apply_chat_template=lambda *args, **kwargs: "chat")

        def messages(self, record):
            return []

        def __call__(self, records):
            return {"input_ids": np.array([[1, 3, 3, 2, 4]]), "labels": np.array([[-100, -100, -100, 2, 4]])}

    _json(src / "dataset.json", Collator.meta)
    _write(src / "samples.jsonl", json.dumps(record) + "\n")
    monkeypatch.setattr(phase1, "validate_phase1_samples", lambda *args: SampleValidation(valid=[record]))
    monkeypatch.setattr(phase1.Phase1Collator, "from_pretrained", lambda *args: Collator())
    for name in ("camera_calib_from_period", "draw_input", "draw_answer", "TrajTokenizer"):
        monkeypatch.setattr(phase1, name, lambda *args: None)
    monkeypatch.setattr(phase1, "conversation_text", lambda *args: "chat")
    monkeypatch.setattr(phase1, "tokens_text", lambda *args: "tokens")

    phase1.p1_2_conversation(run, sample=("clip_a", 2.0))
    summary = run.step_dir("P1.2") / "clip_a_t0_2.0s_summary.json"
    assert json.loads(summary.read_text(encoding="utf-8")) == {
        "total_tokens": 5, "image_tokens": 2, "loss_tokens": 2,
    }
    report = step_report(run, "P1.2")
    assert _values(report)["loss_tokens"] == 2
    assert report["sample_errors"] == [{
        "id": record["id"], "clip_id": record["clip_id"], "t0_us": record["t0_us"], "reason": "loss_tokens",
    }]


def test_p1_1_and_p2_5_skipped_reasons(run):
    saturated = {"clip_id": "clip_a", "t0_us": 1, "reason": "saturated_tokens"}
    rejected = {"clip_id": "clip_b", "t0_us": 2, "reason": "verdict_wrong"}
    checks = {"num_samples": 3, "future_xy_err_max_m": {"median": 0.2, "max": 0.5},
              "saturated_tokens": 0, "per_sample": {}}
    _json(run.step_dir("P1.1") / "checks.json", {**checks, "skipped": [saturated, saturated]})
    out = run.step_dir("P2.5")
    _json(out / "checks.json", {**checks, "skipped": [saturated, rejected]})
    _json(out / "dataset.json", {"skipped": [rejected], "used": [
        {"cot_source": source} for source in ("vlm", "vlm", "human_corrected")
    ]})
    common = {"samples": 3, "decode_err_median_m": 0.2, "decode_err_max_m": 0.5}
    p1 = step_report(run, "P1.1")
    p2 = step_report(run, "P2.5")
    assert _values(p1) == {**common, "skipped.saturated_tokens": 2}
    assert _values(p2) == {**common, "skipped.saturated_tokens": 1, "skipped.verdict_wrong": 1,
                          "source.vlm": 2, "source.human_corrected": 1}
    assert p1["checks"] == p2["checks"] == []


def test_p1_1_empty_legacy_checks(run):
    _json(run.step_dir("P1.1") / "checks.json", {"num_samples": 0, "future_xy_err_max_m": None,
                                                 "saturated_tokens": 0, "per_sample": {}})
    assert _values(step_report(run, "P1.1")) == {"samples": 0}


def test_p2_1_dropped_by_status(run):
    for clip, statuses in zip(run.clips, [
        ("ok", "outside_window", "invalid_sample: t0 1000000 us: trajectory window outside egomotion",
         "frames: CAM_P_F frame for 1000000 us is 200 ms old (> 100 ms)"),
        ("ok", "outside_window", "invalid_sample: t0 3000000 us: image window outside CAM_P_F camera frames",
         "frames: CAM_P_F no frame at or before 3000000 us"),
    ]):
        _json(run.step_dir("P2.1", clip) / "keyframes.json", [
            {"t_us": t, "sources": [], "clamped_from_us": None, "status": status}
            for t, status in enumerate(statuses)
        ])
    assert _values(step_report(run, "P2.1")) == {
        "keyframes": 2, "dropped.outside_window": 2, "dropped.invalid_sample": 2, "dropped.frames": 2,
    }


def test_p2_2_cost_sum(run):
    out = run.step_dir("P2.2")
    for clip in run.clips:
        _write(out / clip / "cot_1.yaml", "{}")
    (out / "clip_a" / "cot_2.yaml").mkdir()
    usage = {"prompt_tokens": 10, "response_tokens": 5, "reasoning_tokens": 2, "cached_input_tokens": 3}
    rows = [{"clip_id": "clip_a", "t_us": t, "step": step, "usage": {**usage, "cost_usd": cost}}
            for t, (step, cost) in enumerate([("coc", 0.06), ("stage1", 0.9), ("coc", 0.04)])]
    rows.append({"clip_id": "clip_a", "t_us": 4, "step": "coc", "usage": None})
    _write(out / "usage.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    assert _values(step_report(run, "P2.2")) == {
        "traces": 2, "input_tokens": 20, "output_tokens": 10, "cost_usd": 0.10,
    }


def test_p2_3_stage_score_means(run):
    out = run.step_dir("P2.3")
    _json(out / "coc_eval_stage1_evidence.json", [
        {"evaluation": {"visual_evidence_score": 0.25}, "event_timestamp": 2},
        {"evaluation": {"visual_evidence_score": 0.75, "scene_factor_hallucination_score": 0.25}},
        {"evaluation": None, "ok": False},
    ])
    _json(out / "coc_eval_stage2_behavior.json", [{"behavior_match_score": 0.75}, {"behavior_match_score": 1}])
    _json(out / "coc_eval_stage3_causal.json", [{"causal_consistency_score": 1, "decision_supported_by_video": 0.25}])
    report = step_report(run, "P2.3")
    assert _values(report) == {"stage1.visual_evidence_score": 0.5, "stage1.scene_factor_hallucination_score": 0.25,
                               "stage2.behavior_match_score": 0.875, "stage3.causal_consistency_score": 1}
    assert report["checks"] == []


def test_p2_3_skips_invalid_score_values(run):
    path = run.step_dir("P2.3") / "coc_eval_stage1_evidence.json"
    _json(path, [
        {"evaluation": {"visual_evidence_score": None, "scene_factor_hallucination_score": 0.75}},
        *[{"evaluation": {"visual_evidence_score": value}}
          for value in (0.25, "0.25", True, float("nan"), float("inf"), float("-inf"), 0.75)],
        {"evaluation": {"scene_factor_hallucination_score": 0.25, "invalid_score": None}},
    ])
    assert _values(step_report(run, "P2.3")) == {
        "stage1.visual_evidence_score": 0.5, "stage1.scene_factor_hallucination_score": 0.5,
    }


def test_p2_4_counts(run):
    path = run.step_dir("P2.4") / "review.yaml"
    assert step_report(run, "P2.4") == UNAVAILABLE
    out = run.step_dir("P2.2")
    for clip, t_us in [("clip_a", t * 1_000_000) for t in range(1, 5)] + [
        ("clip_b", 5_000_000), ("clip_b", 6_000_000),
    ]:
        _write(out / clip / f"cot_{t_us}.yaml", yaml.safe_dump({
            "event_start_timestamp": t_us,
            "final_content": {"ego_behavior_schema": {"effect_on_ego_behavior": "A sentence"}},
        }))
    assert _values(step_report(run, "P2.4")) == {
        "reviewed": 0, "total": 6, "ok": 0, "wrong": 0, "unsure": 0, "corrected": 0,
    }
    entries = [
        ("clip_a", 1.049, "ok", ""),
        ("clip_a", 2, "ok", None),
        ("clip_a", 3, "wrong", "A corrected sentence"),
        ("clip_a", 4, "unsure", ""),
        ("clip_b", 5, None, ""),
        ("clip_b", 6.05, "ok", "Past the matching window"),
        ("clip_a", 6, "wrong", "The label belongs to clip_b"),
    ]
    labels = [{"clip_id": clip, "t_s": t, "verdict": verdict, "corrected_coc": correction}
              for clip, t, verdict, correction in entries]
    _write(path, yaml.safe_dump({"reviewer": "test", "labels": labels}))
    assert _values(step_report(run, "P2.4")) == {
        "reviewed": 4, "total": 6, "ok": 2, "wrong": 1, "unsure": 1, "corrected": 1,
    }


@pytest.mark.parametrize("phase,source", [(1, "P1.1"), (2, "P2.5")])
def test_export_readiness_and_history(run, phase, source, monkeypatch):
    now = 0.0
    monkeypatch.setattr("tagdrive.pipeline.report.monotonic", lambda: now, raising=False)
    node = f"E{phase}"
    assert step_report(run, node)["available"] is False
    out = run.step_dir(source)
    clip = {"prepared_dir": "../prepared", "source_dir": "../raw"}
    _json(out / "dataset.json", {"clips": {"clip_a": clip, "clip_b": clip},
                                "traj_tokenizer": {"config": "config.json"}})
    records = [
        {"id": f"{cid}/{i}", "clip_id": cid, "arrays": f"{i}.npz", "images": {"front": ["frame.jpg"]}}
        for i, cid in enumerate(("clip_a", "clip_a", "clip_b"))
    ]
    _write(out / "samples.jsonl", "".join(json.dumps(row) + "\n" for row in records))
    for record in records:
        _write(out / record["arrays"], "array")
    calibration = out.parent / "prepared" / "calibration.json"
    source_image = out.parent / "raw" / "frame.jpg"
    _write(calibration, "{}")
    _write(source_image, "frame")
    _json(out / "checks.json", {"skipped": [{"reason": "a"}, {"reason": "b"}]})
    expected = _values(step_report(run, node))
    assert {k: v for k, v in expected.items() if k != "est_size_mb"} == {
        "samples_ready": 3, "clips": 2, "skipped": 2, "exports": 0,
    }
    assert expected["est_size_mb"] > ((out / "samples.jsonl").stat().st_size + 29) / 1_000_000

    scanned = []
    watched = []
    original = Path.stat

    def track_assets(self, *args, **kwargs):
        if self.suffix in (".npz", ".jpg"):
            scanned.append(self)
        if self in (calibration, source_image.parent):
            watched.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", track_assets)
    assert _values(step_report(run, node)) == expected
    assert scanned == []
    assert sorted(watched) == sorted([calibration, source_image.parent])

    _write(out / records[0]["arrays"], "larger array")
    with (out / "samples.jsonl").open("a") as manifest:
        manifest.write("\n")
    updated = _values(step_report(run, node))
    assert scanned
    assert updated == {**expected, "est_size_mb": pytest.approx(expected["est_size_mb"] + 0.000007)}

    _write(calibration, '{"a":0}')
    calibrated = _values(step_report(run, node))
    assert calibrated["est_size_mb"] == pytest.approx(updated["est_size_mb"] + 0.000010)

    source_image.write_text("frame_more")
    now = 29.99
    assert _values(step_report(run, node)) == calibrated
    now = 30.0
    refreshed = _values(step_report(run, node))
    assert refreshed["est_size_mb"] == pytest.approx(calibrated["est_size_mb"] + 0.000010)

    base = run.data_root / "exports" / run.run_id
    pack = base / f"phase{phase}_20261202-073000"
    _json(pack / "dataset.json", {})
    _write(pack / "samples.jsonl", '{"id": "sample"}\n')
    _json(base / f"phase{phase}_20261202-073001" / "dataset.json", {})  # damaged, no samples.jsonl
    _json(base / f"phase{3 - phase}_20261202-073000" / "dataset.json", {})
    report = step_report(run, node)
    assert _values(report) == {**refreshed, "exports": 1}
    assert [metric["key"] for metric in report["metrics"]] == list(expected)
    assert report["metrics"][3]["unit"] == "mb"


@pytest.mark.parametrize("node, artifact", [
    ("P1.1", "checks.json"), ("P1.2", "sample_summary.json"), ("P1.2", "sample_tokens.txt"),
    ("P2.2", "usage.jsonl"), ("P2.3", "coc_eval_stage1_evidence.json"), ("P2.4", "review.yaml"),
])
def test_corrupt_artifacts_are_reported(run, node, artifact):
    _write(run.step_dir(node) / artifact, "{")
    report = step_report(run, node)
    assert report == {**UNAVAILABLE, "error": report["error"]}
    assert report["error"]


def test_phase2_api_total_and_reused_call_date(run):
    from fastapi.testclient import TestClient

    from tagdrive.server.app import create_app

    usage = {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": 0.10}
    _write(run.step_dir("P2.2") / "usage.jsonl", json.dumps({"step": "coc", "usage": usage}) + "\n")
    out = run.step_dir("P2.3")
    for stage, name in enumerate(("evidence", "behavior", "causal"), 1):
        _json(out / f"coc_eval_stage{stage}_{name}.json", [
            {"usage": {**usage, "cost_usd": 0.03}, "evaluation": {}},
            {"usage": None, "evaluation": None},
        ])
    for node in ("P2.2", "P2.3"):
        run.record_step(node, "reuse", source="old_run", date="2026-11-26")

    assert _values(step_report(run, "P2.3")) == {"input_tokens": 30, "output_tokens": 15, "cost_usd": 0.09}
    assert _values(step_report(run, "P2.2"))["phase2_cost_usd"] == pytest.approx(0.19)
    response = TestClient(create_app(run.data_root)).get(f"/api/runs/{run.run_id}/report")
    assert response.status_code == 200
    for node in ("P2.2", "P2.3"):
        assert response.json()["nodes"][node]["original_call_date"] == "2026-11-26"


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": None}])
def test_phase2_total_omitted_when_validation_has_no_cost(run, usage):
    _write(run.step_dir("P2.2") / "usage.jsonl", json.dumps({
        "step": "coc", "usage": {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": 0.1},
    }) + "\n")
    _json(run.step_dir("P2.3") / "coc_eval_stage1_evidence.json",
          [{"evaluation": {"visual_evidence_score": 0.8}, "usage": usage}])
    assert _values(step_report(run, "P2.2"))["cost_usd"] == 0.1
    assert "phase2_cost_usd" not in _values(step_report(run, "P2.2"))
    validation = _values(step_report(run, "P2.3"))
    assert validation["stage1.visual_evidence_score"] == 0.8
    assert "cost_usd" not in validation


@pytest.mark.parametrize("broken", [
    {"prompt_tokens": 10, "cost_usd": 0.04},
    {"prompt_tokens": True, "response_tokens": 5, "cost_usd": 0.04},
    {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": "bad"},
    {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": float("nan")},
    {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": None},
    "unreadable",
])
def test_p2_3_preserves_scores_and_skips_only_malformed_usage(run, broken):
    actual = {"prompt_tokens": 10, "response_tokens": 5, "cost_usd": 0.03}
    _write(run.step_dir("P2.2") / "usage.jsonl", json.dumps({"step": "coc", "usage": actual}) + "\n")
    _json(run.step_dir("P2.3") / "coc_eval_stage1_evidence.json", [
        {"evaluation": {"visual_evidence_score": 0.5}, "usage": broken},
        None,  # A damaged evaluation row must not hide intact rows.
        {"evaluation": {"visual_evidence_score": 1}, "usage": actual},
    ])
    report = step_report(run, "P2.3")
    multiplier = 2 if isinstance(broken, dict) and broken.get("cost_usd", 0) is None else 1
    assert _values(report) == {"stage1.visual_evidence_score": 0.75, "input_tokens": 10 * multiplier,
                               "output_tokens": 5 * multiplier}
    assert "phase2_cost_usd" not in _values(step_report(run, "P2.2"))
