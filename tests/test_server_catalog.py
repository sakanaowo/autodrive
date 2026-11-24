import json

import pytest
import yaml

from tagdrive.server.catalog import Catalog, NotFound
from tagdrive.server.config import UiConfig


def _clip(root, cid, dur_us=12_000_000, cams=("CAM_P_F", "CAM_P_L")):
    d = root / "processed" / cid
    d.mkdir(parents=True)
    meta = {"clip_id": cid, "vehicle": "VF6_01", "duration_us": dur_us, "cameras": list(cams),
            "frames": {c: 360 for c in cams}}
    (d / "meta.json").write_text(json.dumps(meta))


def _run(root, name, clips):
    d = root / "coc" / name
    d.mkdir(parents=True)
    (d / "run.yaml").write_text(yaml.safe_dump({"runs": [
        {"clip_id": clips[0], "model": "old-model", "reasoning_effort": "low"},
        {"clip_id": clips[-1], "model": "gpt-x", "reasoning_effort": "medium", "time": "2026-11-19T10:00:00"}]}))
    rows = [{"clip_id": c, "t_us": 2_000_000, "step": s, "usage": {"cost_usd": 0.1}, "error": None}
            for c in clips for s in ("coc", "stage1")]
    rows.append({"clip_id": clips[0], "t_us": 3_000_000, "step": "coc", "usage": None, "error": "boom"})
    (d / "usage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for c in clips:
        cd = d / c
        cd.mkdir()
        kfs = [{"t_us": 0, "sources": [{"kind": "meta_action", "tag": "ego.long.maintain_speed"}],
                "clamped_from_us": None, "status": "outside_window"},
               {"t_us": 2_000_000, "sources": [{"kind": "cut_in", "tag": "cut_in"}],
                "clamped_from_us": 900_000, "status": "ok"}]
        (cd / "keyframes.json").write_text(json.dumps(kfs))
        (cd / "cot_2000000.yaml").write_text("x: 1\n")
    (d / "superseded").mkdir()  # not a clip


@pytest.fixture
def cat(tmp_path):
    for cid in ("clip_b", "clip_a", "clip_c"):
        _clip(tmp_path, cid)
    (tmp_path / "processed" / "not_a_clip").mkdir()
    _run(tmp_path, "run1", ["clip_a", "clip_b"])
    cfg = UiConfig(processed_dir=tmp_path / "processed", coc_dir=tmp_path / "coc",
                   cut_in_dir=tmp_path / "cut_in", vault_dir=tmp_path / "vault")
    return Catalog(cfg)


def test_clips_sorted_and_paged(cat):
    page = cat.clips(limit=2, offset=0)
    assert page["total"] == 3
    assert [c["id"] for c in page["items"]] == ["clip_a", "clip_b"]
    assert page["items"][0]["duration_s"] == 12.0
    assert page["items"][0]["cameras"] == ["CAM_P_F", "CAM_P_L"]
    assert page["items"][0]["frames"] == {"CAM_P_F": 360, "CAM_P_L": 360}
    assert [c["id"] for c in cat.clips(limit=2, offset=2)["items"]] == ["clip_c"]


def test_runs_summary(cat):
    page = cat.runs()
    assert page["total"] == 1
    r = page["items"][0]
    assert r["name"] == "run1"
    assert r["model"] == "gpt-x" and r["reasoning_effort"] == "medium" and r["updated"] == "2026-11-19T10:00:00"
    assert r["clips"] == ["clip_a", "clip_b"]
    assert r["cost_usd"] == pytest.approx(0.4)
    assert r["errors"] == 1


def test_keyframes_with_label_flag(cat):
    page = cat.keyframes("run1", "clip_a")
    assert page["total"] == 2
    ok = page["items"][1]
    assert ok["t_us"] == 2_000_000 and ok["status"] == "ok" and ok["has_label"]
    assert not page["items"][0]["has_label"]


def test_missing_things_raise_not_found(cat):
    with pytest.raises(NotFound):
        cat.clip_dir("nope")
    with pytest.raises(NotFound):
        cat.keyframes("run1", "clip_c")
    with pytest.raises(NotFound):
        cat.run_dir("nope")


@pytest.mark.parametrize("bad", ["..", ".", "../processed", "a/b", "", "clip_a/../clip_b"])
def test_path_escape_rejected(cat, bad):
    with pytest.raises(ValueError):
        cat.clip_dir(bad)
    with pytest.raises(ValueError):
        cat.run_dir(bad)


def test_limit_bounds(cat):
    with pytest.raises(ValueError):
        cat.clips(limit=0)
    with pytest.raises(ValueError):
        cat.clips(offset=-1)


def test_keyframes_carry_the_verdict(cat):
    run_dir = cat.run_dir("run1")
    (run_dir / "review.yaml").write_text(
        "reviewer: me\nlabels:\n- {clip_id: clip_a, t_s: 2.0, coc: x, verdict: wrong, note: '', corrected_coc: ''}\n")
    try:
        items = cat.keyframes("run1", "clip_a")["items"]
        assert items[1]["verdict"] == "wrong" and items[0]["verdict"] is None
        (run_dir / "review.yaml").write_text("labels:\n- {clip_id: clip_a, t_s: 2.0, verdict: maybe}\n")
        assert cat.keyframes("run1", "clip_a")["items"][1]["verdict"] is None  # unreadable review: list still loads
    finally:
        (run_dir / "review.yaml").unlink()
