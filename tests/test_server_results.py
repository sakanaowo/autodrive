import json
import shutil

import yaml

from tagdrive.server.catalog import Catalog
from tagdrive.server.results import labels


def _cat_with_copy(ws, tmp_path):
    coc = tmp_path / "coc"
    shutil.copytree(ws["cfg"].coc_dir, coc)
    return Catalog(ws["cfg"].__class__(**{**ws["cfg"].__dict__, "coc_dir": coc})), coc / ws["run"]


def test_labels_list_scores_and_sample_state(ui_ws):
    r = labels(Catalog(ui_ws["cfg"]), ui_ws["run"])
    assert len(r["items"]) == 1 and r["needs_rebuild"] == 0
    it = r["items"][0]
    assert it["t_us"] == ui_ws["kf_us"] and it["coc"] and it["verdict"] is None
    assert all(s["ok"] for s in it["stages"].values())
    assert min(s["min"] for s in it["stages"].values()) == 0.70  # same "thấp nhất" as the step stats
    assert it["sample"] == {"human_review": None, "stale": False}
    json.dumps(r)


def test_new_verdict_marks_the_sample_stale(ui_ws, tmp_path):
    cat, run_dir = _cat_with_copy(ui_ws, tmp_path)
    (run_dir / "review.yaml").write_text(yaml.safe_dump({"reviewer": "me", "labels": [
        {"clip_id": ui_ws["clip_id"], "t_s": ui_ws["kf_us"] / 1e6, "coc": "x", "verdict": "ok", "note": "",
         "corrected_coc": ""}]}))
    r = labels(cat, ui_ws["run"], ui_ws["clip_id"])
    assert r["items"][0]["verdict"] == "ok" and r["items"][0]["sample"]["stale"] and r["needs_rebuild"] == 1


def test_offline_rebuild_entries_do_not_hide_the_label_settings(ui_ws, tmp_path):
    from tagdrive.server.graph import graph_dict
    from tagdrive.server.how import fill_params

    cat, run_dir = _cat_with_copy(ui_ws, tmp_path)
    runs = yaml.safe_load((run_dir / "run.yaml").read_text())
    runs["runs"].append({"clip_id": ui_ws["clip_id"], "offline": True, "model": "other-model"})
    (run_dir / "run.yaml").write_text(yaml.safe_dump(runs))
    g = fill_params(graph_dict(), cat, ui_ws["clip_id"], ui_ws["run"])
    lab = next(n for n in g["nodes"] if n["id"] == "coc_label")
    model = next(p for p in lab["steps"][1]["how"]["params"] if p["source"] == "run.model")
    assert model["value"] == "gpt-6.1-terra"


def test_sample_c_reads_the_written_sample(ui_ws):
    import pytest

    from tagdrive.server.catalog import NotFound
    from tagdrive.server.results import sample_c

    cat = Catalog(ui_ws["cfg"])
    r = sample_c(cat, ui_ws["run"], ui_ws["clip_id"], ui_ws["kf_us"])
    assert len(r["action"]["accel_mps2"]) == 64 and len(r["action"]["curvature_1pm"]) == 64
    assert len(r["future_xyz"]) == 64 and len(r["future_t"]) == 64
    names = {a["name"]: a["shape"] for a in r["arrays"]}
    assert names["action"] == [64, 2] and names["ego_history_xyz"] == [16, 3]
    assert r["meta"]["cot"] and "image_files" not in r["meta"] and r["n_image_files"] > 0
    assert r["stale"] is False and r["files"]["npz_bytes"] > 0
    json.dumps(r)
    with pytest.raises(NotFound):
        sample_c(cat, ui_ws["run"], ui_ws["clip_id"], ui_ws["kf_us"] + 1)


def test_summary_cost_verdicts_and_agreement(ui_ws):
    from tagdrive.server.results import summary

    r = summary(Catalog(ui_ws["cfg"]), ui_ws["run"])
    (c,) = r["cost"]
    assert c["clip_id"] == ui_ws["clip_id"] and c["calls"] == 4 and c["coc"] > 0 and c["stage3"] > 0
    assert abs(sum(c[s] for s in ("coc", "stage1", "stage2", "stage3")) - r["run"]["cost_usd"]) < 1e-9
    assert r["verdicts"] == {"ok": 0, "wrong": 0, "unsure": 0, "none": 1}
    assert r["disagree"] == []  # "cutting in" inside the window of the tagger's cut-in
    json.dumps(r)


def test_summary_lists_both_kinds_of_disagreement(ui_ws, tmp_path):
    from tagdrive.schema import Tag, write_jsonl
    from tagdrive.server.results import CUT_RE, summary

    assert CUT_RE.search("as an SUV cuts in from the right") and CUT_RE.search("the cut-in car")
    assert not CUT_RE.search("cut the corner") and not CUT_RE.search("a shortcut in town")
    cut = tmp_path / "cut_in"
    cfg = ui_ws["cfg"].__class__(**{**ui_ws["cfg"].__dict__, "cut_in_dir": cut})
    cat = Catalog(cfg)
    (cut / ui_ws["clip_id"]).mkdir(parents=True)
    (cut / ui_ws["clip_id"] / "tags.jsonl").write_text("")
    (d,) = summary(cat, ui_ws["run"])["disagree"]  # VLM says cut-in, the tagger has nothing
    assert d["kind"] == "vlm_only" and d["t_us"] == ui_ws["kf_us"] and d["frame_idx"] >= 0
    # a tag far from every label window: the tagger alone
    write_jsonl([Tag(ui_ws["clip_id"], "cut_in", 9.0, 9.5, 0.9, "t@0", {"track_id": 7})],
                cut / ui_ws["clip_id"] / "tags.jsonl")
    kinds = sorted(x["kind"] for x in summary(cat, ui_ws["run"])["disagree"])
    assert kinds == ["tagger_only", "vlm_only"]
