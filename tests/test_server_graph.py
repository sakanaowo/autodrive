import json
import re
from pathlib import Path

import pytest

from tagdrive.server.graph import EDGES, NODES, graph_dict, node, resolve

VAULT = Path(__file__).resolve().parents[2] / "vault"


def test_ids_unique_and_edges_resolve():
    ids = [n.id for n in NODES]
    assert len(ids) == len(set(ids))
    for e in EDGES:
        assert e.source in ids and e.target in ids


def test_kinds_and_steps():
    for n in NODES:
        assert n.kind in {"data", "process", "todo"}
        assert n.what
        if n.kind == "process":
            assert n.steps, n.id
            nos = [s.no for s in n.steps]
            assert len(nos) == len(set(nos)), n.id
        else:
            assert not n.steps, n.id


def test_process_nodes_have_inputs_and_outputs():
    # the canvas chains some processes directly (Chọn keyframe -> Gán nhãn CoC)
    for n in NODES:
        if n.kind == "process":
            assert any(e.target == n.id for e in EDGES) and any(e.source == n.id for e in EDGES), n.id


def test_phase2_follows_the_canvas():
    assert [s.no for s in node("kf_select").steps] == ["1", "2", "3", "4", "5", "6"]
    lab = node("coc_label")
    assert [s.no for s in lab.steps] == ["1", "2", "3", "4"] and lab.steps[-1].name == "Người duyệt"
    sample = node("coc_sample")
    assert [s.no for s in sample.steps] == ["1", "2", "3", "4"] and not any(s.added for s in sample.steps)
    assert not any(s.todo for s in sample.steps)
    chain = [("clip", "kf_select"), ("kf_select", "coc_label"), ("coc_label", "coc_trace"),
             ("coc_trace", "coc_sample"), ("clip", "coc_sample"), ("coc_sample", "sample_c")]
    assert all(any((e.source, e.target) == c for e in EDGES) for c in chain)


def test_nodes_sit_in_canvas_groups():
    from tagdrive.server.graph import GROUPS

    ids = {g for g, _ in GROUPS}
    assert all(n.group is None or n.group in ids for n in NODES)
    assert {n.id for n in NODES if n.group == "phase2"} == {"kf_select", "coc_label", "coc_trace", "coc_sample",
                                                             "sample_c"}


def test_graph_dict_is_json_with_in_out():
    g = graph_dict()
    json.dumps(g, ensure_ascii=False)
    kf = next(n for n in g["nodes"] if n["id"] == "kf_select")
    assert kf["inputs"] == ["clip"] and kf["outputs"] == ["coc_label"]
    assert kf["steps"][5]["name"] == "Kiểm tra keyframe"
    assert list(kf["steps"][5]["feeds"]) == ["coc_label.1", "coc_sample.2"]
    assert [x["id"] for x in g["groups"]] == ["prep", "phase0", "phase1", "phase2", "training"]


def test_every_step_says_in_does_out_and_feeds_resolve():
    for n in NODES:
        for s in n.steps:
            assert s.does and s.inputs and s.outputs, (n.id, s.no)
            for ref in s.feeds:
                target, step = resolve(ref)  # raises if the node or step does not exist
                assert (target.id, step and step.no) != (n.id, s.no), f"{n.id}.{s.no} feeds itself"
            assert s.todo or s.view or s.how, (n.id, s.no)  # a step without a picture still says how


def test_data_nodes_have_a_view():
    assert {n.id: n.view for n in NODES if n.kind == "data"} == {
        "raw": "raw", "clip": "clip", "sample_b": "sample_b", "coc_trace": "coc_trace", "sample_c": "sample_c"}


@pytest.mark.skipif(not VAULT.is_dir(), reason="vault not next to the repo")
@pytest.mark.parametrize("n", [n for n in NODES if n.note], ids=lambda n: n.id)
def test_note_exists_and_step_numbers_match(n):
    # only process nodes number their steps like the note; data / todo notes have their own structure
    path = VAULT / n.note
    assert path.is_file(), path
    if n.kind != "process":
        return
    in_note = re.findall(r"^(\d+)\. ", path.read_text(), flags=re.M)
    assert [s.no for s in n.steps if not s.added] == in_note


def test_quick_view_refs_are_known():
    from tagdrive.server.graph import PREVIEWS

    for n in NODES:
        for s in n.steps:
            for io in (*s.inputs, *s.outputs):
                assert io.text and (io.ref is None or io.ref in PREVIEWS), (n.id, s.no, io)


def test_steps_with_a_picture_explain_how():
    # steps whose picture is drawn now (preprocessing, keyframe selection) also have the detailed method
    for ref in ("prep.1", "prep.2", "prep.3", "prep.4", *(f"kf_select.{i}" for i in range(1, 7))):
        _, s = resolve(ref)
        assert s.how and s.how.steps and s.how.code, ref
        for p in s.how.params:
            assert p.source.startswith(("=", "prep.", "cut_in.", "coc.")), (ref, p)


def test_graph_dict_io_items_have_text_and_ref():
    kf = next(n for n in graph_dict()["nodes"] if n["id"] == "kf_select")
    assert kf["steps"][2]["outputs"][1] == {"text": "tags.jsonl: tag cut-in (bắt đầu, kết thúc)", "ref": "tags"}


def test_every_process_step_says_why():
    from tagdrive.server.graph import WHY

    keys = {f"{n.id}.{s.no}" for n in NODES for s in n.steps}
    assert set(WHY) == keys  # one line per step, no stale keys
    assert all(len(v) < 160 for v in WHY.values())
