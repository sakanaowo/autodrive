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


def test_process_nodes_sit_between_data_nodes():
    kind = {n.id: n.kind for n in NODES}
    for e in EDGES:
        assert not (kind[e.source] == "process" and kind[e.target] == "process"), e


def test_a_to_c_steps_follow_the_note():
    a2c = node("a_to_c")
    assert [s.no for s in a2c.steps] == ["0", "1", "2", "3", "4", "5", "6"]
    assert a2c.steps[-1].name == "Người duyệt" and a2c.steps[-1].added


def test_graph_dict_is_json_with_in_out():
    g = graph_dict()
    json.dumps(g, ensure_ascii=False)
    a2c = next(n for n in g["nodes"] if n["id"] == "a_to_c")
    assert a2c["inputs"] == ["clip"] and a2c["outputs"] == ["sample_c"]
    assert a2c["steps"][2]["name"] == "Chọn keyframe"
    assert list(a2c["steps"][2]["feeds"]) == ["a_to_c.3", "b_to_c.2"]


def test_every_step_says_in_does_out_and_feeds_resolve():
    for n in NODES:
        for s in n.steps:
            assert s.does and s.inputs and s.outputs, (n.id, s.no)
            for ref in s.feeds:
                target, step = resolve(ref)  # raises if the node or step does not exist
                assert (target.id, step and step.no) != (n.id, s.no), f"{n.id}.{s.no} feeds itself"
            assert s.todo or s.view, (n.id, s.no)


def test_data_nodes_have_a_view():
    assert {n.id: n.view for n in NODES if n.kind == "data"} == {
        "raw": "raw", "clip": "clip", "sample_b": "sample_b", "sample_c": "sample_c"}


@pytest.mark.skipif(not VAULT.is_dir(), reason="vault not next to the repo")
@pytest.mark.parametrize("n", [n for n in NODES if n.note], ids=lambda n: n.id)
def test_note_exists_and_step_numbers_match(n):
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
    # steps whose picture is drawn now (prep 1-5, A -> C 0-2) also have the detailed method
    for ref in ("prep.1", "prep.2", "prep.3", "prep.4", "prep.5", "a_to_c.0", "a_to_c.1", "a_to_c.2"):
        _, s = resolve(ref)
        assert s.how and s.how.steps and s.how.code, ref
        for p in s.how.params:
            assert p.source.startswith(("=", "prep.", "cut_in.", "coc.")), (ref, p)


def test_graph_dict_io_items_have_text_and_ref():
    a2c = next(n for n in graph_dict()["nodes"] if n["id"] == "a_to_c")
    assert a2c["steps"][0]["outputs"][1] == {"text": "tags.jsonl: tag cut-in (bắt đầu, kết thúc)", "ref": "tags"}


def test_every_process_step_says_why():
    from tagdrive.server.graph import WHY

    keys = {f"{n.id}.{s.no}" for n in NODES for s in n.steps}
    assert set(WHY) == keys  # one line per step, no stale keys
    assert all(len(v) < 160 for v in WHY.values())
