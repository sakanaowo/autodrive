"""Structured CoC sample (paper §4.1): prompt, schema, label record and review entry. The structured part
stays in the label file; a phase 2 sample points to it (`coc_trace`)."""

import json

import pytest
from pydantic import ValidationError

from helpers import FakeOpenAI, make_raw_clip
from tagdrive.coc import prompts as P
from tagdrive.coc.config import CocConfig, Price
from tagdrive.coc.keyframes import Keyframe
from tagdrive.coc.label import label_keyframe
from tagdrive.coc.openai_client import ResponsesClient
from tagdrive.coc.review import review_template
from tagdrive.coc.schemas import (LATERAL_DECISIONS, LONGITUDINAL_DECISIONS, StructuredCoCOutput, coc_sentence,
                                  structured_part)
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import PreparedClip
from tagdrive.schema import Tag

COC = "Slow down to maintain a safe distance from the black SUV cutting into the lane from the right."
STRUCTURED = {
    "driving_decision": {"longitudinal": "Yield (agent right-of-way)", "lateral": "Lane keeping & centering",
                         "lateral_direction": "none"},
    "critical_components": [{"category": "Critical objects", "uncertainty": "low",
                             "description": "black SUV on the front right cutting into the ego lane"}],
    "ego_behavior_schema": {"effect_on_ego_behavior": COC},
}
TAGS = [Tag("c", "ego.long.gentle_deceleration", 0.0, 3.0, 1.0, "t")]
KF = Keyframe(2_000_000, [{"kind": "meta_action"}])


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("structured")
    raw = make_raw_clip(root / "raw", seconds=10.0, nav_end_s=18.0)
    return PreparedClip(convert_clip(raw, root / "processed", PrepConfig()))


def test_structured_prompt_only_changes_the_output_format():
    repo, mine = P.coc.output_prompts, P.coc_structured.output_prompts
    head, tail = repo.split(P.coc_structured.REPO_FORMAT)
    assert mine.startswith(head) and mine.endswith(tail)
    assert P.coc_structured.REPO_FORMAT not in mine and '"driving_decision"' in mine
    assert all(d in mine for d in LONGITUDINAL_DECISIONS + LATERAL_DECISIONS)
    assert P.coc_structured.system == P.coc.system and P.coc_structured.PROMPT_VERSION != P.coc.PROMPT_VERSION
    assert P.coc_prompt(True) is P.coc_structured and P.coc_prompt(False) is P.coc


def test_schema_keeps_the_closed_set():
    StructuredCoCOutput.model_validate(STRUCTURED)
    bad = json.loads(json.dumps(STRUCTURED))
    bad["driving_decision"]["longitudinal"] = "Keep Distance"
    with pytest.raises(ValidationError):
        StructuredCoCOutput.model_validate(bad)


def test_sentence_and_structured_part_of_both_label_kinds():
    assert coc_sentence(STRUCTURED) == COC
    assert structured_part(STRUCTURED) == {k: STRUCTURED[k] for k in ("driving_decision", "critical_components")}
    repo = {"ego_behavior_schema": {"effect_on_ego_behavior": COC}}
    assert coc_sentence(repo) == COC and structured_part(repo) is None


def test_structured_label(clip):
    sdk = FakeOpenAI([json.dumps(STRUCTURED)])
    client = ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)}, reasoning_effort="medium")
    rec = label_keyframe(client, clip, KF, TAGS, CocConfig(structured=True))
    assert rec["coc_prompt_version"] == "coc_structured_v1"
    assert rec["final_content"] == StructuredCoCOutput.model_validate(STRUCTURED).model_dump()
    assert rec["prompt"][-1]["content"] == P.coc_structured.output_prompts
    assert coc_sentence(rec["final_content"]) == COC
    assert structured_part(rec["final_content"])["driving_decision"]["longitudinal"] == "Yield (agent right-of-way)"


def test_review_entry_shows_the_structured_part():
    text = review_template([("clipA", 2_000_000, COC, structured_part(STRUCTURED)), ("clipB", 1_000_000, COC)],
                           {"reviewer": None, "labels": []})
    assert "vlm_structured" in text and "[Critical objects] black SUV" in text
    assert text.count("  vlm_structured:") == 1  # only clipA's entry (the header also names the field)
