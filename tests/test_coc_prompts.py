"""The copied prompts stay verbatim until someone edits them and bumps PROMPT_VERSION."""

import importlib.util
from pathlib import Path

import pytest

from tagdrive.coc import prompts as P
from tagdrive.coc.schemas import STAGE_SCHEMAS, CoCOutput, Stage1Eval, check_scores

REPO = Path(__file__).resolve().parents[2] / "alpamayo-coc-autolabeler"
STAGE_DIR = REPO / "scripts" / "coc_validation_stage"
STAGE_FILES = {1: "eval_stage1_coc_evidence_vllm", 2: "eval_stage2_coc_behavior_vllm", 3: "eval_stage3_coc_causal_vllm"}
needs_repo = pytest.mark.skipif(not REPO.is_dir(), reason="alpamayo-coc-autolabeler not next to tagdrive")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_repo
@pytest.mark.skipif(P.coc.PROMPT_VERSION != "coc_autolabeling_release", reason="prompt edited on purpose")
def test_coc_prompt_is_verbatim():
    src = _load(REPO / "src/coc_labeling/prompts/vlm/coc.py", "_repo_coc_prompt")
    for name in ("PROMPT_VERSION", "system", "images_prompt", "meta_action_prompt", "ego_state_prompt",
                 "general_prompt", "general_example", "question_prompt", "output_prompts"):
        assert getattr(P.coc, name) == getattr(src, name), name


@needs_repo
@pytest.mark.parametrize("stage", [1, 2, 3])
def test_stage_prompt_is_verbatim(stage, monkeypatch):
    mine = P.STAGES[stage]
    if mine.PROMPT_VERSION != f"coc_validation_stage{stage}@4dda809":
        pytest.skip("prompt edited on purpose")
    monkeypatch.syspath_prepend(str(STAGE_DIR))  # the scripts import their sibling `common`
    src = _load(STAGE_DIR / f"{STAGE_FILES[stage]}.py", f"_repo_stage{stage}")
    assert mine.EVAL_KEYS == src.EVAL_KEYS
    assert mine.PROMPT_TEMPLATE == src.PROMPT_TEMPLATE
    assert mine.OUTPUT_NAME == src.SPEC.default_json.removesuffix(".json")
    assert (mine.START_OFFSET_S, mine.DURATION_S) == (src.SPEC.start_offset_sec, src.SPEC.duration_sec)
    row = src.NormalizedRow(row_index=0, clip_id="clip", event_timestamp=2_000_000, coc_label="Yield to the SUV.",
                            label_class_identifier="", yaml_path="x.yaml", video_path_hint="")
    assert mine.build_prompt("clip", 2_000_000, "Yield to the SUV.") == src.build_prompt(row)


def test_stage_schemas_have_the_eval_keys():
    for stage, schema in STAGE_SCHEMAS.items():
        assert tuple(schema.model_fields) == P.STAGES[stage].EVAL_KEYS


def test_stage_windows_split_the_8s_clip():
    s1, s2, s3 = (P.STAGES[k] for k in (1, 2, 3))
    assert (s1.START_OFFSET_S, s1.DURATION_S) == (0.0, 2.0)
    assert (s2.START_OFFSET_S, s2.DURATION_S) == (2.0, 6.0)
    assert (s3.START_OFFSET_S, s3.DURATION_S) == (0.0, 8.0)


def test_coc_output_shape():
    out = CoCOutput.model_validate({"ego_behavior_schema": {"effect_on_ego_behavior": "Keep lane."}})
    assert out.ego_behavior_schema.effect_on_ego_behavior == "Keep lane."


def test_check_scores():
    ok = Stage1Eval(visual_evidence_score=0.9, scene_factor_hallucination_score=0.0, explanation="x")
    assert check_scores(ok) is None
    bad = Stage1Eval(visual_evidence_score=1.2, scene_factor_hallucination_score=0.0, explanation="x")
    assert check_scores(bad) == "validation_error:invalid_score:visual_evidence_score"
    nan = Stage1Eval(visual_evidence_score=0.5, scene_factor_hallucination_score=float("nan"), explanation="x")
    assert check_scores(nan) == "validation_error:invalid_score:scene_factor_hallucination_score"
