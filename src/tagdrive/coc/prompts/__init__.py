"""Prompts copied from NVlabs/alpamayo-coc-autolabeler@4dda809 (Apache-2.0); see each file header.
`coc_structured` is tagdrive's: the repo CoC prompt plus the structured CoC sample of the paper."""

from . import coc, coc_structured, stage1_evidence, stage2_behavior, stage3_causal

STAGES = {1: stage1_evidence, 2: stage2_behavior, 3: stage3_causal}


def coc_prompt(structured: bool):
    """The CoC prompt module: the repo's (one sentence) or the structured one."""
    return coc_structured if structured else coc
