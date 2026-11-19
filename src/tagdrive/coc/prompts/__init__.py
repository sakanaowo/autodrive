"""Prompts copied from NVlabs/alpamayo-coc-autolabeler@4dda809 (Apache-2.0); see each file header."""

from . import coc, stage1_evidence, stage2_behavior, stage3_causal

STAGES = {1: stage1_evidence, 2: stage2_behavior, 3: stage3_causal}
