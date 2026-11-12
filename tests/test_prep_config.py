from pathlib import Path

import pytest

from tagdrive.prep.config import PrepConfig

REPO = Path(__file__).resolve().parents[1]


def test_defaults_match_design():
    cfg = PrepConfig()
    assert cfg.camera_gap_factor == 1.5
    assert cfg.pos_std_max_m == 0.1 and cfg.heading_std_max_deg == 0.5


def test_repo_config_loads():
    cfg = PrepConfig.from_yaml(REPO / "configs" / "prep.yaml")
    assert cfg == PrepConfig()


def test_partial_yaml_overrides_only_given_keys(tmp_path):
    p = tmp_path / "prep.yaml"
    p.write_text("pos_std_max_m: 0.3\n")
    cfg = PrepConfig.from_yaml(p)
    assert cfg.pos_std_max_m == 0.3 and cfg.heading_std_max_deg == PrepConfig().heading_std_max_deg


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "prep.yaml"
    p.write_text("crf: 17\n")
    with pytest.raises(ValueError, match="crf"):
        PrepConfig.from_yaml(p)


def test_thresholds_dict_is_serialisable():
    t = PrepConfig().thresholds()
    assert set(t) == {
        "camera_gap_factor",
        "pos_std_max_m",
        "heading_std_max_deg",
        "speed_diff_max_mps",
        "speed_mismatch_min_s",
    }
