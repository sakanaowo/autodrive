from pathlib import Path

import numpy as np
import pytest

from tagdrive.coc.config import CocConfig, Price

REPO = Path(__file__).resolve().parents[1]


def test_defaults_match_design():
    cfg = CocConfig()
    assert cfg.model == "gpt-6.1-terra"
    assert cfg.reasoning_effort == "medium"
    assert cfg.max_output_tokens == 25_000
    assert cfg.image_detail == "high"
    assert cfg.camera == "CAM_P_F"
    assert (cfg.history_s, cfg.future_s, cfg.step_s) == (2.0, 6.0, 0.5)


def test_rel_times_are_the_16_repo_offsets():
    rel = CocConfig().rel_s()
    assert len(rel) == 16
    np.testing.assert_allclose(rel[[0, 3, 4, -1]], [-2.0, -0.5, 0.0, 5.5])


def test_repo_config_loads_and_prices_default_model():
    cfg = CocConfig.from_yaml(REPO / "configs" / "coc.yaml")
    assert cfg.model == CocConfig().model
    assert cfg.price() == Price(input=1.0, output=5.0, cached_input=None)


def test_price_cost_uses_input_price_for_cache_when_unknown():
    p = Price(input=1.0, output=5.0)
    # 1M fresh input + 1M cached input + 1M output (reasoning tokens are billed as output)
    assert p.cost(input_tokens=2_000_000, cached_input_tokens=1_000_000, output_tokens=1_000_000) == pytest.approx(7.0)
    p2 = Price(input=1.0, output=5.0, cached_input=0.1)
    assert p2.cost(2_000_000, 1_000_000, 1_000_000) == pytest.approx(6.1)


def test_price_unknown_model_is_none():
    assert CocConfig(model="some-new-model").price() is None


def test_partial_yaml_overrides_only_given_keys(tmp_path):
    p = tmp_path / "coc.yaml"
    p.write_text("reasoning_effort: high\n")
    cfg = CocConfig.from_yaml(p)
    assert cfg.reasoning_effort == "high" and cfg.model == CocConfig().model


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "coc.yaml"
    p.write_text("temperature: 0\n")
    with pytest.raises(ValueError, match="temperature"):
        CocConfig.from_yaml(p)


def test_prices_in_yaml_become_price_objects(tmp_path):
    p = tmp_path / "coc.yaml"
    p.write_text("model: m\nprices:\n  m: {input: 2.0, output: 8.0, cached_input: 0.5}\n")
    assert CocConfig.from_yaml(p).price() == Price(2.0, 8.0, 0.5)
