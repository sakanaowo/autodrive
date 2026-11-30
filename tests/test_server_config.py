from pathlib import Path

import pytest

from tagdrive.server.config import UiConfig

REPO = Path(__file__).resolve().parents[1]


def test_repo_config_points_at_workspace_data():
    cfg = UiConfig.from_yaml(REPO / "configs" / "ui.yaml")
    assert cfg.processed_dir == (REPO / ".." / "data" / "processed").resolve()
    assert cfg.coc_dir == (REPO / ".." / "data" / "coc").resolve()
    # tracker outputs live in the main checkout (backend), also when the UI runs from a worktree
    assert cfg.cut_in_dir == (REPO / ".." / "tagdrive" / "outputs" / "cut_in").resolve()
    assert cfg.vault_dir == (REPO / ".." / "vault").resolve()
    assert cfg.host == "127.0.0.1"


def test_relative_paths_resolve_against_repo_root(tmp_path):
    (tmp_path / "configs").mkdir()
    p = tmp_path / "configs" / "ui.yaml"
    p.write_text("processed_dir: data/processed\nvault_dir: /abs/vault\n")
    cfg = UiConfig.from_yaml(p)
    assert cfg.processed_dir == tmp_path / "data" / "processed"
    assert cfg.vault_dir == Path("/abs/vault")


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])
def test_non_loopback_host_rejected(tmp_path, host):
    p = tmp_path / "ui.yaml"
    p.write_text(f"host: {host}\n")
    with pytest.raises(ValueError, match="127.0.0.1"):
        UiConfig.from_yaml(p)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_accepted(tmp_path, host):
    p = tmp_path / "ui.yaml"
    p.write_text(f"host: '{host}'\n")
    assert UiConfig.from_yaml(p).host == host


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "ui.yaml"
    p.write_text("openai_key: x\n")
    with pytest.raises(ValueError, match="openai_key"):
        UiConfig.from_yaml(p)
