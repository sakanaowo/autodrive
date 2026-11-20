"""UI server settings (configs/ui.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_PATH_KEYS = ("processed_dir", "coc_dir", "cut_in_dir", "vault_dir")


@dataclass(frozen=True)
class UiConfig:
    processed_dir: Path = Path("../data/processed")
    coc_dir: Path = Path("../data/coc")
    cut_in_dir: Path = Path("outputs/cut_in")
    vault_dir: Path = Path("../vault")
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_yaml(cls, path: str | Path) -> "UiConfig":
        """Relative paths resolve against the repo root, i.e. the parent of the configs/ folder."""
        path = Path(path).resolve()
        raw = yaml.safe_load(path.read_text()) or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown ui config keys: {sorted(unknown)}")
        host = str(raw.get("host", cls.host))
        if host not in LOOPBACK:
            raise ValueError(f"host must be loopback (127.0.0.1, localhost, ::1), got {host!r}")
        root = path.parent.parent
        for k in _PATH_KEYS:
            p = Path(raw.get(k, getattr(cls, k)))
            raw[k] = p if p.is_absolute() else (root / p).resolve()
        return cls(**raw)
