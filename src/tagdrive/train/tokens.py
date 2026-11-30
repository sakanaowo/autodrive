"""Trajectory tokens as in alpamayo2: past = 45 tokens (15 xyz steps), future = 128 tokens (64 x accel, curvature).

The tokenizer settings come from the `hist_traj_tokenizer_cfg` / `future_traj_tokenizer_cfg` of an Alpamayo 2
checkpoint `config.json` (data/hf/Alpamayo2-Super/config.json). Tokens here are bin indices (past 0..999,
future 0..2999), independent of any text model: the collate adds the vocabulary offsets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "data" / "hf" / "Alpamayo2-Super" / "config.json"
CONFIG_KEYS = ("hist_traj_tokenizer_cfg", "future_traj_tokenizer_cfg", "history_vocab_size", "future_vocab_size",
               "tokens_per_history_traj", "tokens_per_future_traj")


def _t(a) -> Any:
    import torch

    return torch.as_tensor(np.asarray(a), dtype=torch.float32)[None]


@dataclass
class TrajTokenizer:
    """Past and future trajectory tokenizers of one checkpoint config. `settings` is what gets written next to
    the samples so tokens can be decoded later."""

    settings: dict[str, Any]

    def __post_init__(self):
        from hydra.utils import instantiate

        self.history = instantiate(self.settings["hist_traj_tokenizer_cfg"], load_weights=False)
        self.future = instantiate(self.settings["future_traj_tokenizer_cfg"], load_weights=False)

    @classmethod
    def from_config(cls, path: str | Path = DEFAULT_CONFIG) -> "TrajTokenizer":
        cfg = json.loads(Path(path).read_text())
        missing = [k for k in CONFIG_KEYS if k not in cfg]
        if missing:
            raise KeyError(f"{path} has no {missing}")
        return cls({k: cfg[k] for k in CONFIG_KEYS})

    @property
    def num_history_tokens(self) -> int:
        return self.settings["tokens_per_history_traj"]

    @property
    def num_future_tokens(self) -> int:
        return self.settings["tokens_per_future_traj"]

    def encode_history(self, hist_xyz, hist_rot) -> np.ndarray:
        """(45,) int bins, as alpamayo2 `tokenize_history_trajectory` (without the vocabulary offset)."""
        xyz, rot = _t(hist_xyz), _t(hist_rot)
        out = self.history.encode(hist_xyz=xyz[:, :1], hist_rot=rot[:, :1], fut_xyz=xyz, fut_rot=rot)
        return self._check(out, self.num_history_tokens, self.history.vocab_size)

    def encode_future(self, hist_xyz, hist_rot, fut_xyz, fut_rot) -> np.ndarray:
        """(128,) int bins, as alpamayo2 `tokenize_future_trajectory` (without the vocabulary offset)."""
        out = self.future.encode(hist_xyz=_t(hist_xyz), hist_rot=_t(hist_rot), fut_xyz=_t(fut_xyz), fut_rot=_t(fut_rot))
        return self._check(out, self.num_future_tokens, self.future.vocab_size)

    def decode_history(self, tokens) -> np.ndarray:
        """(16, 3) past xyz, the last point at the origin."""
        import torch

        zero = torch.zeros(1, 1, 3)
        xyz, _, _ = self.history.decode(zero, torch.eye(3)[None, None], torch.as_tensor(np.asarray(tokens))[None])
        return xyz[0].numpy()

    def decode_future(self, hist_xyz, hist_rot, tokens) -> tuple[np.ndarray, np.ndarray]:
        """(64, 3) future xyz and (64, 3, 3) rotations from the future tokens and the real past."""
        import torch

        xyz, rot, _ = self.future.decode(_t(hist_xyz), _t(hist_rot), torch.as_tensor(np.asarray(tokens))[None])
        return xyz[0].numpy(), rot[0].numpy()

    def future_actions(self, hist_xyz, hist_rot, fut_xyz, fut_rot) -> np.ndarray:
        """(64, 2) acceleration (m/s²) and curvature (1/m) of the real future in the tokenizer's own action space:
        what the 128 tokens encode and what the action expert learns (alpamayo2 `traj_to_action`)."""
        norm = self.future.action_space.traj_to_action(_t(hist_xyz), _t(hist_rot), _t(fut_xyz), _t(fut_rot))
        return self._physical(norm[0].cpu().numpy())

    def actions_from_tokens(self, tokens) -> np.ndarray:
        """(64, 2) acceleration and curvature from the future bins: undo the binning, then the mean / std."""
        f = self.future
        lo, hi = np.asarray(f.dims_min, dtype=float), np.asarray(f.dims_max, dtype=float)
        return self._physical(np.asarray(tokens, dtype=float).reshape(-1, 2) / (f.num_bins - 1) * (hi - lo) + lo)

    def _physical(self, norm: np.ndarray) -> np.ndarray:
        s = self.future.action_space
        std = np.array([float(s.accel_std), float(s.curvature_std)])
        mean = np.array([float(s.accel_mean), float(s.curvature_mean)])
        return norm * std + mean

    @staticmethod
    def _check(out, n: int, vocab: int) -> np.ndarray:
        tokens = out[0].cpu().numpy().astype(np.int64)
        if tokens.shape != (n,) or tokens.min() < 0 or tokens.max() >= vocab:
            raise ValueError(f"expected {n} tokens in [0, {vocab}), got shape {tokens.shape}")
        return tokens

    @staticmethod
    def saturated(tokens, vocab: int) -> int:
        """How many tokens sit on the first or last bin, i.e. were clamped (value outside the tokenizer range)."""
        tokens = np.asarray(tokens)
        return int(((tokens == 0) | (tokens == vocab - 1)).sum())
