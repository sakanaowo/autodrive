"""CoC pipeline settings (configs/coc.yaml): model, reasoning, labeling window, prices."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens. Reasoning tokens are billed as output tokens."""

    input: float
    output: float
    cached_input: float | None = None  # None: unknown, bill cached tokens at the input price

    def cost(self, input_tokens: int, cached_input_tokens: int, output_tokens: int) -> float:
        cached_price = self.input if self.cached_input is None else self.cached_input
        fresh = input_tokens - cached_input_tokens
        return (fresh * self.input + cached_input_tokens * cached_price + output_tokens * self.output) / 1e6


DEFAULT_PRICES = {"gpt-6.1-terra": Price(input=1.0, output=5.0)}


@dataclass(frozen=True)
class CocConfig:
    model: str = "gpt-6.1-terra"
    reasoning_effort: str = "medium"
    max_output_tokens: int = 25_000  # includes reasoning tokens
    image_detail: str = "high"
    max_retries: int = 5  # openai SDK retries 408/409/429/5xx and connection errors
    timeout_s: float = 600.0
    camera: str = "CAM_P_F"
    # labeling window of the autolabeler (config/data_loader/default.yaml): 2 s history, 6 s future, 2 Hz
    history_s: float = 2.0
    future_s: float = 6.0
    step_s: float = 0.5
    # the repo does not put lateral meta-actions in the prompt (MetaActionLoader); True feeds them anyway
    feed_lateral_meta_action: bool = False
    # keyframes starting < this after a group's first keyframe are merged (repo keeps all; user 2026-11-19)
    merge_keyframes_s: float = 0.5
    # False: the repo prompt (one sentence). True: structured CoC sample of the paper (decision, components, trace)
    structured: bool = False
    prices: dict[str, Price] = field(default_factory=lambda: dict(DEFAULT_PRICES))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CocConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown coc config keys: {sorted(unknown)}")
        if "prices" in raw:
            raw["prices"] = {m: Price(**p) for m, p in (raw["prices"] or {}).items()}
        return cls(**raw)

    def rel_s(self) -> np.ndarray:
        """Frame offsets from the keyframe: -2.0, -1.5, ..., +5.5 (16 frames)."""
        n_hist = int(round(self.history_s / self.step_s))
        n_fut = int(round(self.future_s / self.step_s))
        return np.arange(-n_hist, n_fut) * self.step_s

    def price(self) -> Price | None:
        return self.prices.get(self.model)
