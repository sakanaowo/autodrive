"""Collate phase 1 / phase 2 samples (tagdrive.train.export, tagdrive.train.phase2) into a Qwen3-VL training batch.

Per batch: rebuild the messages for the chosen cameras, read the JPGs, apply the model's chat template, run the
processor (it resizes images to min/max_pixels), put the trajectory tokens into the placeholders (as alpamayo2
`fuse_traj_tokens`), and set labels to -100 everywhere except what the assistant writes: the future trajectory
(128 tokens plus the <|traj_future_start|> / <|traj_future_end|> markers, alpamayo2 `traj_mask`) and, for a phase 2
sample, the CoC sentence from <|cot_start|> to <|cot_end|> (paper Eq. 9: loss on reasoning and trajectory).

The text tokenizer is the VLM's own plus alpamayo2's tokens (`build_alpamayo2_super_tokenizer`): <i0>..<i3999> and
the <|...|> markers. The model must `resize_token_embeddings(len(collator.tokenizer))` before training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .conversation import build_messages
from .export import read_samples, record_image_paths, resolve

TRAJ_ARRAY_KEYS = ("ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot")


def build_tokenizer(vlm_path: str, history_vocab_size: int, future_vocab_size: int):
    from alpamayo2_super.config import build_alpamayo2_super_tokenizer

    return build_alpamayo2_super_tokenizer(vlm_path, history_vocab_size, future_vocab_size)


def traj_ids(tokenizer, history_vocab_size: int) -> dict[str, int]:
    """Ids of the trajectory markers and of the first past / future bin token (same keys as alpamayo2)."""
    from alpamayo2_super.models.utils import SPECIAL_TOKENS

    ids = {key: tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS[name]) for key, name in [
        ("history_pad", "traj_history"), ("future_pad", "traj_future"),
        ("history_start", "traj_history_start"), ("history_end", "traj_history_end"),
        ("future_start", "traj_future_start"), ("future_end", "traj_future_end")]}
    ids["history_id0"] = tokenizer.convert_tokens_to_ids("<i0>")
    ids["future_id0"] = tokenizer.convert_tokens_to_ids(f"<i{history_vocab_size}>")
    unk = tokenizer.unk_token_id
    if any(v is None or (unk is not None and v == unk) for v in ids.values()):
        raise ValueError(f"tokenizer lacks trajectory tokens: {ids}")
    return ids


def cot_ids(tokenizer) -> dict[str, int]:
    """Ids of <|cot_start|> / <|cot_end|> (alpamayo2 SPECIAL_TOKENS) that frame a phase 2 CoC sentence."""
    from alpamayo2_super.models.utils import SPECIAL_TOKENS

    ids = {k: tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS[k]) for k in ("cot_start", "cot_end")}
    unk = tokenizer.unk_token_id
    if any(v is None or (unk is not None and v == unk) for v in ids.values()):
        raise ValueError(f"tokenizer lacks CoC tokens: {ids}")
    return ids


class Phase1Collator:
    """`collator(records)` -> dict of tensors: the processor outputs (input_ids, attention_mask, pixel_values,
    image_grid_thw) with trajectory tokens filled in, `labels`, and the trajectory arrays (B, ...) for the
    action-expert stage."""

    def __init__(self, dataset_dir: str | Path, processor, cameras: list[str] | None = None,
                 image_roots: dict[str, str | Path] | None = None):
        self.dir = Path(dataset_dir)
        self.meta, self.records = read_samples(self.dir)
        tok_cfg = self.meta["traj_tokenizer"]
        self.hist_vocab = tok_cfg["history_vocab_size"]
        self.fut_vocab = tok_cfg["future_vocab_size"]
        self.num_hist = tok_cfg["tokens_per_history_traj"]
        self.num_fut = tok_cfg["tokens_per_future_traj"]
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.ids = traj_ids(self.tokenizer, self.hist_vocab)
        self.cot_ids = cot_ids(self.tokenizer)
        self.cameras = cameras
        roots = {cid: resolve(self.dir, c["source_dir"]) for cid, c in self.meta["clips"].items()}
        roots.update({k: Path(v) for k, v in (image_roots or {}).items()})
        self.image_roots = roots

    @classmethod
    def from_pretrained(cls, dataset_dir: str | Path, vlm_path: str, cameras: list[str] | None = None,
                        image_roots: dict[str, str | Path] | None = None, min_pixels: int = 163840,
                        max_pixels: int = 196608) -> "Phase1Collator":
        """Processor of `vlm_path` (HF id or folder) with alpamayo2's tokens; pixel limits of Alpamayo 2."""
        from transformers import AutoProcessor

        meta, _ = read_samples(dataset_dir)
        cfg = meta["traj_tokenizer"]
        processor = AutoProcessor.from_pretrained(vlm_path, min_pixels=min_pixels, max_pixels=max_pixels)
        processor.tokenizer = build_tokenizer(vlm_path, cfg["history_vocab_size"], cfg["future_vocab_size"])
        return cls(dataset_dir, processor, cameras, image_roots)

    def messages(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        """Training messages of a record for this collator's cameras, image items as absolute paths."""
        cams = self.cameras or record["cameras"]
        missing = [c for c in cams if c not in record["images"]]
        if missing:
            raise KeyError(f"{record['id']} has no images for {missing}")
        root = self.image_roots[record["clip_id"]]
        paths = record_image_paths(self.dir, self.meta, record, cams, root)
        images = {cam: [str(path) for path in frames] for cam, frames in paths.items()}
        return build_messages(images, self.num_hist, self.num_fut, cams, cot=record.get("cot"))

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from PIL import Image

        texts, images = [], []
        for r in records:
            msgs = self.messages(r)
            texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
            images += [Image.open(item["image"]).convert("RGB") for m in msgs for item in m["content"]
                       if item["type"] == "image"]
        batch = dict(self.processor(text=texts, images=images, padding=True, return_tensors="pt"))

        hist = torch.tensor([r["history_tokens"] for r in records]) + self.ids["history_id0"]
        fut = torch.tensor([r["future_tokens"] for r in records]) + self.ids["future_id0"]
        batch["input_ids"] = self._fill(batch["input_ids"], hist, self.ids["history_pad"])
        batch["input_ids"] = self._fill(batch["input_ids"], fut, self.ids["future_pad"])
        batch["labels"] = self.labels(batch["input_ids"])

        arrays = [np.load(self.dir / r["arrays"]) for r in records]
        for k in TRAJ_ARRAY_KEYS:
            batch[k] = torch.as_tensor(np.stack([a[k] for a in arrays]), dtype=torch.float32)
        batch["sample_ids"] = [r["id"] for r in records]
        return batch

    def labels(self, input_ids):
        import torch

        from alpamayo2_super.models.utils import IGNORE_INDEX

        f0 = self.ids["future_id0"]
        keep = ((input_ids >= f0) & (input_ids < f0 + self.fut_vocab)) | \
            (input_ids == self.ids["future_start"]) | (input_ids == self.ids["future_end"])
        # CoC sentence: every token from <|cot_start|> to <|cot_end|>, both included (phase 2 only)
        is_start = (input_ids == self.cot_ids["cot_start"]).long()
        is_end = (input_ids == self.cot_ids["cot_end"]).long()
        in_cot = is_start.cumsum(1) > (is_end.cumsum(1) - is_end)
        return torch.where(keep | in_cot, input_ids, torch.full_like(input_ids, IGNORE_INDEX))

    @staticmethod
    def _fill(input_ids, new_ids, pad_id):
        from alpamayo2_super.models.utils import replace_pad_token

        return replace_pad_token(input_ids, new_ids, pad_id)
