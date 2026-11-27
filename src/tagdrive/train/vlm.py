"""Qwen3-VL as the phase 1 VLM: 4-bit weights, the trajectory tokens as extra trainable rows, LoRA, loss.

New token ids start at the base tokenizer's length, below the model's padded table size. `TokenRows` therefore
treats every id from that point on as new: the old table stays frozen and untouched, and the new rows are a
separate float32 parameter, so neither the embedding nor `lm_head` is ever copied in full.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

IGNORE_INDEX = -100
MODEL_INPUTS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
ROWS_FILE = "token_rows.pt"


class TokenRows(nn.Module):
    """Embedding or output head whose ids >= `first_new` come from the trainable `new` rows."""

    def __init__(self, base: nn.Module, first_new: int, vocab_size: int):
        super().__init__()
        if type(base) not in (nn.Embedding, nn.Linear):
            raise TypeError(f"expected a bf16 Embedding or Linear, got {type(base).__name__}")
        self.base = base
        self.first_new = first_new
        self.is_head = isinstance(base, nn.Linear)
        mean = base.weight[:first_new].mean(0, dtype=torch.float32)
        self.new = nn.Parameter(mean.repeat(vocab_size - first_new, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        old = self.base.weight[:self.first_new]
        new = self.new.to(old.dtype)
        if self.is_head:
            return torch.cat([F.linear(x, old), F.linear(x, new)], dim=-1)
        is_new = x >= self.first_new
        out = F.embedding(x.clamp(max=self.first_new - 1), old)
        return torch.where(is_new[..., None], F.embedding((x - self.first_new).clamp(min=0), new), out)


def load_vlm(model_id: str, first_new: int, vocab_size: int, lora_r: int = 16, lora_alpha: int = 32,
             adapter_dir: str | Path | None = None, trainable: bool = True):
    """Qwen3-VL in 4-bit NF4 with `TokenRows` and LoRA on the language layers (not the vision encoder).

    `adapter_dir` loads a saved stage 1 adapter. Returns the peft model and its trainable parameters as
    optimizer groups `{"lora": [...], "rows": [...]}`.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    with torch.no_grad():
        model.set_input_embeddings(TokenRows(model.get_input_embeddings(), first_new, vocab_size))
        model.lm_head = TokenRows(model.lm_head, first_new, vocab_size)

    if adapter_dir is None:
        peft_model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                                                      target_modules=LORA_TARGETS))
    else:
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=trainable)
        rows = torch.load(Path(adapter_dir) / ROWS_FILE, map_location=model.device)
        with torch.no_grad():
            model.get_input_embeddings().new.copy_(rows["embed"])
            model.lm_head.new.copy_(rows["head"])

    rows = [model.get_input_embeddings().new, model.lm_head.new]
    for p in rows:
        p.requires_grad_(trainable)
    lora = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    if trainable:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.eval()
    return peft_model, {"lora": lora, "rows": rows if trainable else []}


def save_adapter(peft_model, out_dir: str | Path) -> None:
    """LoRA weights (peft format) plus the new token rows; never the base model."""
    out = Path(out_dir)
    peft_model.save_pretrained(str(out))
    model = peft_model.get_base_model()
    torch.save({"embed": model.get_input_embeddings().new.detach().cpu(),
                "head": model.lm_head.new.detach().cpu()}, out / ROWS_FILE)


def to_device(batch: dict) -> dict:
    out = {k: v.to(0) if torch.is_tensor(v) else v for k, v in batch.items()}
    out["pixel_values"] = out["pixel_values"].to(torch.bfloat16)
    return out


def trajectory_loss(peft_model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token cross entropy and accuracy over labelled positions; `lm_head` sees only those states.

    Matches alpamayo2 `compute_next_token_loss` (no logit cap in the Alpamayo2-Super config).
    """
    model = peft_model.get_base_model()
    out = model.model(**{k: batch[k] for k in MODEL_INPUTS if k in batch}, use_cache=False)
    hidden = out.last_hidden_state[:, :-1]
    targets = batch["labels"][:, 1:]
    mask = targets != IGNORE_INDEX
    logits = model.lm_head(hidden[mask]).float()
    acc = (logits.argmax(-1) == targets[mask]).float().mean()
    return F.cross_entropy(logits, targets[mask]), acc


def phase2_loss(peft_model, batch: dict, ids: dict[str, int], future_vocab: int) -> dict[str, torch.Tensor]:
    """Phase 2 loss as alpamayo2 `forward`: next-token cross entropy over the trajectory targets (128 future bins
    + start/end) plus, as a separate mean, over the other labelled targets (the CoC sentence and its markers).
    Returns `loss` (their sum) and each part with its accuracy."""
    model = peft_model.get_base_model()
    out = model.model(**{k: batch[k] for k in MODEL_INPUTS if k in batch}, use_cache=False)
    hidden = out.last_hidden_state[:, :-1]
    targets = batch["labels"][:, 1:]
    mask = targets != IGNORE_INDEX
    logits = model.lm_head(hidden[mask]).float()
    tgt = targets[mask]
    f0 = ids["future_id0"]
    is_traj = ((tgt >= f0) & (tgt < f0 + future_vocab)) | (tgt == ids["future_start"]) | (tgt == ids["future_end"])
    result = {}
    for name, part in (("traj", is_traj), ("cot", ~is_traj)):
        if part.any():
            result[f"{name}_loss"] = F.cross_entropy(logits[part], tgt[part])
            result[f"{name}_acc"] = (logits[part].argmax(-1) == tgt[part]).float().mean()
        else:
            result[f"{name}_loss"] = result[f"{name}_acc"] = logits.new_zeros(())
    result["loss"] = result["traj_loss"] + result["cot_loss"]
    return result
