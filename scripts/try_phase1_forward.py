"""Smoke-test one phase 1 batch through Qwen3-VL-8B (4-bit): forward to the trajectory loss, then backward.

Not training. Everything is frozen except the input embedding table, so the check is that gradients reach the
rows of the new trajectory tokens. The loss matches alpamayo2 `compute_next_token_loss` (no logit cap in the
Alpamayo2-Super config), but `lm_head` only runs at labelled positions: full logits are seq x ~156k values.

Usage: python scripts/try_phase1_forward.py [--sample 0] [--cameras CAM_P_F ...] [--max-pixels 196608]
"""

from __future__ import annotations

import argparse
import time

import torch

from tagdrive.train.collate import Phase1Collator

IGNORE_INDEX = -100
MODEL_INPUTS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")


def gib(n_bytes: int) -> str:
    return f"{n_bytes / 2**30:.2f} GiB"


def peak() -> str:
    return gib(torch.cuda.max_memory_allocated())


def load_model(model_id: str, vocab_size: int):
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0})
    print(f"weights loaded, allocated {gib(torch.cuda.memory_allocated())}")
    add_tokens(model, vocab_size)
    model.config.use_cache = False

    for p in model.parameters():
        p.requires_grad_(False)
    model.get_input_embeddings().weight.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


@torch.no_grad()
def add_tokens(model, vocab_size: int) -> None:
    """Grow embeddings and `lm_head` to `vocab_size`; new rows start at the mean of the old ones.

    HF's default mean resizing copies the whole table to float32 for a covariance and runs out of 12 GB.
    """
    old = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(vocab_size, mean_resizing=False)
    for weight in (model.get_input_embeddings().weight, model.get_output_embeddings().weight):
        weight[old:] = weight[:old].mean(0, dtype=torch.float32).to(weight.dtype)


def trajectory_loss(model, batch: dict) -> tuple[torch.Tensor, int]:
    """Next-token cross entropy over labelled positions; `lm_head` sees only those hidden states."""
    out = model.model(**{k: batch[k] for k in MODEL_INPUTS if k in batch}, use_cache=False)
    hidden = out.last_hidden_state[:, :-1]
    targets = batch["labels"][:, 1:]
    mask = targets != IGNORE_INDEX
    logits = model.lm_head(hidden[mask]).float()
    return torch.nn.functional.cross_entropy(logits, targets[mask]), int(mask.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="../data/samples/phase1")
    ap.add_argument("--processor", default="../data/hf/Qwen3-VL-8B-Instruct", help="local tokenizer/processor")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="weights (HF id or folder)")
    ap.add_argument("--sample", type=int, default=0, help="record index in samples.jsonl")
    ap.add_argument("--cameras", nargs="+", help="default: all cameras of the sample")
    ap.add_argument("--max-pixels", type=int, default=196608)
    args = ap.parse_args()

    collator = Phase1Collator.from_pretrained(args.dataset, args.processor, args.cameras,
                                              max_pixels=args.max_pixels)
    tok, ids = collator.tokenizer, collator.ids
    record = collator.records[args.sample]
    batch = collator([record])
    n_img = int((batch["input_ids"] == collator.processor.image_token_id).sum())
    print(f"sample {record['id']}: seq {batch['input_ids'].shape[1]}, image tokens {n_img}, "
          f"labels {int((batch['labels'] != IGNORE_INDEX).sum())}, cameras {collator.cameras or record['cameras']}")
    print(f"tokenizer {len(tok)}, <i0> = {ids['history_id0']}, future <i{collator.hist_vocab}> = {ids['future_id0']}")

    start = time.time()
    model = load_model(args.model, len(tok))
    print(f"model loaded in {time.time() - start:.0f} s, peak {peak()}")

    batch = {k: v.to(0) if torch.is_tensor(v) else v for k, v in batch.items()}
    batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    start = time.time()
    loss, n_labels = trajectory_loss(model, batch)
    torch.cuda.synchronize()
    t_fwd, p_fwd = time.time() - start, peak()

    start = time.time()
    loss.backward()
    torch.cuda.synchronize()
    t_bwd, p_bwd = time.time() - start, peak()

    print(f"loss {loss.item():.3f} over {n_labels} labels (ln vocab = {torch.log(torch.tensor(len(tok))).item():.2f})")
    print(f"forward {t_fwd:.1f} s, peak {p_fwd}; backward {t_bwd:.1f} s, peak {p_bwd}")

    grad = model.get_input_embeddings().weight.grad
    row_sq = torch.linalg.vector_norm(grad, dim=1, dtype=torch.float32) ** 2
    used = batch["input_ids"].unique()
    traj = used[used >= ids["history_id0"]]
    unused = torch.ones(len(tok), dtype=torch.bool, device=grad.device)
    unused[used] = False
    print(f"grad norm: trajectory rows used {row_sq[traj].sum().sqrt():.3e} ({len(traj)} rows), "
          f"other rows used {row_sq[used[used < ids['history_id0']]].sum().sqrt():.3e}, "
          f"unused rows {row_sq[unused].sum().sqrt():.3e}")


if __name__ == "__main__":
    main()
