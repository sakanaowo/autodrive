"""Phase 1 action expert: a small Qwen3-VL text model that denoises 64 x (accel, curvature) by flow matching,
attending to the frozen VLM's KV cache. Mirrors alpamayo2 `ExpertModel` and its sampling, for transformers 5.x.

The expert reads the VLM cache layer by layer, so it keeps the VLM's layer count, KV heads and head size; only its
width (hidden size, MLP size, query heads) shrinks. Action space, flow matching and the action input projection
come from the Alpamayo2-Super config. The network runs in bfloat16 like the VLM cache it reads (as alpamayo2);
actions, trajectories and the loss stay float32.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .vlm import MODEL_INPUTS

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "data/hf/Alpamayo2-Super/config.json"


def expert_settings(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Action space, diffusion and projection configs of the Alpamayo2-Super expert."""
    cfg = json.loads(Path(path).read_text())["expert_config"]
    return {k: cfg[k] for k in ("action_space_cfg", "diffusion_cfg", "action_in_proj_cfg")}


class ActionExpert(nn.Module):
    def __init__(self, vlm_text_config, settings: dict[str, Any], hidden_size: int = 512,
                 intermediate_size: int = 1024, num_attention_heads: int = 8):
        super().__init__()
        from hydra.utils import instantiate
        from transformers import AutoModel

        llm = copy.deepcopy(vlm_text_config)
        llm.hidden_size, llm.intermediate_size = hidden_size, intermediate_size
        llm.num_attention_heads = num_attention_heads
        llm._attn_implementation = "sdpa"
        self.expert = AutoModel.from_config(llm, dtype=torch.bfloat16)
        del self.expert.embed_tokens

        self.settings = settings
        self.width = {"hidden_size": hidden_size, "intermediate_size": intermediate_size,
                      "num_attention_heads": num_attention_heads}
        self.action_space = instantiate(settings["action_space_cfg"])
        dims = self.action_space.get_action_space_dims()
        self.diffusion = instantiate(settings["diffusion_cfg"], x_dims=dims)
        self.action_in_proj = instantiate(settings["action_in_proj_cfg"], in_dims=dims,
                                          out_dim=hidden_size).to(torch.bfloat16)
        self.action_out_proj = nn.Linear(hidden_size, dims[-1], dtype=torch.bfloat16)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, prefix: "Prefix") -> torch.Tensor:
        """Predicted flow (B, 64, 2) at noisy actions `x` and times `t`; leaves the cache as it was."""
        embeds = self.action_in_proj(x.to(torch.bfloat16), t.to(torch.bfloat16))
        b, n = embeds.shape[:2]
        positions = torch.arange(n, device=embeds.device).view(1, 1, -1).expand(3, b, -1)
        positions = positions + (prefix.rope_deltas + prefix.length).to(embeds.device)

        # bidirectional over the cache and the 64 action tokens (alpamayo2 expert_non_causal_attention)

        mask = torch.ones(b, 1, n, prefix.length + n, dtype=torch.bool, device=embeds.device)
        try:
            out = self.expert(inputs_embeds=embeds, position_ids=positions, past_key_values=prefix.cache,
                              attention_mask=mask, use_cache=True)
        finally:
            prefix.rewind()
        pred = self.action_out_proj(out.last_hidden_state).float()
        return pred.view(b, *self.action_space.get_action_space_dims())

    def loss(self, batch: dict, prefix: "Prefix") -> torch.Tensor:
        """Flow matching loss on the sample's real future, as alpamayo2 `ExpertModel.forward`."""
        action = self.action_space.traj_to_action(
            traj_history_xyz=batch["ego_history_xyz"], traj_history_rot=batch["ego_history_rot"],
            traj_future_xyz=batch["ego_future_xyz"], traj_future_rot=batch["ego_future_rot"])
        data = self.diffusion.construct_training_data(action.reshape(-1, *self.action_space.get_action_space_dims()))
        pred = self.velocity(data["noisy_x"], data["timesteps"], prefix)
        return self.diffusion.compute_loss_from_pred(data, pred)

    @torch.no_grad()
    def sample(self, batch: dict, prefix: "Prefix", steps: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        """Future xyz (B, 64, 3) and rotations from noise, by Euler integration of the flow."""
        b = batch["ego_history_xyz"].shape[0]
        action = self.diffusion.sample(batch_size=b, device=batch["ego_history_xyz"].device, inference_step=steps,
                                       step_fn=lambda x, t: self.velocity(x, t, prefix))
        return self.action_space.action_to_traj(action, batch["ego_history_xyz"], batch["ego_history_rot"])

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "expert.pt")
        (out / "expert.json").write_text(json.dumps({"width": self.width, "settings": self.settings}, indent=2))

    @classmethod
    def load(cls, out_dir: str | Path, vlm_text_config) -> "ActionExpert":
        out = Path(out_dir)
        meta = json.loads((out / "expert.json").read_text())
        expert = cls(vlm_text_config, meta["settings"], **meta["width"])
        state = torch.load(out / "expert.pt", map_location="cpu")
        expert.load_state_dict(state)
        return expert


class Prefix:
    """The frozen VLM's KV cache over the sequence up to and including <|traj_future_start|>.

    This is where alpamayo2 inference hands over to the expert, so the expert never sees the future tokens.
    With `inclusive=False` the cache stops just before `stop_id` (phase 2: before <|cot_start|>, where the
    assistant's answer begins).
    """

    def __init__(self, peft_model, batch: dict, stop_id: int, inclusive: bool = True):
        ids = batch["input_ids"]
        starts = (ids == stop_id).int().argmax(dim=1)
        if not (ids[torch.arange(len(ids)), starts] == stop_id).all() or (starts != starts[0]).any():
            raise ValueError(f"every row needs token {stop_id} at the same position")
        self.length = int(starts[0]) + int(inclusive)
        inputs = {k: batch[k] for k in MODEL_INPUTS if k in batch}
        for k in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if k in inputs:
                inputs[k] = inputs[k][:, :self.length]

        vlm = peft_model.get_base_model()
        with torch.no_grad():
            out = vlm.model(**inputs, use_cache=True)
            self.last_hidden = out.last_hidden_state[:, -1]
        self.cache = out.past_key_values
        self.rope_deltas = vlm.model.rope_deltas
        self._kv = [(layer.keys, layer.values) for layer in self.cache.layers]

    def rewind(self) -> None:
        """Put back the prefix tensors themselves: a cropped view would keep the appended tokens' graph alive."""
        for layer, (k, v) in zip(self.cache.layers, self._kv):
            layer.keys, layer.values = k, v


@torch.no_grad()
def greedy_future_tokens(peft_model, prefix: Prefix, future_id0: int, vocab: int, n: int) -> torch.Tensor:
    """(B, n) future bins the VLM writes after <|traj_future_start|>, each the argmax over the future bins.
    Leaves the cache as it was."""
    vlm = peft_model.get_base_model()
    hidden, bins = prefix.last_hidden, []
    try:
        for _ in range(n):
            bins.append(vlm.lm_head(hidden)[:, future_id0:future_id0 + vocab].argmax(-1))
            out = vlm.model(input_ids=(bins[-1] + future_id0)[:, None], past_key_values=prefix.cache, use_cache=True)
            hidden = out.last_hidden_state[:, -1]
    finally:
        prefix.rewind()
    return torch.stack(bins, dim=1)


@torch.no_grad()
def generate_answer(peft_model, batch: dict, ids: dict[str, int], cot_start: int, future_vocab: int,
                    num_future: int, max_text: int = 64) -> dict:
    """What the VLM writes as the assistant (one sample, greedy), as alpamayo2 inference: free text from
    <|cot_start|> on until it writes <|traj_future_start|> (or `max_text` tokens), then `num_future` bins, each the
    argmax over the future bins. Returns the text token ids (from <|cot_start|>), whether <|traj_future_start|> came
    by itself (False: added after `max_text`) and the future bins (num_future,)."""
    vlm = peft_model.get_base_model()
    prefix = Prefix(peft_model, batch, cot_start, inclusive=False)
    hidden, text = prefix.last_hidden, []
    try:
        for _ in range(max_text):
            nxt = int(vlm.lm_head(hidden).argmax(-1)[0])
            if nxt == ids["future_start"]:
                break
            text.append(nxt)
            out = vlm.model(input_ids=torch.tensor([[nxt]], device=hidden.device), past_key_values=prefix.cache,
                            use_cache=True)
            hidden = out.last_hidden_state[:, -1]
        natural = len(text) < max_text
        out = vlm.model(input_ids=torch.tensor([[ids["future_start"]]], device=hidden.device),
                        past_key_values=prefix.cache, use_cache=True)
        hidden, bins = out.last_hidden_state[:, -1], []
        f0 = ids["future_id0"]
        for _ in range(num_future):
            bins.append(int(vlm.lm_head(hidden)[:, f0:f0 + future_vocab].argmax(-1)[0]))
            out = vlm.model(input_ids=torch.tensor([[bins[-1] + f0]], device=hidden.device),
                            past_key_values=prefix.cache, use_cache=True)
            hidden = out.last_hidden_state[:, -1]
    finally:
        prefix.rewind()
    return {"text_ids": text, "natural_future_start": natural, "bins": bins}
