"""OpenAI Responses API client for the GPT-6 family (reasoning models), written for tagdrive.

Replaces the repo wrapper (model_clients/vlm_wrappers/cloud.py), which only recognises `gpt-5*`
and sends `max_tokens`/`temperature` through Chat Completions. Here:
- `client.responses.parse(text_format=<pydantic model>)`, read `output_parsed`;
- images as `input_image` data URLs with the original JPG bytes, `detail: "high"`;
- `reasoning.effort` and `max_output_tokens` (which includes reasoning tokens);
- no `temperature` / `seed` / `top_p`, `store=False`.
"""

from __future__ import annotations

import base64
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from .config import CocConfig, Price

PATCH_PX = 32
MAX_PATCHES_HIGH = 2500
IMAGE_TOKEN_MULTIPLIER = 1.2  # assumption A3 (requirements): same as other models on the pricing page
CHARS_PER_TOKEN = 4  # rough text estimate for --dry-run only


@dataclass(frozen=True)
class Image:
    """One image to send: original JPG bytes, never re-encoded."""

    data: bytes
    detail: str = "high"
    ref: str = ""  # file name / timestamp, for logs only (not sent)


Message = dict  # {"role": "system" | "user", "content": str | list[str | Image]}


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int  # includes reasoning tokens
    reasoning_tokens: int
    cost_usd: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parts(content) -> list:
    return [content] if isinstance(content, (str, Image)) else list(content)


def to_responses_input(messages: list[Message]) -> list[dict]:
    """Messages -> Responses API `input`, order and roles kept; empty text parts dropped."""
    out = []
    for msg in messages:
        parts = []
        for p in _parts(msg["content"]):
            if isinstance(p, str):
                if p:
                    parts.append({"type": "input_text", "text": p})
            elif isinstance(p, Image):
                url = "data:image/jpeg;base64," + base64.b64encode(p.data).decode("ascii")
                parts.append({"type": "input_image", "image_url": url, "detail": p.detail})
            else:
                raise TypeError(f"unsupported message part: {type(p).__name__}")
        out.append({"role": msg["role"], "content": parts})
    return out


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the JPEG SOF marker, without decoding the image."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
            i += 1 if marker == 0xFF else 2
            continue
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return w, h
        i += 2 + seg_len
    raise ValueError("JPEG has no SOF marker")


def estimate_image_tokens(width: int, height: int, detail: str = "high") -> int:
    """Patch-based estimate: 32 px patches, at most 2500 (image scaled down keeping aspect), x1.2.

    Estimate for --dry-run only; the real count comes from the response usage.
    """
    if detail != "high":
        raise ValueError("only detail='high' is used in this pipeline")
    patches = math.ceil(width / PATCH_PX) * math.ceil(height / PATCH_PX)
    if patches > MAX_PATCHES_HIGH:
        r = math.sqrt(PATCH_PX**2 * MAX_PATCHES_HIGH / (width * height))
        r *= min(math.floor(width * r / PATCH_PX) / (width * r / PATCH_PX),
                 math.floor(height * r / PATCH_PX) / (height * r / PATCH_PX))
        patches = math.ceil(width * r / PATCH_PX) * math.ceil(height * r / PATCH_PX)
    return math.ceil(patches * IMAGE_TOKEN_MULTIPLIER)


def estimate_input_tokens(messages: list[Message]) -> int:
    """Rough input token count of a request (text chars / 4 + image estimates)."""
    total = 0
    for msg in messages:
        for p in _parts(msg["content"]):
            if isinstance(p, str):
                total += math.ceil(len(p) / CHARS_PER_TOKEN)
            else:
                total += estimate_image_tokens(*jpeg_size(p.data), p.detail)
    return total


def usage_from(raw, price: Price | None) -> Usage:
    """Usage of a Responses API response (`response.usage`)."""
    cached = getattr(getattr(raw, "input_tokens_details", None), "cached_tokens", 0) or 0
    reasoning = getattr(getattr(raw, "output_tokens_details", None), "reasoning_tokens", 0) or 0
    cost = price.cost(raw.input_tokens, cached, raw.output_tokens) if price else None
    return Usage(raw.input_tokens, cached, raw.output_tokens, reasoning, cost)


# --- client -------------------------------------------------------------------------------------

class MissingApiKey(RuntimeError):
    pass


# tagdrive/.env (git-ignored, .gitignore line ".env"); holds OPENAI_API_KEY=... on this machine
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


def load_env_file(path: str | Path = DEFAULT_ENV_FILE) -> bool:
    """Load KEY=VALUE lines into os.environ without overriding variables already set (an exported key wins).
    Called by the CLI only, so library code and tests never pick up the real key by accident."""
    from dotenv import load_dotenv

    path = Path(path)
    if not path.is_file():
        return False
    load_dotenv(path, override=False)
    return True


class CallError(RuntimeError):
    """A call that returned but gave no usable answer. Tokens may still have been billed."""

    def __init__(self, msg: str, usage: Usage | None = None, response_id: str = ""):
        super().__init__(msg)
        self.usage = usage
        self.response_id = response_id


class IncompleteResponse(CallError):
    def __init__(self, reason: str, usage: Usage | None, response_id: str):
        super().__init__(
            f"response incomplete ({reason}); raise max_output_tokens or lower reasoning effort, then re-run",
            usage, response_id)
        self.reason = reason


class Refusal(CallError):
    def __init__(self, text: str, usage: Usage | None, response_id: str):
        super().__init__(f"model refused: {text}", usage, response_id)
        self.text = text


class ParseError(CallError):
    def __init__(self, text: str, detail: str, usage: Usage | None, response_id: str):
        super().__init__(f"output does not match the schema: {detail}", usage, response_id)
        self.text = text


class ResponseFailed(CallError):
    pass


@dataclass(frozen=True)
class CallResult:
    parsed: Any  # instance of the schema
    usage: Usage
    response_id: str
    model: str  # model snapshot reported by the API
    seconds: float
    text: str = ""  # raw output text


class ResponsesClient:
    """One structured call per `parse`. Retries (408/409/429/5xx, connection errors) are done by the SDK.

    Uses `responses.create` with the strict JSON schema that `responses.parse` would send, and
    validates the text itself: `responses.parse` validates before returning, so a truncated
    (`incomplete`) answer would raise inside the SDK and lose the status and the billed usage.
    """

    def __init__(self, model: str = "gpt-6.1-terra", reasoning_effort: str = "medium",
                 max_output_tokens: int = 25_000, prices: dict[str, Price] | None = None,
                 max_retries: int = 5, timeout_s: float = 600.0, client=None):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.price = (prices or {}).get(model)
        if client is None:
            if not os.environ.get("OPENAI_API_KEY"):
                raise MissingApiKey("OPENAI_API_KEY is not set (export it, or put it in the git-ignored tagdrive/.env)")
            from openai import OpenAI

            client = OpenAI(max_retries=max_retries, timeout=timeout_s)
        self._client = client

    @classmethod
    def from_config(cls, cfg: CocConfig, client=None) -> "ResponsesClient":
        return cls(cfg.model, cfg.reasoning_effort, cfg.max_output_tokens, cfg.prices,
                   cfg.max_retries, cfg.timeout_s, client)

    def parse(self, messages: list[Message], schema: type[BaseModel]) -> CallResult:
        from openai.lib._parsing._responses import type_to_text_format_param

        t0 = time.monotonic()
        resp = self._client.responses.create(
            model=self.model,
            input=to_responses_input(messages),
            text={"format": type_to_text_format_param(schema)},
            reasoning={"effort": self.reasoning_effort},
            max_output_tokens=self.max_output_tokens,
            store=False,
        )
        seconds = time.monotonic() - t0
        usage = usage_from(resp.usage, self.price) if resp.usage is not None else None
        if resp.status == "incomplete":
            reason = getattr(resp.incomplete_details, "reason", None) or "unknown"
            raise IncompleteResponse(reason, usage, resp.id)
        if resp.status != "completed":
            raise ResponseFailed(f"response status {resp.status}: {getattr(resp, 'error', None)}", usage, resp.id)
        refusals = [c.refusal for o in resp.output if o.type == "message" for c in o.content if c.type == "refusal"]
        if refusals:
            raise Refusal(" ".join(refusals), usage, resp.id)
        text = resp.output_text
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as e:
            raise ParseError(text, str(e).splitlines()[0], usage, resp.id) from None
        return CallResult(parsed, usage, resp.id, resp.model, seconds, text)
