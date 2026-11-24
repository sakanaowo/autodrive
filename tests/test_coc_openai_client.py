import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tagdrive.coc.config import Price
from tagdrive.coc.openai_client import (
    Image,
    estimate_image_tokens,
    estimate_input_tokens,
    jpeg_size,
    to_responses_input,
    usage_from,
)


def _jpg(w, h, value=128) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


# --- to_responses_input -------------------------------------------------------------------------

def test_text_and_image_parts():
    data = _jpg(16, 8)
    msgs = [
        {"role": "system", "content": ["You are a labeler."]},
        {"role": "user", "content": ["look:", Image(data, ref="a.jpg")]},
    ]
    out = to_responses_input(msgs)
    assert out[0] == {"role": "system", "content": [{"type": "input_text", "text": "You are a labeler."}]}
    assert out[1]["role"] == "user"
    text, img = out[1]["content"]
    assert text == {"type": "input_text", "text": "look:"}
    assert img["type"] == "input_image" and img["detail"] == "high"
    prefix = "data:image/jpeg;base64,"
    assert img["image_url"].startswith(prefix)
    assert base64.b64decode(img["image_url"][len(prefix):]) == data  # original bytes, not re-encoded
    assert "ref" not in img


def test_plain_string_content_and_order_kept():
    msgs = [{"role": "user", "content": "one"}, {"role": "user", "content": ["two"]}]
    out = to_responses_input(msgs)
    assert [m["content"][0]["text"] for m in out] == ["one", "two"]


def test_empty_text_parts_are_dropped():
    out = to_responses_input([{"role": "user", "content": ["", Image(_jpg(8, 8))]}])
    assert [p["type"] for p in out[0]["content"]] == ["input_image"]


def test_image_detail_override():
    out = to_responses_input([{"role": "user", "content": [Image(_jpg(8, 8), detail="low")]}])
    assert out[0]["content"][0]["detail"] == "low"


def test_unknown_part_rejected():
    with pytest.raises(TypeError):
        to_responses_input([{"role": "user", "content": [42]}])


# --- token estimates ----------------------------------------------------------------------------

def test_jpeg_size_reads_header():
    assert jpeg_size(_jpg(40, 24)) == (40, 24)
    with pytest.raises(ValueError):
        jpeg_size(b"not a jpeg")


def test_image_tokens_small_image_is_patch_count_times_multiplier():
    # 64x64 -> 2x2 patches of 32 px, x1.2
    assert estimate_image_tokens(64, 64) == 5  # ceil(4 * 1.2)
    assert estimate_image_tokens(65, 64) == 8  # 3x2 patches -> ceil(7.2)


def test_image_tokens_vf_frame_is_capped_near_3000():
    # 1920x1536 = 60x48 = 2880 patches > 2500 -> scaled to 1760x1408 = 55x44 = 2420 patches
    assert estimate_image_tokens(1920, 1536) == 2904


def test_input_token_estimate_counts_text_and_images():
    msgs = [{"role": "user", "content": ["x" * 400, Image(_jpg(64, 64))]}]
    assert estimate_input_tokens(msgs) == 100 + 5


# --- usage and cost -----------------------------------------------------------------------------

def _usage(inp=1000, cached=200, out=300, reasoning=250):
    return SimpleNamespace(
        input_tokens=inp, output_tokens=out,
        input_tokens_details=SimpleNamespace(cached_tokens=cached),
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
    )


def test_usage_from_response_usage():
    u = usage_from(_usage(), Price(input=1.0, output=5.0))
    assert (u.input_tokens, u.cached_input_tokens, u.output_tokens, u.reasoning_tokens) == (1000, 200, 300, 250)
    assert u.cost_usd == pytest.approx((1000 * 1.0 + 300 * 5.0) / 1e6)


def test_usage_without_details_or_price():
    raw = SimpleNamespace(input_tokens=10, output_tokens=2, input_tokens_details=None, output_tokens_details=None)
    u = usage_from(raw, None)
    assert (u.cached_input_tokens, u.reasoning_tokens, u.cost_usd) == (0, 0, None)


def test_usage_as_dict_is_plain():
    d = usage_from(_usage(), None).as_dict()
    assert d == {"input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 300,
                 "reasoning_tokens": 250, "cost_usd": None}


# --- ResponsesClient (fake SDK client, no network) -----------------------------------------------

from tagdrive.coc.config import CocConfig  # noqa: E402
from tagdrive.coc.openai_client import (  # noqa: E402
    IncompleteResponse,
    MissingApiKey,
    ParseError,
    Refusal,
    ResponseFailed,
    ResponsesClient,
)
from tagdrive.coc.schemas import CoCOutput  # noqa: E402

GOOD = '{"ego_behavior_schema": {"effect_on_ego_behavior": "Yield to the SUV cutting in."}}'


def _resp(status="completed", text=GOOD, refusal=None, reason=None):
    content = [SimpleNamespace(type="output_text", text=text)] if text is not None else []
    if refusal:
        content = [SimpleNamespace(type="refusal", refusal=refusal)]
    output = [SimpleNamespace(type="reasoning"), SimpleNamespace(type="message", content=content)]
    return SimpleNamespace(
        id="resp_1", model="gpt-6.1-terra-2026", status=status, output=output,
        output_text="".join(c.text for c in content if c.type == "output_text"),
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        error=None, usage=_usage(),
    )


class FakeSDK:
    def __init__(self, response):
        self.calls = []
        self._response = response
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def _client(response, **kw):
    sdk = FakeSDK(response)
    return ResponsesClient(client=sdk, prices={"gpt-6.1-terra": Price(1.0, 5.0)}, **kw), sdk


MSGS = [{"role": "system", "content": ["sys"]}, {"role": "user", "content": ["hi", Image(_jpg(8, 8))]}]


def test_request_has_reasoning_settings_and_no_sampling_params():
    rc, sdk = _client(_resp(), reasoning_effort="high", max_output_tokens=30_000)
    rc.parse(MSGS, CoCOutput)
    (kw,) = sdk.calls
    assert kw["model"] == "gpt-6.1-terra"
    assert kw["reasoning"] == {"effort": "high"}
    assert kw["max_output_tokens"] == 30_000
    assert kw["store"] is False
    assert kw["input"] == to_responses_input(MSGS)
    fmt = kw["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True and fmt["name"] == "CoCOutput"
    for banned in ("temperature", "seed", "top_p", "max_tokens"):
        assert banned not in kw


def test_completed_response_is_parsed_with_usage():
    rc, _ = _client(_resp())
    r = rc.parse(MSGS, CoCOutput)
    assert r.parsed.ego_behavior_schema.effect_on_ego_behavior == "Yield to the SUV cutting in."
    assert (r.response_id, r.model) == ("resp_1", "gpt-6.1-terra-2026")
    assert r.usage.reasoning_tokens == 250 and r.usage.cost_usd == pytest.approx(0.0025)
    assert r.seconds >= 0


def test_incomplete_raises_once_with_reason_and_usage():
    rc, sdk = _client(_resp(status="incomplete", text="", reason="max_output_tokens"))
    with pytest.raises(IncompleteResponse) as e:
        rc.parse(MSGS, CoCOutput)
    assert e.value.reason == "max_output_tokens"
    assert e.value.usage.output_tokens == 300 and e.value.response_id == "resp_1"
    assert len(sdk.calls) == 1  # no automatic retry: it would cost the same again


def test_refusal_raises():
    rc, _ = _client(_resp(refusal="I can't help with that."))
    with pytest.raises(Refusal, match="can't help"):
        rc.parse(MSGS, CoCOutput)


def test_unparsable_text_raises_parse_error_keeping_text():
    rc, _ = _client(_resp(text='{"ego_behavior_schema": {}}'))
    with pytest.raises(ParseError) as e:
        rc.parse(MSGS, CoCOutput)
    assert e.value.text == '{"ego_behavior_schema": {}}' and e.value.usage is not None


def test_failed_status_raises():
    rc, _ = _client(_resp(status="failed"))
    with pytest.raises(ResponseFailed, match="failed"):
        rc.parse(MSGS, CoCOutput)


def test_unknown_model_price_gives_none_cost():
    rc, _ = _client(_resp(), model="gpt-x")
    assert rc.parse(MSGS, CoCOutput).usage.cost_usd is None


def test_missing_api_key_fails_before_any_call(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingApiKey, match="OPENAI_API_KEY"):
        ResponsesClient()


def test_real_sdk_client_gets_retries_and_timeout(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    rc = ResponsesClient(max_retries=7, timeout_s=123.0)
    assert rc._client.max_retries == 7 and rc._client.timeout == 123.0


def test_from_config():
    cfg = CocConfig(reasoning_effort="low", max_output_tokens=1000)
    rc = ResponsesClient.from_config(cfg, client=FakeSDK(_resp()))
    assert (rc.model, rc.reasoning_effort, rc.max_output_tokens) == ("gpt-6.1-terra", "low", 1000)
    assert rc.price == Price(1.0, 5.0)


# --- .env -----------------------------------------------------------------------------------------

from tagdrive.coc.openai_client import DEFAULT_ENV_FILE, load_env_file  # noqa: E402


def test_env_file_sets_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    f = tmp_path / ".env"
    f.write_text("# comment\nOPENAI_API_KEY=sk-from-file\n")
    assert load_env_file(f) is True
    import os
    assert os.environ["OPENAI_API_KEY"] == "sk-from-file"


def test_exported_key_wins_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-exported")
    f = tmp_path / ".env"
    f.write_text("OPENAI_API_KEY=sk-from-file\n")
    load_env_file(f)
    import os
    assert os.environ["OPENAI_API_KEY"] == "sk-exported"


def test_missing_env_file_is_fine(tmp_path):
    assert load_env_file(tmp_path / "nope.env") is False


def test_default_env_file_is_the_git_ignored_repo_root_one():
    assert DEFAULT_ENV_FILE.name == ".env" and (DEFAULT_ENV_FILE.parent / "pyproject.toml").is_file()
