# -*- coding: utf-8 -*-
# pylint: disable=protected-access
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import qwenpaw.providers.anthropic_provider as anthropic_provider_module
from qwenpaw.providers.anthropic_provider import AnthropicProvider


def _make_provider(is_custom: bool = False) -> AnthropicProvider:
    return AnthropicProvider(
        id="anthropic",
        name="Anthropic",
        base_url="https://mock-anthropic.local",
        api_key="ant-test",
        chat_model="AnthropicChatModel",
        is_custom=is_custom,
    )


def test_get_chat_model_instance_uses_configured_max_tokens(
    monkeypatch,
) -> None:
    """Verify that provider-level max_tokens is forwarded to the model."""
    captured: list[dict] = []

    class FakeCompat:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(
        anthropic_provider_module,
        "_AnthropicChatModelCompat",
        FakeCompat,
    )

    provider = _make_provider()
    provider.generate_kwargs = {
        "max_tokens": 4096,
        "temperature": 0.2,
    }

    provider.get_chat_model_instance("claude-3-5-sonnet")

    assert captured[0]["model"] == "claude-3-5-sonnet"
    assert captured[0]["parameters"].max_tokens == 4096


def test_get_chat_model_instance_uses_default_max_tokens_when_unset(
    monkeypatch,
) -> None:
    captured: list[dict] = []

    class FakeCompat:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(
        anthropic_provider_module,
        "_AnthropicChatModelCompat",
        FakeCompat,
    )

    provider = _make_provider()
    provider.get_chat_model_instance("claude-3-5-sonnet")

    assert captured[0]["model"] == "claude-3-5-sonnet"
    assert captured[0]["parameters"].max_tokens == 16384


def test_get_chat_model_instance_does_not_mutate_generate_kwargs(
    monkeypatch,
) -> None:
    captured: list[dict] = []

    class FakeCompat:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(
        anthropic_provider_module,
        "_AnthropicChatModelCompat",
        FakeCompat,
    )

    provider = _make_provider()
    provider.generate_kwargs = {
        "max_tokens": 32768,
        "temperature": 0.2,
    }

    provider.get_chat_model_instance("claude-3-5-sonnet")
    provider.get_chat_model_instance("claude-3-5-sonnet")

    assert [call["parameters"].max_tokens for call in captured] == [
        32768,
        32768,
    ]
    assert provider.generate_kwargs == {
        "max_tokens": 32768,
        "temperature": 0.2,
    }


async def test_check_connection_success(monkeypatch) -> None:
    provider = _make_provider()
    called = {"count": 0}

    class FakeModels:
        async def list(self):
            called["count"] += 1
            return SimpleNamespace(data=[])

    close = AsyncMock()
    fake_client = SimpleNamespace(models=FakeModels(), close=close)
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)

    ok, msg = await provider.check_connection(timeout=2.0)

    assert ok is True
    assert msg == ""
    assert called["count"] == 1
    close.assert_awaited_once()


async def test_check_connection_api_error_returns_false(monkeypatch) -> None:
    provider = _make_provider()

    class FakeModels:
        async def list(self):
            raise RuntimeError("boom")

    close = AsyncMock()
    fake_client = SimpleNamespace(models=FakeModels(), close=close)
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)
    monkeypatch.setattr(
        anthropic_provider_module.anthropic,
        "APIError",
        Exception,
    )

    ok, msg = await provider.check_connection(timeout=1.0)

    assert ok is False
    assert msg == "Anthropic API error: boom"
    close.assert_awaited_once()


async def test_list_model_normalizes_and_deduplicates(monkeypatch) -> None:
    provider = _make_provider()
    rows = [
        SimpleNamespace(id="claude-3-5-haiku", display_name="Claude Haiku"),
        SimpleNamespace(id="claude-3-5-haiku", display_name=""),
        SimpleNamespace(id="claude-3-5-sonnet", display_name=""),
        SimpleNamespace(id="    ", display_name="invalid"),
    ]

    class FakeModels:
        async def list(self):
            return SimpleNamespace(data=rows)

    close = AsyncMock()
    fake_client = SimpleNamespace(models=FakeModels(), close=close)
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)

    models = await provider.fetch_models(timeout=3.0)

    assert [model.id for model in models] == [
        "claude-3-5-haiku",
        "claude-3-5-sonnet",
    ]
    assert [model.name for model in models] == [
        "Claude Haiku",
        "claude-3-5-sonnet",
    ]
    assert not provider.models
    close.assert_awaited_once()


async def test_list_model_collects_all_async_pages(monkeypatch) -> None:
    provider = _make_provider()
    first_page = [
        SimpleNamespace(id="claude-page-1", display_name="Page One"),
        SimpleNamespace(id="claude-shared", display_name="Shared"),
    ]
    second_page = [
        SimpleNamespace(id="claude-page-2", display_name="Page Two"),
        SimpleNamespace(id="claude-shared", display_name="Duplicate"),
    ]

    class FakePage:
        data = first_page

        async def __aiter__(self):
            for row in [*first_page, *second_page]:
                yield row

    close = AsyncMock()
    fake_client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=FakePage())),
        close=close,
    )
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)

    models = await provider.fetch_models()

    assert [model.id for model in models] == [
        "claude-page-1",
        "claude-shared",
        "claude-page-2",
    ]
    close.assert_awaited_once()


async def test_auth_token_discovery_keeps_shared_http_client_open(
    monkeypatch,
) -> None:
    provider = _make_provider()
    provider.auth_mode = "auth_token"
    close = AsyncMock()
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            list=AsyncMock(return_value=SimpleNamespace(data=[])),
        ),
        close=close,
    )
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)

    assert await provider.fetch_models() == []
    close.assert_not_awaited()


async def test_check_model_connection_success(monkeypatch) -> None:
    provider = _make_provider()
    captured: list[dict] = []

    class FakeStream:
        def __init__(self):
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            self.closed = True

    stream = FakeStream()

    class FakeMessages:
        async def create(self, **kwargs):
            captured.append(kwargs)
            return stream

    close = AsyncMock()
    fake_client = SimpleNamespace(messages=FakeMessages(), close=close)
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)

    ok, msg = await provider.check_model_connection(
        "claude-3-5-haiku",
        timeout=4.0,
    )

    assert ok is True
    assert msg == ""
    assert len(captured) == 1
    assert captured[0]["model"] == "claude-3-5-haiku"
    assert captured[0]["max_tokens"] == 1
    assert captured[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "ping"}]},
    ]
    assert captured[0]["stream"] is True
    assert stream.closed is True
    close.assert_awaited_once()


async def test_check_model_connection_closes_stream_on_iteration_error(
    monkeypatch,
) -> None:
    provider = _make_provider()

    class FailingStream:
        def __init__(self):
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("stream failed")

        async def close(self):
            self.closed = True

    stream = FailingStream()
    close = AsyncMock()
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=stream)),
        close=close,
    )
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)

    result = await provider.check_model_connection("claude-3-5-haiku")

    assert result.success is False
    assert stream.closed is True
    close.assert_awaited_once()


async def test_check_model_connection_empty_model_id_returns_false() -> None:
    provider = _make_provider()

    ok, msg = await provider.check_model_connection("   ", timeout=4.0)

    assert ok is False
    assert msg == "Empty model ID"


async def test_check_model_connection_api_error_returns_false(
    monkeypatch,
) -> None:
    provider = _make_provider()

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            raise RuntimeError("failed")

    fake_client = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(provider, "_client", lambda timeout=5: fake_client)
    monkeypatch.setattr(
        anthropic_provider_module.anthropic,
        "APIError",
        Exception,
    )

    ok, msg = await provider.check_model_connection(
        "claude-3-5-haiku",
        timeout=4.0,
    )

    assert ok is False
    assert msg == "Model 'claude-3-5-haiku' is not reachable or usable: failed"


# ---------------------------------------------------------------- #
# api_key sentinel branches — oauth vs acpx vs anthropic-direct    #
# ---------------------------------------------------------------- #


class TestSentinelBranches:
    """Pins the ``api_key`` sentinel dispatch in
    :class:`AnthropicProvider`.  Three string-valued sentinels share
    the same provider class:

    * ``"oauth"`` -> :class:`ClaudeOAuthChatModel` (claude-oauth tile)
    * ``"acpx"``  -> :class:`ClaudeAcpxChatModel`  (claude-acpx tile)
    * anything else -> ``AnthropicChatModel``       (Anthropic-direct)

    Drift between the sentinel constants and the dispatch branch
    silently routes a user's traffic to the wrong path (e.g. user
    picks claude-acpx tile but every chat hits Anthropic direct
    because the sentinel string disagrees).  These tests guard
    against that.
    """

    def test_acpx_sentinel_constant_value(self) -> None:
        # The literal string is load-bearing: it must match what
        # PROVIDER_CLAUDE_ACPX writes into the persisted provider
        # config in provider_manager.py.
        from qwenpaw.providers.anthropic_provider import (
            ACPX_API_KEY_SENTINEL,
        )

        assert ACPX_API_KEY_SENTINEL == "acpx"

    def test_oauth_sentinel_constant_value(self) -> None:
        # Symmetric guard so a future "let's rename to claude-oauth"
        # refactor doesn't silently break PROVIDER_CLAUDE_OAUTH.
        from qwenpaw.providers.anthropic_provider import (
            OAUTH_API_KEY_SENTINEL,
        )

        assert OAUTH_API_KEY_SENTINEL == "oauth"

    def test_is_acpx_true_when_api_key_is_acpx(self) -> None:
        provider = AnthropicProvider(
            id="claude-acpx",
            name="Claude Code (acpx)",
            base_url="acpx://claude",
            api_key="acpx",
            chat_model="OpenAIChatModel",
        )
        assert provider._is_acpx is True
        # Sentinels are mutually exclusive — same api_key cannot be
        # both at once.
        assert provider._is_oauth is False

    def test_is_acpx_false_when_api_key_is_oauth(self) -> None:
        provider = AnthropicProvider(
            id="claude-oauth",
            name="Claude Code (OAuth)",
            base_url="https://api.anthropic.com",
            api_key="oauth",
            chat_model="AnthropicChatModel",
        )
        assert provider._is_acpx is False
        assert provider._is_oauth is True

    def test_is_acpx_false_for_real_api_key(self) -> None:
        # Vanilla Anthropic-direct: api_key is the user's actual sk-
        # token, neither sentinel branch fires.
        provider = AnthropicProvider(
            id="anthropic",
            name="Anthropic",
            base_url="https://api.anthropic.com",
            api_key="sk-ant-real-token",
            chat_model="AnthropicChatModel",
        )
        assert provider._is_acpx is False
        assert provider._is_oauth is False

    def test_acpx_branch_returns_claude_acpx_chat_model(self) -> None:
        # Dispatch contract: get_chat_model_instance must reach the
        # acpx wrapper class when the sentinel is set.  This is
        # what the UI's Settings > Active Model tile cares about.
        from agentscope.model import AnthropicChatModel
        from qwenpaw.providers.claude_acpx_model import (
            ClaudeAcpxChatModel,
        )

        provider = AnthropicProvider(
            id="claude-acpx",
            name="Claude Code (acpx)",
            base_url="acpx://claude",
            api_key="acpx",
            chat_model="OpenAIChatModel",
        )
        model = provider.get_chat_model_instance("claude-sonnet-4-5")
        assert isinstance(model, ClaudeAcpxChatModel)
        # The wrapper subclasses OpenAIChatModel, NOT
        # AnthropicChatModel — guards against a future "swap base
        # class" refactor that would silently change parser behavior.
        assert not isinstance(model, AnthropicChatModel)

    def test_anthropic_branch_returns_anthropic_chat_model(
        self,
        monkeypatch,
    ) -> None:
        # Vanilla path still works — adding the acpx branch must not
        # have shadowed the default dispatch.
        from agentscope.model import AnthropicChatModel
        from qwenpaw.providers.claude_acpx_model import (
            ClaudeAcpxChatModel,
        )

        provider = AnthropicProvider(
            id="anthropic",
            name="Anthropic",
            base_url="https://api.anthropic.com",
            api_key="sk-ant-real-token",
            chat_model="AnthropicChatModel",
        )
        model = provider.get_chat_model_instance("claude-sonnet-4-5")
        assert isinstance(model, AnthropicChatModel)
        # And not an acpx wrapper masquerading via the OpenAIChatModel
        # MRO — defense in depth against a constructor-arg fall-through
        # that would silently route Anthropic-direct traffic to acpx.
        assert not isinstance(model, ClaudeAcpxChatModel)


async def test_update_config_updates_only_non_none_values() -> None:
    provider = _make_provider(is_custom=True)

    provider.update_config(
        {
            "name": "Anthropic Custom",
            "base_url": "https://new.example",
            "api_key": "sk-ant-new",
            "chat_model": "AnthropicChatModel",
            "api_key_prefix": "sk-ant-",
        },
    )

    assert provider.name == "Anthropic Custom"
    assert provider.base_url == "https://new.example"
    assert provider.api_key == "sk-ant-new"
    assert provider.chat_model == "AnthropicChatModel"
    assert provider.api_key_prefix == "sk-ant-"

    provider_info = await provider.get_info()

    assert provider_info.name == "Anthropic Custom"
    assert provider_info.base_url == "https://new.example"
    assert provider_info.api_key == "sk-ant-******"
    assert provider_info.chat_model == "AnthropicChatModel"
    assert provider_info.api_key_prefix == "sk-ant-"
    assert provider_info.is_custom
    assert not provider_info.support_connection_check


# ---------------------------------------------------------------------------
# Prompt-cache breakpoints must skip thinking blocks
# ---------------------------------------------------------------------------


def _cached(block):
    return block.get("cache_control") is not None


def test_cache_marker_skips_thinking_only_turn():
    """Regression: a thinking-only assistant turn 400'd the whole request.

    Anthropic rejects cache_control inside a thinking block
    ("messages.N.content.0.thinking.cache_control: Extra inputs are not
    permitted"). Extended thinking with no trailing text ends a turn on
    exactly that shape, and because the marker goes on the *trailing*
    messages the bad block was picked every turn — the agent could not
    reply at all until the session was cleared.
    """
    from qwenpaw.providers.anthropic_provider import _mark_messages_cache

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "...", "signature": "sig"},
            ],
        },
    ]
    out = _mark_messages_cache(messages)
    assert not _cached(out[-1]["content"][0])


def test_cache_marker_falls_back_to_last_cacheable_block():
    """A trailing thinking block must not cost us the breakpoint."""
    from qwenpaw.providers.anthropic_provider import _mark_last_cache

    blocks = [
        {"type": "text", "text": "answer"},
        {"type": "thinking", "thinking": "x", "signature": "sig"},
    ]
    out = _mark_last_cache(blocks)

    assert _cached(out[0]) and not _cached(out[1])


def test_cache_marker_prefers_the_last_cacheable_block():
    """Caching is a prefix operation, so the marker belongs as late as
    possible — an earlier breakpoint would shorten the cached prefix."""
    from qwenpaw.providers.anthropic_provider import _mark_last_cache

    blocks = [
        {"type": "thinking", "thinking": "x", "signature": "sig"},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    out = _mark_last_cache(blocks)

    assert not _cached(out[0]) and not _cached(out[1]) and _cached(out[2])


def test_cache_marker_skips_redacted_thinking():
    from qwenpaw.providers.anthropic_provider import _mark_last_cache

    blocks = [{"type": "redacted_thinking", "data": "opaque"}]
    assert _mark_last_cache(blocks) is blocks


def test_cache_marker_is_idempotent():
    """Re-marking must return the input unchanged, not stack markers."""
    from qwenpaw.providers.anthropic_provider import _mark_last_cache

    once = _mark_last_cache([{"type": "text", "text": "a"}])
    assert _mark_last_cache(once) is once


def test_cache_marker_no_op_when_nothing_is_cacheable():
    from qwenpaw.providers.anthropic_provider import _mark_last_cache

    assert _mark_last_cache([]) == []
    # A non-dict element is malformed and the API rejects it either way,
    # so the scan stops rather than guessing an earlier breakpoint.
    original = [{"type": "text", "text": "a"}, "tail"]
    assert _mark_last_cache(original) is original


# ---------------------------------------- _try_video_source


def _make_text_block(text: str):
    return SimpleNamespace(type="text", text=text)


def _make_thinking_block(text: str):
    return SimpleNamespace(type="thinking", thinking=text)


def _make_response(*blocks):
    return SimpleNamespace(content=list(blocks))


async def test_try_video_source_color_match(monkeypatch) -> None:
    provider = _make_provider()
    resp = _make_response(_make_text_block("blue"))

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            return resp

    close = AsyncMock()
    fake_client = SimpleNamespace(messages=FakeMessages(), close=close)
    monkeypatch.setattr(
        provider,
        "_client",
        lambda timeout=30: fake_client,
    )

    result = await provider._try_video_source(
        "test-model",
        {"type": "base64", "media_type": "video/mp4", "data": "AA=="},
        timeout=30,
        start_time=time.monotonic(),
    )
    assert result is not None
    ok, msg = result
    assert ok is True
    assert "Video supported" in msg
    close.assert_awaited_once()


async def test_try_video_source_thinking_block_match(
    monkeypatch,
) -> None:
    provider = _make_provider()
    resp = _make_response(
        _make_thinking_block("The video shows a blue color"),
        _make_text_block("unknown"),
    )

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            return resp

    fake_client = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(
        provider,
        "_client",
        lambda timeout=30: fake_client,
    )

    result = await provider._try_video_source(
        "test-model",
        {"type": "base64", "media_type": "video/mp4", "data": "AA=="},
        timeout=30,
        start_time=time.monotonic(),
    )
    assert result is not None
    ok, _ = result
    assert ok is True


async def test_try_video_source_no_match(monkeypatch) -> None:
    provider = _make_provider()
    resp = _make_response(_make_text_block("green"))

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            return resp

    fake_client = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(
        provider,
        "_client",
        lambda timeout=30: fake_client,
    )

    result = await provider._try_video_source(
        "test-model",
        {"type": "base64", "media_type": "video/mp4", "data": "AA=="},
        timeout=30,
        start_time=time.monotonic(),
    )
    assert result is not None
    ok, msg = result
    assert ok is False
    assert "did not recognise" in msg


async def test_try_video_source_400_returns_none(
    monkeypatch,
) -> None:
    provider = _make_provider()

    class Fake400Error(
        anthropic_provider_module.anthropic.APIError,
    ):
        def __init__(self):
            self.status_code = 400
            self.message = "bad"
            self.body = {}

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            raise Fake400Error()

    fake_client = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(
        provider,
        "_client",
        lambda timeout=30: fake_client,
    )

    result = await provider._try_video_source(
        "test-model",
        {"type": "base64", "media_type": "video/mp4", "data": "AA=="},
        timeout=30,
        start_time=time.monotonic(),
    )
    assert result is None


async def test_try_video_source_http_fallback_accepts_any_answer(
    monkeypatch,
) -> None:
    provider = _make_provider()
    resp = _make_response(_make_text_block("green"))

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            return resp

    fake_client = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(
        provider,
        "_client",
        lambda timeout=30: fake_client,
    )

    result = await provider._try_video_source(
        "test-model",
        {"type": "url", "url": "https://example.com/v.mp4"},
        timeout=30,
        start_time=time.monotonic(),
        is_http=True,
    )
    assert result is not None
    ok, _ = result
    assert ok is True


async def test_image_probe_closes_client(monkeypatch) -> None:
    provider = _make_provider()
    response = _make_response(_make_text_block("red"))

    class FakeMessages:
        async def create(self, **kwargs):
            _ = kwargs
            return response

    close = AsyncMock()
    fake_client = SimpleNamespace(messages=FakeMessages(), close=close)
    monkeypatch.setattr(
        provider,
        "_client",
        lambda timeout=10: fake_client,
    )

    result = await provider._probe_image_support("vision-model")

    assert result[0] is True
    close.assert_awaited_once()
