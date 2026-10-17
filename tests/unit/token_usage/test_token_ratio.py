# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Token-count calibration from provider-reported usage.

2026-10-17: AgentScope's byte estimate (UTF-8 bytes / 4) put a WhatsApp DM at
about 70% of Gemini's window while Gemini counted 1.44x that, so Scroll never
compacted and Antigravity rejected the request as over 1,048,576 tokens.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from agentscope.message import Msg, TextBlock
from agentscope.model import ChatModelBase

from qwenpaw.providers.fallback_chat_model import FallbackChatModel
from qwenpaw.providers.retry_chat_model import (
    RateLimitConfig,
    RetryChatModel,
    RetryConfig,
)
from qwenpaw.token_usage import model_wrapper
from qwenpaw.token_usage.model_wrapper import TokenRecordingModelWrapper


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(model_wrapper, "_TOKEN_RATIO_BY_MODEL", {})
    monkeypatch.setattr(
        model_wrapper,
        "get_token_usage_manager",
        lambda: MagicMock(),
    )


def _usage(input_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=10,
        cache_input_tokens=0,
        cache_creation_input_tokens=0,
        metadata=None,
    )


def _wrapper(response=None) -> TokenRecordingModelWrapper:
    inner = MagicMock()
    inner.model = "gemini-4-argon:medium"
    wrapper = TokenRecordingModelWrapper("agy", inner)
    wrapper._model = AsyncMock(return_value=response)
    wrapper._model.formatter = None
    return wrapper


def _msgs(n_bytes: int) -> list[Msg]:
    return [
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="x" * n_bytes)],
        ),
    ]


async def _byte_estimate(msgs) -> int:
    probe = TokenRecordingModelWrapper("probe", MagicMock(model="probe"))
    return await ChatModelBase.count_tokens(probe, msgs, None)


@pytest.mark.asyncio
async def test_reported_usage_scales_later_counts():
    msgs = _msgs(100_000)
    estimate = await _byte_estimate(msgs)
    wrapper = _wrapper(SimpleNamespace(usage=_usage(int(estimate * 1.44))))

    assert await wrapper.count_tokens(msgs, None) == estimate
    await wrapper(messages=msgs)

    assert await wrapper.count_tokens(msgs, None) == pytest.approx(
        estimate * 1.44,
        abs=2,
    )


@pytest.mark.asyncio
async def test_outer_wrappers_count_with_the_calibrated_model():
    msgs = _msgs(100_000)
    estimate = await _byte_estimate(msgs)
    wrapper = _wrapper()
    wrapper._learn_token_ratio(estimate, int(estimate * 1.5))
    retry = RetryChatModel(
        wrapper,
        retry_config=RetryConfig(enabled=False),
        rate_limit_config=RateLimitConfig(),
    )
    chain = FallbackChatModel([retry, MagicMock(model="other")])

    expected = int(estimate * 1.5 + 0.5)
    assert await retry.count_tokens(messages=msgs, tools=None) == expected
    assert await chain.count_tokens(messages=msgs, tools=None) == expected


def test_small_requests_and_overcounts_do_not_teach_a_ratio():
    wrapper = _wrapper()
    wrapper._learn_token_ratio(5_000, 9_000)  # too small to mean anything
    wrapper._learn_token_ratio(50_000, 30_000)  # never scale below 1.0

    ratios = model_wrapper._TOKEN_RATIO_BY_MODEL
    assert ratios["agy:gemini-4-argon:medium"] == 1.0


def test_a_lower_reading_only_pulls_the_ratio_down_slowly():
    wrapper = _wrapper()
    wrapper._learn_token_ratio(100_000, 150_000)
    wrapper._learn_token_ratio(100_000, 100_000)

    assert model_wrapper._TOKEN_RATIO_BY_MODEL[
        "agy:gemini-4-argon:medium"
    ] == pytest.approx(1.4)
