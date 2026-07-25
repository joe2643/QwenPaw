# -*- coding: utf-8 -*-
"""Tests for model_factory message normalization integration."""

# pylint: disable=protected-access,redefined-outer-name
import json
from types import SimpleNamespace

import pytest
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import (
    DataBlock,
    HintBlock,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    URLSource,
)

try:
    from agentscope.formatter import AnthropicChatFormatter
except ImportError:
    AnthropicChatFormatter = None

try:
    from agentscope.formatter import GeminiChatFormatter
except ImportError:
    GeminiChatFormatter = None

from qwenpaw.agents import model_factory
from qwenpaw.providers.capping_formatter import _CappingOpenAIFormatter


def _data_block(media_type: str, url: str) -> DataBlock:
    return DataBlock(source=URLSource(url=url, media_type=media_type))


def _media_messages() -> list[Msg]:
    """Create a list of messages with media blocks for testing."""
    return [
        Msg(
            name="user",
            role="user",
            content=[
                _data_block("image/png", "file:///tmp/demo.png"),
            ],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="call_1",
                    name="view_image",
                    input="{}",
                ),
                ToolResultBlock(
                    type="tool_result",
                    id="call_1",
                    name="view_image",
                    output=[
                        {
                            "type": "data",
                            "source": {
                                "type": "url",
                                "url": "file:///tmp/demo.png",
                                "media_type": "image/png",
                            },
                        },
                    ],
                ),
            ],
        ),
    ]


def _assert_request_time_stripped(formatter_class) -> None:
    original = _media_messages()
    (
        normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        original,
        formatter_class,
        SimpleNamespace(),
    )

    assert normalized[0].content[0].type == "text"
    # The stripped media DataBlock is replaced by a path-preserving text
    # placeholder (the source file path is retained so the agent can
    # reopen it with a compatible tool / fallback model).
    assert "file:///tmp/demo.png" in normalized[0].content[0].text

    assert original[0].content[0].type == "data"


def test_openai_formatter_normalizes_on_copy(monkeypatch) -> None:
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: False,
    )
    _assert_request_time_stripped(OpenAIChatFormatter)


def test_anthropic_formatter_normalizes_on_copy(monkeypatch) -> None:
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: False,
    )
    _assert_request_time_stripped(AnthropicChatFormatter)


def test_gemini_formatter_normalizes_on_copy(monkeypatch) -> None:
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: False,
    )
    _assert_request_time_stripped(GeminiChatFormatter)


def test_multimodal_support_preserves_media(monkeypatch) -> None:
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )
    # _normalize_messages_for_formatter also consults per-type media
    # support, which reads the real ~/.qwenpaw active model on a configured
    # machine (e.g. glm-4.7 with supports_image=False) and would strip the
    # media.  Mock it permissive so the test checks only the preserve path.
    monkeypatch.setattr(
        "qwenpaw.agents.prompt.get_active_model_media_support",
        lambda: {
            "image": True,
            "video": True,
            "audio": None,
            "multimodal": True,
        },
    )

    original = _media_messages()
    (
        normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        original,
        OpenAIChatFormatter,
        SimpleNamespace(),
    )

    assert normalized[0].content[0].type == "data"
    assert original[0].content[0].type == "data"


def test_force_strip_media_flag_overrides_multimodal_support(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    original = _media_messages()
    formatter_instance = SimpleNamespace(_qwenpaw_force_strip_media=True)

    (
        normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        original,
        OpenAIChatFormatter,
        formatter_instance,
    )

    assert normalized[0].content[0].type == "text"
    assert "file:///tmp/demo.png" in normalized[0].content[0].text


def test_formatter_flags_returned_correctly() -> None:
    msgs = [
        Msg(name="user", role="user", content=[TextBlock(text="Hello")]),
    ]

    (
        _normalized,
        is_anthropic,
        is_gemini,
        is_response,
    ) = model_factory._normalize_messages_for_formatter(
        msgs,
        OpenAIChatFormatter,
        None,
    )

    assert is_anthropic is False
    assert is_gemini is False
    assert is_response is False


def test_anthropic_flag_detected(monkeypatch) -> None:
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    msgs = [
        Msg(name="user", role="user", content=[TextBlock(text="Hello")]),
    ]

    (
        _normalized,
        is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        msgs,
        AnthropicChatFormatter,
        None,
    )

    assert is_anthropic is True


def test_gemini_flag_detected(monkeypatch) -> None:
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    msgs = [
        Msg(name="user", role="user", content=[TextBlock(text="Hello")]),
    ]

    (
        _normalized,
        _is_anthropic,
        is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        msgs,
        GeminiChatFormatter,
        None,
    )

    assert is_gemini is True


def test_original_messages_not_modified_by_formatter_prep() -> None:
    original = Msg(
        name="user",
        role="user",
        content=[
            TextBlock(text="Hello"),
            _data_block("image/png", "file:///tmp/test.png"),
        ],
    )
    original_dict = original.to_dict()

    (
        _normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        [original],
        OpenAIChatFormatter,
        SimpleNamespace(_qwenpaw_force_strip_media=False),
    )

    assert original.to_dict() == original_dict
    assert original.content[1].type == "data"


@pytest.mark.asyncio
async def test_openai_formatter_aligns_reasoning_with_split_segments() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(relay_reasoning_content=True)
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ThinkingBlock(thinking="first reasoning"),
            ToolCallBlock(id="call_1", name="first", input="{}"),
            ToolCallBlock(id="call_2", name="second", input="{}"),
            ToolResultBlock(
                id="call_1",
                name="first",
                output=[TextBlock(text="first result")],
                state=ToolResultState.SUCCESS,
            ),
            ToolResultBlock(
                id="call_2",
                name="second",
                output=[TextBlock(text="second result")],
                state=ToolResultState.SUCCESS,
            ),
            ThinkingBlock(thinking="second reasoning"),
            TextBlock(text="done"),
        ],
    )

    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert [item.get("reasoning_content") for item in assistant_messages] == [
        "first reasoning",
        "second reasoning",
    ]


@pytest.mark.asyncio
async def test_openai_formatter_aligns_reasoning_across_hint() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(relay_reasoning_content=True)
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ThinkingBlock(thinking="first reasoning"),
            TextBlock(text="before hint"),
            HintBlock(hint="continue"),
            ThinkingBlock(thinking="second reasoning"),
            TextBlock(text="after hint"),
        ],
    )

    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert [item.get("reasoning_content") for item in assistant_messages] == [
        "first reasoning",
        "second reasoning",
    ]


@pytest.mark.asyncio
async def test_openai_formatter_does_not_carry_reasoning_forward() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(relay_reasoning_content=True)
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ThinkingBlock(thinking="tool reasoning"),
            ToolCallBlock(id="call_1", name="tool", input="{}"),
            ToolResultBlock(
                id="call_1",
                name="tool",
                output=[TextBlock(text="result")],
                state=ToolResultState.SUCCESS,
            ),
            TextBlock(text="done"),
        ],
    )

    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert assistant_messages[0]["reasoning_content"] == "tool reasoning"
    assert "reasoning_content" not in assistant_messages[1]


@pytest.mark.asyncio
async def test_openai_formatter_respects_disabled_reasoning_relay() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(relay_reasoning_content=False)
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ThinkingBlock(thinking="private reasoning"),
            TextBlock(text="answer"),
        ],
    )

    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert assistant_messages
    assert all("reasoning_content" not in item for item in assistant_messages)


# -----------------------------------------------------------------------------
# target_family propagation tests
# -----------------------------------------------------------------------------


def _messages_with_extra_content() -> list[Msg]:
    """Create messages with tool_call blocks."""
    return [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="call_ec",
                    name="search",
                    input=json.dumps({"q": "hello"}),
                ),
                ToolResultBlock(
                    type="tool_result",
                    id="call_ec",
                    name="search",
                    output="42",
                ),
            ],
        ),
    ]


def test_openai_formatter_strips_extra_content(monkeypatch) -> None:
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    (
        normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        _messages_with_extra_content(),
        OpenAIChatFormatter,
        SimpleNamespace(),
    )

    block = normalized[0].content[0]
    assert not hasattr(block, "extra_content") or not getattr(
        block,
        "extra_content",
        None,
    )


def test_anthropic_formatter_strips_extra_content(monkeypatch) -> None:
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    (
        normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        _messages_with_extra_content(),
        AnthropicChatFormatter,
        SimpleNamespace(),
    )

    block = normalized[0].content[0]
    assert not hasattr(block, "extra_content") or not getattr(
        block,
        "extra_content",
        None,
    )


def test_gemini_formatter_preserves_extra_content(monkeypatch) -> None:
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    msgs = _messages_with_extra_content()
    (
        _normalized,
        _is_anthropic,
        _is_gemini,
        _is_response,
    ) = model_factory._normalize_messages_for_formatter(
        msgs,
        GeminiChatFormatter,
        SimpleNamespace(),
    )
    # ToolCallBlock in 2.0 doesn't have extra_content field,
    # so this test verifies the block isn't corrupted.
    block = _normalized[0].content[0]
    assert block.type == "tool_call"


def test_extra_content_original_preserved(monkeypatch) -> None:
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )

    msgs = _messages_with_extra_content()
    original_dict = msgs[0].to_dict()

    model_factory._normalize_messages_for_formatter(
        msgs,
        OpenAIChatFormatter,
        SimpleNamespace(),
    )

    assert msgs[0].to_dict() == original_dict


# ----------------------------------------------------------------- #
# Anthropic thinking-block signature handling
# ----------------------------------------------------------------- #


def _normalize_for_anthropic(monkeypatch, msgs):
    """Run request-time normalization against the Anthropic formatter,
    which routes through ``normalize_messages_for_model_request(
    target_family="anthropic")`` and its unsigned-thinking strip."""
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )
    normalized, _is_anthropic, _is_gemini, _is_response = (
        model_factory._normalize_messages_for_formatter(
            msgs,
            AnthropicChatFormatter,
            SimpleNamespace(),
        )
    )
    assert _is_anthropic is True
    return normalized


def test_format_anthropic_drops_unsigned_thinking_block(monkeypatch) -> None:
    """Anthropic API rejects replayed thinking blocks without
    ``signature`` (returned via ``signature_delta`` during streaming).
    A stream interrupted before that delta arrives leaves an empty
    signature in the persisted block; a subsequent turn would 400 the
    whole history. Drop unsigned blocks instead."""
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")
    msgs = [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "let me think...", "signature": ""},
                {"type": "text", "text": "Here is the answer."},
            ],
        ),
    ]
    normalized = _normalize_for_anthropic(monkeypatch, msgs)
    # Only the text block survives; the unsigned thinking is gone.
    assert len(normalized) == 1
    types = [b.type for b in normalized[0].content]
    assert "thinking" not in types
    assert "text" in types


def test_format_anthropic_keeps_signed_thinking_block(monkeypatch) -> None:
    """Signed thinking blocks must pass through with their signature
    intact — that's how Anthropic ties the prior turn's reasoning to
    the API's server-side validation."""
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")
    msgs = [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                {
                    "type": "thinking",
                    "thinking": "reasoning...",
                    "signature": "ZXhhbXBsZS1zaWctdmFsdWU=",
                },
                {"type": "text", "text": "Done."},
            ],
        ),
    ]
    normalized = _normalize_for_anthropic(monkeypatch, msgs)
    assert len(normalized) == 1
    thinking_blocks = [
        b for b in normalized[0].content if b.type == "thinking"
    ]
    assert len(thinking_blocks) == 1
    assert (
        getattr(thinking_blocks[0], "signature", None)
        == "ZXhhbXBsZS1zaWctdmFsdWU="
    )
    assert thinking_blocks[0].thinking == "reasoning..."


def test_format_anthropic_drops_thinking_with_missing_signature_field(
    monkeypatch,
) -> None:
    """A thinking block with NO ``signature`` key at all (e.g. legacy
    saved data) must also be dropped — Anthropic API treats missing
    and empty the same way (``Field required``)."""
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")
    msgs = [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "old data"},
                {"type": "text", "text": "Hello."},
            ],
        ),
    ]
    normalized = _normalize_for_anthropic(monkeypatch, msgs)
    assert len(normalized) == 1
    assert all(b.type != "thinking" for b in normalized[0].content)


# -----------------------------------------------------------------
# _fixup_media_list: Windows file URI → local path for DataBlock
# -----------------------------------------------------------------


def test_datablock_windows_file_uri_resolved_to_local_path(
    monkeypatch,
) -> None:
    """file:///C:/Temp/x.png must become C:/Temp/x.png in source.url."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block("image/png", "file:///C:/Temp/x.png")
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "C:/Temp/x.png"


def test_datablock_unix_file_uri_resolved_to_local_path(
    monkeypatch,
) -> None:
    """file:///tmp/demo.png must become /tmp/demo.png."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block("image/png", "file:///tmp/demo.png")
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "/tmp/demo.png"


def test_datablock_percent_encoded_uri_resolved(
    monkeypatch,
) -> None:
    """file:///tmp/%E4%B8%AD%E6%96%87.png → /tmp/中文.png."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block(
        "image/png",
        "file:///tmp/%E4%B8%AD%E6%96%87.png",
    )
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "/tmp/中文.png"


def test_datablock_unc_file_uri_resolved(
    monkeypatch,
) -> None:
    """file://server/share/x.png → //server/share/x.png (UNC)."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block(
        "image/png",
        "file://server/share/x.png",
    )
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "//server/share/x.png"
