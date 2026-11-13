# -*- coding: utf-8 -*-
"""Tests for model_factory message normalization integration."""

# pylint: disable=protected-access,redefined-outer-name,mixed-line-endings
import asyncio
import base64
import json
from io import BytesIO
import random
import threading
from types import SimpleNamespace

import httpx
import pytest
from agentscope.formatter import OpenAIChatFormatter, OpenAIResponseFormatter
from agentscope.message import (
    Base64Source,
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

from PIL import Image, ImageOps

from qwenpaw.agents import model_factory
from qwenpaw.constant import MEDIA_UNSUPPORTED_PLACEHOLDER
from qwenpaw.providers.capping_formatter import (
    _CappingAnthropicFormatter,
    _CappingDashScopeFormatter,
    _CappingGeminiFormatter,
    _CappingOpenAIFormatter,
)
from qwenpaw.utils.tool_call_extra import persist_tool_call_extras


def _data_block(media_type: str, url: str) -> DataBlock:
    return DataBlock(source=URLSource(url=url, media_type=media_type))


def _base64_data_block(media_type: str, content: bytes) -> DataBlock:
    return DataBlock(
        source=Base64Source(
            media_type=media_type,
            data=base64.b64encode(content).decode("ascii"),
        ),
    )


@pytest.mark.parametrize(
    "base_formatter",
    [
        _CappingOpenAIFormatter,
        OpenAIResponseFormatter,
        _CappingAnthropicFormatter,
        _CappingGeminiFormatter,
        _CappingDashScopeFormatter,
    ],
)
async def test_video_strip_runs_before_local_media_preparation(
    base_formatter,
    tmp_path,
    monkeypatch,
) -> None:
    """Video filtering must work across protocols without reading the file."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"video")
    messages = [
        Msg(
            name="user",
            role="user",
            content=[
                TextBlock(text="keep this"),
                _data_block("video/mp4", path.as_uri()),
            ],
        ),
    ]
    before = [msg.model_dump() for msg in messages]
    formatter = model_factory._create_file_block_support_formatter(
        base_formatter,
    )()
    first = await formatter.format(messages)
    assert model_factory._count_wire_video_blocks(first) == 1
    assert formatter._qwenpaw_last_wire_video_count == 1

    def unexpected_read(*_args, **_kwargs):
        pytest.fail("Filtered video must not be read or encoded")

    monkeypatch.setattr(model_factory, "_read_local_media", unexpected_read)
    formatter._qwenpaw_force_strip_video = True
    second = await formatter.format(messages)
    assert model_factory._count_wire_video_blocks(second) == 0
    assert formatter._qwenpaw_last_wire_video_count == 0
    assert "keep this" in json.dumps(second)
    assert [msg.model_dump() for msg in messages] == before


def _png_bytes(size: tuple[int, int], *, compress_level: int = 6) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, color="red").save(
        output,
        format="PNG",
        compress_level=compress_level,
    )
    return output.getvalue()


def _mock_remote_media(monkeypatch, content: bytes, *, headers=None):
    client_type = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=content, headers=headers),
    )
    monkeypatch.setattr(
        model_factory.httpx,
        "AsyncClient",
        lambda **kwargs: client_type(transport=transport, **kwargs),
    )


def _oriented_jpeg_bytes(
    size: tuple[int, int],
    orientation: int,
) -> bytes:
    output = BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", size, color="red").save(
        output,
        format="JPEG",
        exif=exif,
    )
    return output.getvalue()


def test_anthropic_dedup_key_uses_immutable_base64_directly() -> None:
    block = _base64_data_block("image/png", b"immutable-content")

    key = model_factory._anthropic_media_dedup_key(block.source)

    assert key == ("base64", "image/png", block.source.data)
    assert key[2] is block.source.data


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
        supports_multimodal=False,
    )

    assert normalized[0].content[0].type == "text"
    # The fork preserves the original file path in the placeholder so the
    # agent can reopen it with a compatible tool / fallback model.
    text = normalized[0].content[0].text
    assert "demo.png" in text or text == MEDIA_UNSUPPORTED_PLACEHOLDER

    assert original[0].content[0].type == "data"


def test_openai_formatter_normalizes_on_copy() -> None:
    _assert_request_time_stripped(OpenAIChatFormatter)


def test_anthropic_formatter_normalizes_on_copy() -> None:
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

    _assert_request_time_stripped(AnthropicChatFormatter)


def test_gemini_formatter_normalizes_on_copy() -> None:
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

    _assert_request_time_stripped(GeminiChatFormatter)


def test_multimodal_support_preserves_media() -> None:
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


def test_force_strip_media_flag_overrides_multimodal_support() -> None:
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
    text = normalized[0].content[0].text
    assert "demo.png" in text or text == MEDIA_UNSUPPORTED_PLACEHOLDER


@pytest.mark.asyncio
async def test_anthropic_dedup_uses_complete_media_content() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    first = _base64_data_block("image/png", b"version-one")
    second = _base64_data_block("image/png", b"version-two")
    msg = Msg(name="user", role="user", content=[first, second])

    formatted = await formatter.format([msg])

    content = formatted[0]["content"]
    assert [item["type"] for item in content] == ["image", "image"]
    assert formatter._qwenpaw_last_wire_media_count == 2


@pytest.mark.asyncio
async def test_anthropic_dedup_omits_identical_media() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    first = _base64_data_block("image/png", b"same-version")
    second = _base64_data_block("image/png", b"same-version")
    msg = Msg(name="user", role="user", content=[first, second])

    formatted = await formatter.format([msg])

    content = formatted[0]["content"]
    assert [item["type"] for item in content] == ["image", "text"]
    assert "omitted" in content[1]["text"]
    assert formatter._qwenpaw_last_wire_media_count == 1


@pytest.mark.asyncio
async def test_memory_image_preview_fits_cap_without_modifying_original(
    monkeypatch,
):
    monkeypatch.delenv("QWENPAW_MAX_IMAGE_PIXELS", raising=False)
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(
        max_bytes=1024,
        resize_images_to_max_bytes=True,
    )
    original_bytes = _png_bytes((1000, 1000))
    original = _base64_data_block("image/png", original_bytes)
    message = Msg(name="user", role="user", content=[original])

    formatted = await formatter.format([message])

    image_url = formatted[0]["content"][0]["image_url"]["url"]
    preview_bytes = base64.b64decode(image_url.split(",", 1)[1])
    assert len(preview_bytes) <= formatter.max_bytes
    with Image.open(BytesIO(preview_bytes)) as preview:
        assert preview.width < 1000
    assert base64.b64decode(original.source.data) == original_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["url", "file"])
@pytest.mark.parametrize(
    "base_formatter",
    [
        _CappingOpenAIFormatter,
        _CappingAnthropicFormatter,
        _CappingGeminiFormatter,
        _CappingDashScopeFormatter,
    ],
)
async def test_memory_url_images_fit_inline_cap(
    monkeypatch,
    tmp_path,
    source,
    base_formatter,
):
    """Fit downloaded/local originals before capping, for every image API."""
    monkeypatch.delenv("QWENPAW_MAX_IMAGE_PIXELS", raising=False)
    original_bytes = _png_bytes((1000, 1000), compress_level=0)
    _mock_remote_media(monkeypatch, original_bytes)
    if source == "file":
        path = tmp_path / "large.png"
        path.write_bytes(original_bytes)
        url = path.as_uri()
    else:
        url = "https://example.com/large.png"
    formatter = model_factory._create_file_block_support_formatter(
        base_formatter,
    )(
        resize_images_to_max_bytes=True,
    )
    message = Msg(
        name="user",
        role="user",
        content=[_data_block("image/png", url)],
    )
    original = message.model_dump(mode="json")

    wire = await formatter.format([message])

    assert len(original_bytes) > formatter.max_bytes
    assert formatter._qwenpaw_last_wire_media_count == 1
    assert "omitted" not in json.dumps(wire)
    assert message.model_dump(mode="json") == original
    if source == "file":
        assert path.read_bytes() == original_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("too_large", [False, True])
async def test_memory_url_images_fail_explicitly_when_unusable(
    monkeypatch,
    too_large,
):
    """Animated images and inputs beyond the read bound cannot disappear."""
    output = BytesIO()
    Image.new("RGB", (32, 32), "red").save(
        output,
        format="GIF",
        save_all=True,
        append_images=[Image.new("RGB", (32, 32), "blue")],
    )
    raw = output.getvalue()
    headers = (
        {"content-length": str(model_factory.MAX_SNAPSHOT_IMAGE_BYTES + 1)}
        if too_large
        else {}
    )
    _mock_remote_media(monkeypatch, raw, headers=headers)
    formatter = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )(max_bytes=100, resize_images_to_max_bytes=True)
    message = Msg(
        name="user",
        role="user",
        content=[
            _data_block("image/gif", "https://example.com/animated.gif"),
        ],
    )
    with pytest.raises(
        ValueError,
        match="preparation limit" if too_large else "[Aa]nimated",
    ):
        await formatter.format([message])


@pytest.mark.asyncio
async def test_request_time_image_resize_preserves_original(
    monkeypatch,
) -> None:
    monkeypatch.setenv("QWENPAW_MAX_IMAGE_PIXELS", "1250")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    original = _base64_data_block("image/png", _png_bytes((100, 50)))
    msg = Msg(name="user", role="user", content=[original])

    formatted = await formatter.format([msg])

    image_url = formatted[0]["content"][0]["image_url"]["url"]
    resized_data = image_url.split(",", 1)[1]
    with Image.open(BytesIO(base64.b64decode(resized_data))) as resized:
        assert resized.size == (50, 25)
    with Image.open(
        BytesIO(base64.b64decode(original.source.data)),
    ) as untouched:
        assert untouched.size == (100, 50)


@pytest.mark.asyncio
async def test_request_time_image_resize_applies_exif_orientation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("QWENPAW_MAX_IMAGE_PIXELS", "2400")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    original_bytes = _oriented_jpeg_bytes((120, 80), 6)
    original = _base64_data_block("image/jpeg", original_bytes)
    msg = Msg(name="user", role="user", content=[original])

    formatted = await formatter.format([msg])

    image_url = formatted[0]["content"][0]["image_url"]["url"]
    resized_data = image_url.split(",", 1)[1]
    with Image.open(BytesIO(base64.b64decode(resized_data))) as resized:
        assert {
            "display_size": ImageOps.exif_transpose(resized).size,
            "orientation": resized.getexif().get(274),
        } == {
            "display_size": (40, 60),
            "orientation": None,
        }
    with Image.open(
        BytesIO(base64.b64decode(original.source.data)),
    ) as untouched:
        assert {
            "display_size": ImageOps.exif_transpose(untouched).size,
            "orientation": untouched.getexif().get(274),
            "bytes": original.source.data,
        } == {
            "display_size": (80, 120),
            "orientation": 6,
            "bytes": base64.b64encode(original_bytes).decode("ascii"),
        }


@pytest.mark.asyncio
async def test_resize_failure_preserves_media_dedup_context(
    monkeypatch,
) -> None:
    monkeypatch.setenv("QWENPAW_MAX_IMAGE_PIXELS", "invalid")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    previous_context = {"existing-media"}
    outer_token = model_factory._FORMATTER_SEEN_MEDIA_KEYS.set(
        previous_context,
    )
    msg = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="hello")],
    )

    try:
        with pytest.raises(
            ValueError,
            match="QWENPAW_MAX_IMAGE_PIXELS must be zero or a positive",
        ):
            await formatter.format([msg])

        assert model_factory._FORMATTER_SEEN_MEDIA_KEYS.get() is (
            previous_context
        )
    finally:
        model_factory._FORMATTER_SEEN_MEDIA_KEYS.reset(outer_token)


@pytest.mark.asyncio
async def test_formatter_resets_wire_media_count_before_failure(
    monkeypatch,
) -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    valid = Msg(
        name="user",
        role="user",
        content=[_base64_data_block("image/png", b"valid")],
    )
    await formatter.format([valid])
    assert formatter._qwenpaw_last_wire_media_count == 1

    async def fail_format(_self, _msgs):
        raise RuntimeError("formatter failed")

    monkeypatch.setattr(_CappingAnthropicFormatter, "format", fail_format)
    with pytest.raises(RuntimeError, match="formatter failed"):
        await formatter.format([valid])

    assert formatter._qwenpaw_last_wire_media_count == 0


@pytest.mark.asyncio
async def test_dashscope_audio_strip_flag_preserves_other_media() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingDashScopeFormatter,
    )
    formatter = formatter_class()
    audio_block = _base64_data_block("audio/mpeg", b"audio")
    msg = Msg(
        name="user",
        role="user",
        content=[
            TextBlock(text="Mixed media"),
            _base64_data_block("image/png", b"image"),
            audio_block,
            _base64_data_block("video/mp4", b"video"),
        ],
    )
    original = msg.model_dump(mode="json")

    first_request = await formatter.format([msg])

    assert [block["type"] for block in first_request[0]["content"]] == [
        "text",
        "image_url",
        "input_audio",
        "video_url",
    ]
    assert first_request[0]["content"][2] == {
        "type": "input_audio",
        "input_audio": {
            "data": (f"data:audio/mpeg;base64,{audio_block.source.data}"),
            "format": "mp3",
        },
    }
    assert formatter._qwenpaw_last_wire_media_count == 3
    assert formatter._qwenpaw_last_wire_audio_count == 1

    formatter._qwenpaw_force_strip_audio = True
    retry_request = await formatter.format([msg])

    # Fork: the stripped audio leaves a text note in its place (the agent
    # should know something was there) instead of vanishing.
    assert [block["type"] for block in retry_request[0]["content"]] == [
        "text",
        "image_url",
        "text",
        "video_url",
    ]
    assert formatter._qwenpaw_last_wire_media_count == 2
    assert formatter._qwenpaw_last_wire_audio_count == 0
    assert msg.model_dump(mode="json") == original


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


def test_anthropic_flag_detected() -> None:
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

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


def test_gemini_flag_detected() -> None:
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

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
async def test_openai_formatter_omits_thinking_without_mutation() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(relay_reasoning_content=True)
    old_thought = ThinkingBlock(thinking="old reasoning")
    new_thought = ThinkingBlock(thinking="new reasoning")
    formatter._qwenpaw_omit_thinking_ids = {old_thought.id}
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            old_thought,
            ToolCallBlock(id="call_1", name="first", input="{}"),
            ToolResultBlock(
                id="call_1",
                name="first",
                output=[TextBlock(text="result")],
                state=ToolResultState.SUCCESS,
            ),
            new_thought,
            TextBlock(text="done"),
        ],
    )

    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert "reasoning_content" not in assistant_messages[0]
    assert assistant_messages[1]["reasoning_content"] == "new reasoning"
    assert old_thought.thinking == "old reasoning"


@pytest.mark.parametrize(
    ("provider_id", "model_id"),
    [
        ("deepseek", None),
        ("openrouter", "deepseek/deepseek-reasoner"),
    ],
)
@pytest.mark.asyncio
async def test_deepseek_formatter_preserves_exact_reasoning(
    provider_id: str,
    model_id: str | None,
) -> None:
    """DeepSeek tool-call history must never use thinking omission."""
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
        provider_id=provider_id,
        model_id=model_id,
    )
    formatter = formatter_class(relay_reasoning_content=True)
    thought = ThinkingBlock(thinking="must be replayed exactly")
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            thought,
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

    assert formatter.set_thinking_omit_ids({thought.id}) is False
    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert assistant_messages[0]["reasoning_content"] == (
        "must be replayed exactly"
    )
    assert formatter._qwenpaw_omit_thinking_ids == set()
    assert thought.thinking == "must be replayed exactly"


@pytest.mark.asyncio
async def test_required_reasoning_rejects_thinking_omission() -> None:
    """A learned exact-replay requirement overrides prior fold state."""
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(relay_reasoning_content=True)
    thought = ThinkingBlock(thinking="must remain available")

    assert formatter.set_thinking_omit_ids({thought.id}) is True
    formatter._qwenpaw_require_reasoning_content = True
    assert formatter.set_thinking_omit_ids({thought.id}) is False

    formatted = await formatter.format(
        [
            Msg(
                name="assistant",
                role="assistant",
                content=[thought, TextBlock(text="done")],
            ),
        ],
    )

    assert formatted[0]["reasoning_content"] == "must remain available"
    assert formatter._qwenpaw_omit_thinking_ids == set()


@pytest.mark.asyncio
async def test_anthropic_formatter_preserves_native_thinking() -> None:
    """Request-time elision must not alter signed Anthropic thinking."""
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    thought = ThinkingBlock(
        thinking="native reasoning",
        signature="signature-abc",
    )
    formatter._qwenpaw_omit_thinking_ids = {thought.id}
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[thought, TextBlock(text="done")],
    )

    formatted = await formatter.format([msg])

    thinking = formatted[0]["content"][0]
    assert thinking == {
        "type": "thinking",
        "thinking": "native reasoning",
        "signature": "signature-abc",
    }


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
async def test_required_reasoning_preserves_real_and_fills_missing() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(
        relay_reasoning_content=True,
    )
    formatter._qwenpaw_require_reasoning_content = True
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
    assert [item.get("reasoning_content") for item in assistant_messages] == [
        "tool reasoning",
        " ",
    ]


@pytest.mark.asyncio
async def test_required_reasoning_overrides_disabled_relay() -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(
        relay_reasoning_content=False,
    )
    formatter._qwenpaw_require_reasoning_content = True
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
    assert assistant_messages[0]["reasoning_content"] == "private reasoning"


@pytest.mark.asyncio
async def test_required_reasoning_falls_back_when_alignment_mismatches(
    monkeypatch,
) -> None:
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(
        relay_reasoning_content=True,
    )
    formatter._qwenpaw_require_reasoning_content = True
    monkeypatch.setattr(
        model_factory,
        "_reasoning_by_assistant_segment",
        lambda _blocks, _formatter: ["real reasoning", "extra segment"],
    )
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ThinkingBlock(thinking="real reasoning"),
            TextBlock(text="answer"),
        ],
    )

    formatted = await formatter.format([msg])

    assistant_messages = [
        item for item in formatted if item.get("role") == "assistant"
    ]
    assert assistant_messages[0]["reasoning_content"] == " "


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


@pytest.mark.asyncio
async def test_openai_formatter_relays_persisted_tool_call_extra() -> None:
    msg = _messages_with_extra_content()[0]
    persist_tool_call_extras(
        msg,
        {
            "call_ec": {
                "provider_id": "example",
                "extra_content": {"thought_signature": "signature-abc"},
            },
        },
    )
    # Exercise the session persistence boundary, not just the live Msg.
    restored = Msg.model_validate(msg.model_dump(mode="json"))
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
        provider_id="example",
    )

    formatted = await formatter_class().format([restored])

    tool_call = formatted[0]["tool_calls"][0]
    assert tool_call["id"] == "call_ec"
    assert tool_call["extra_content"] == {
        "thought_signature": "signature-abc",
    }


@pytest.mark.asyncio
async def test_openai_formatter_does_not_relay_other_provider_extra() -> None:
    msg = _messages_with_extra_content()[0]
    persist_tool_call_extras(
        msg,
        {
            "call_ec": {
                "provider_id": "source-provider",
                "extra_content": {"thought_signature": "signature-abc"},
            },
        },
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
        provider_id="target-provider",
    )

    formatted = await formatter_class().format([msg])

    assert "extra_content" not in formatted[0]["tool_calls"][0]


@pytest.mark.asyncio
async def test_openai_formatter_isolates_reused_ids_between_requests() -> None:
    first = _messages_with_extra_content()[0]
    second = _messages_with_extra_content()[0]
    persist_tool_call_extras(
        first,
        {
            "call_ec": {
                "provider_id": "example",
                "extra_content": {"thought_signature": "signature-1"},
            },
        },
    )
    persist_tool_call_extras(
        second,
        {
            "call_ec": {
                "provider_id": "example",
                "extra_content": {"thought_signature": "signature-2"},
            },
        },
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
        provider_id="example",
    )

    formatter = formatter_class()
    formatted_first = await formatter.format([first])
    formatted_second = await formatter.format([second])

    first_call = formatted_first[0]["tool_calls"][0]
    second_call = formatted_second[0]["tool_calls"][0]
    relayed = [
        first_call["extra_content"]["thought_signature"],
        second_call["extra_content"]["thought_signature"],
    ]
    assert relayed == ["signature-1", "signature-2"]


def test_openai_formatter_strips_extra_content() -> None:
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


def test_anthropic_formatter_strips_extra_content() -> None:
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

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


def test_gemini_formatter_preserves_extra_content() -> None:
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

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


def test_extra_content_original_preserved() -> None:
    msgs = _messages_with_extra_content()
    original_dict = msgs[0].to_dict()

    model_factory._normalize_messages_for_formatter(
        msgs,
        OpenAIChatFormatter,
        SimpleNamespace(),
    )

    assert msgs[0].to_dict() == original_dict


# -----------------------------------------------------------------
# _fixup_media_list: normalize local file URIs for DataBlock
# -----------------------------------------------------------------


def test_datablock_windows_file_uri_preserved(
    monkeypatch,
) -> None:
    """Windows paths must remain local file URIs."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block("image/png", "file:///C:/Temp/x.png")
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "file://C:/Temp/x.png"


def test_datablock_unix_file_uri_preserved(
    monkeypatch,
) -> None:
    """Unix paths must remain local file URIs."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block("image/png", "file:///tmp/demo.png")
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "file:///tmp/demo.png"


def test_datablock_percent_encoded_uri_resolved(
    monkeypatch,
) -> None:
    """Percent-encoded paths must be decoded without losing the scheme."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block(
        "image/png",
        "file:///tmp/%E4%B8%AD%E6%96%87.png",
    )
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "file:///tmp/中文.png"


def test_datablock_unc_file_uri_preserved(
    monkeypatch,
) -> None:
    """UNC paths must remain local file URIs."""
    monkeypatch.setattr("os.path.exists", lambda p: True)

    block = _data_block(
        "image/png",
        "file://server/share/x.png",
    )
    items: list = [block]
    model_factory._fixup_media_list(items)

    assert items[0].source.url == "file:////server/share/x.png"


@pytest.mark.asyncio
async def test_openai_local_pdf_uses_file_uri_without_http_download(
    tmp_path,
    monkeypatch,
) -> None:
    """A local PDF must be read from disk instead of passed to requests."""
    pdf_path = tmp_path / "hello.pdf"
    pdf_bytes = b"%PDF-1.4\n%%EOF"
    pdf_path.write_bytes(pdf_bytes)

    def fail_http_download(*_args, **_kwargs):
        raise AssertionError("Local PDF must not use requests.get")

    monkeypatch.setattr(
        "agentscope.formatter._openai_formatter.requests.get",
        fail_http_download,
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="user",
        role="user",
        content=[
            DataBlock(
                source=URLSource(
                    url=f"file://{pdf_path}",
                    media_type="application/pdf",
                ),
                name="hello.pdf",
            ),
        ],
    )

    formatted = await formatter.format([msg])

    encoded = base64.b64encode(pdf_bytes).decode("ascii")
    assert formatted == [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "hello.pdf",
                        "file_data": (
                            f"data:application/pdf;base64,{encoded}"
                        ),
                    },
                },
            ],
        },
    ]


@pytest.mark.asyncio
async def test_local_video_preparation_does_not_block_event_loop(
    tmp_path,
    monkeypatch,
) -> None:
    """Local media reads must run outside the formatter event loop."""
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    entered = threading.Event()
    release = threading.Event()
    original_reader = model_factory._read_local_media

    def blocking_reader(path: str, max_bytes: int = 0):
        entered.set()
        release.wait(timeout=2)
        return original_reader(path, max_bytes)

    monkeypatch.setattr(
        model_factory,
        "_read_local_media",
        blocking_reader,
    )
    user_msg = Msg(
        name="user",
        role="user",
        content=[
            _data_block("video/mp4", f"file://{video_path}"),
        ],
    )
    tool_msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(
                id="call_1",
                name="view_video",
                input="{}",
            ),
            ToolResultBlock(
                id="call_1",
                name="view_video",
                output=[
                    _data_block("video/mp4", f"file://{video_path}"),
                ],
                state=ToolResultState.SUCCESS,
            ),
        ],
    )
    preparation = asyncio.create_task(
        model_factory._prepare_media_sources(
            [user_msg, tool_msg],
            _CappingOpenAIFormatter,
            include_hint_videos=True,
        ),
    )
    await asyncio.wait_for(asyncio.to_thread(entered.wait), timeout=1)

    ticks = 0
    deadline = asyncio.get_running_loop().time() + 0.05
    while asyncio.get_running_loop().time() < deadline:
        ticks += 1
        await asyncio.sleep(0)

    release.set()
    await preparation

    assert ticks > 0
    assert user_msg.content[0].source.data == "dmlkZW8="


@pytest.mark.asyncio
async def test_remote_media_preparation_does_not_block_event_loop(
    monkeypatch,
) -> None:
    """Remote downloads are awaited before in-memory wire formatting."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed_download(_url: str, _max_bytes: int):
        entered.set()
        await release.wait()
        return model_factory._LocalMediaRead(True, 5, "aW1hZ2U=")

    monkeypatch.setattr(
        model_factory,
        "_download_remote_media",
        delayed_download,
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    formatting = asyncio.create_task(
        formatter.format(
            [
                Msg(
                    name="user",
                    role="user",
                    content=[
                        _data_block(
                            "image/png",
                            "https://example.com/image.png",
                        ),
                    ],
                ),
            ],
        ),
    )
    await asyncio.wait_for(entered.wait(), timeout=1)

    ticks = 0
    deadline = asyncio.get_running_loop().time() + 0.05
    while asyncio.get_running_loop().time() < deadline:
        ticks += 1
        await asyncio.sleep(0)

    release.set()
    formatted = await formatting

    assert ticks > 0
    assert formatted[0]["content"][0]["source"]["data"] == "aW1hZ2U="


@pytest.mark.asyncio
async def test_concurrent_media_preparation_is_request_local(
    monkeypatch,
) -> None:
    """Concurrent formatter calls keep downloaded media isolated."""

    async def fake_download(url: str, _max_bytes: int):
        await asyncio.sleep(0)
        encoded = "Zmlyc3Q=" if "first" in url else "c2Vjb25k"
        return model_factory._LocalMediaRead(True, 6, encoded)

    monkeypatch.setattr(
        model_factory,
        "_download_remote_media",
        fake_download,
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()

    async def format_url(url: str):
        return await formatter.format(
            [
                Msg(
                    name="user",
                    role="user",
                    content=[_data_block("image/png", url)],
                ),
            ],
        )

    first, second = await asyncio.gather(
        format_url("https://example.com/first.png"),
        format_url("https://example.com/second.png"),
    )

    assert first[0]["content"][0]["source"]["data"] == "Zmlyc3Q="
    assert second[0]["content"][0]["source"]["data"] == "c2Vjb25k"


@pytest.mark.asyncio
async def test_remote_media_preparation_propagates_cancellation(
    monkeypatch,
) -> None:
    """Cancelling a formatter call also cancels its remote download."""
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def pending_download(_url: str, _max_bytes: int):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(
        model_factory,
        "_download_remote_media",
        pending_download,
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    formatting = asyncio.create_task(
        formatter.format(
            [
                Msg(
                    name="user",
                    role="user",
                    content=[
                        _data_block(
                            "image/png",
                            "https://example.com/pending.png",
                        ),
                    ],
                ),
            ],
        ),
    )
    await asyncio.wait_for(entered.wait(), timeout=1)

    formatting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await formatting
    await asyncio.wait_for(cancelled.wait(), timeout=1)


@pytest.mark.asyncio
async def test_remote_media_download_rejects_reported_oversize(
    monkeypatch,
) -> None:
    """Reject oversized remote media before consuming its response body."""
    body_read = False

    class TrackingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal body_read
            body_read = True
            yield b"oversized"

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-length": "10"},
            stream=TrackingStream(),
            request=request,
        ),
    )
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        model_factory.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(
            transport=transport,
            **kwargs,
        ),
    )

    prepared = await model_factory._download_remote_media(
        "https://example.com/image.png",
        5,
    )

    assert prepared == model_factory._LocalMediaRead(True, 10, None)
    assert not body_read


@pytest.mark.asyncio
async def test_remote_media_download_caps_chunked_response(
    monkeypatch,
) -> None:
    """Stop a remote download when streamed bytes cross the limit."""

    class ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"123"
            yield b"456"

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            stream=ChunkedStream(),
            request=request,
        ),
    )
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        model_factory.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(
            transport=transport,
            **kwargs,
        ),
    )

    prepared = await model_factory._download_remote_media(
        "https://example.com/image.png",
        5,
    )

    assert prepared.exists
    assert prepared.size > 5
    assert prepared.encoded is None


@pytest.mark.asyncio
async def test_remote_media_oversize_becomes_placeholder(
    monkeypatch,
) -> None:
    """Replace oversized remote media before downstream formatting."""

    async def oversized_download(_url: str, max_bytes: int):
        return model_factory._LocalMediaRead(
            True,
            max_bytes + 1,
            None,
        )

    monkeypatch.setattr(
        model_factory,
        "_download_remote_media",
        oversized_download,
    )
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class(max_bytes=5)

    formatted = await formatter.format(
        [
            Msg(
                name="user",
                role="user",
                content=[
                    _data_block(
                        "image/png",
                        "https://example.com/image.png",
                    ),
                ],
            ),
        ],
    )

    assert "remote media is 6 bytes" in formatted[0]["content"][0]["text"]


@pytest.mark.asyncio
async def test_formatter_base_call_does_not_block_event_loop() -> None:
    """Base formatter runs on the event loop after media preparation."""
    observed_loop = None

    class BlockingFormatter(OpenAIChatFormatter):
        """Formatter that records the loop used for wire formatting."""

        async def format(self, _msgs):
            nonlocal observed_loop
            observed_loop = asyncio.get_running_loop()
            return [{"role": "user", "content": "formatted"}]

    formatter_class = model_factory._create_file_block_support_formatter(
        BlockingFormatter,
    )
    formatter = formatter_class()
    loop = asyncio.get_running_loop()
    formatted = await formatter.format(
        [Msg(name="user", role="user", content=[TextBlock(text="hello")])],
    )
    assert observed_loop is loop
    assert formatted == [{"role": "user", "content": "formatted"}]


@pytest.mark.asyncio
async def test_openai_formatter_uses_prepared_local_video(
    tmp_path,
) -> None:
    """The formatter must consume local video data prepared off-thread."""
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="user",
        role="user",
        content=[
            _data_block("video/mp4", f"file://{video_path}"),
        ],
    )

    formatted = await formatter.format([msg])

    video_items = [
        item
        for message in formatted
        for item in message.get("content") or []
        if isinstance(item, dict) and item.get("type") == "video_url"
    ]
    assert len(video_items) == 1
    assert video_items[0]["video_url"]["url"].startswith(
        "data:video/mp4;base64,",
    )


@pytest.mark.asyncio
async def test_formatter_applies_custom_local_media_limit(
    tmp_path,
) -> None:
    """The async preparation stage honors formatter-specific media caps."""
    image_path = tmp_path / "large.png"
    image_path.write_bytes(b"image")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class(max_bytes=4)
    msg = Msg(
        name="user",
        role="user",
        content=[
            _data_block("image/png", f"file://{image_path}"),
        ],
    )

    formatted = await formatter.format([msg])

    item = formatted[0]["content"][0]
    assert item["type"] == "text"
    assert "exceeds inline limit of 4 bytes" in item["text"]


@pytest.mark.asyncio
async def test_anthropic_hint_uses_prepared_local_video(
    tmp_path,
    monkeypatch,
) -> None:
    """Anthropic must preserve local videos nested in a HintBlock."""
    if AnthropicChatFormatter is None:
        pytest.skip("AnthropicChatFormatter not available")

    original_reader = model_factory._read_local_media
    worker_reads: list[str] = []

    def counted_reader(path: str, max_bytes: int = 0):
        worker_reads.append(path)
        return original_reader(path, max_bytes)

    monkeypatch.setattr(
        model_factory,
        "_read_local_media",
        counted_reader,
    )
    video_path = tmp_path / "hint-clip.mp4"
    video_path.write_bytes(b"video")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            HintBlock(
                hint=[
                    _data_block("video/mp4", f"file://{video_path}"),
                ],
            ),
        ],
    )

    formatted = await formatter.format([msg])

    video_items = [
        item
        for message in formatted
        for item in message.get("content") or []
        if isinstance(item, dict) and item.get("type") == "video"
    ]
    assert len(video_items) == 1
    assert video_items[0]["source"]["type"] == "base64"
    assert video_items[0]["source"]["data"] == "dmlkZW8="
    assert len(worker_reads) == 1


@pytest.mark.asyncio
async def test_dashscope_hint_prepares_local_video_once(
    tmp_path,
    monkeypatch,
) -> None:
    """DashScope hint videos are prepared once before wire formatting."""

    original_reader = model_factory._read_local_media
    reads: list[str] = []

    def counted_reader(path: str, max_bytes: int = 0):
        reads.append(path)
        return original_reader(path, max_bytes)

    monkeypatch.setattr(
        model_factory,
        "_read_local_media",
        counted_reader,
    )
    video_path = tmp_path / "dashscope-hint-clip.mp4"
    video_path.write_bytes(b"video")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingDashScopeFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            HintBlock(
                hint=[
                    _data_block("video/mp4", f"file://{video_path}"),
                ],
            ),
        ],
    )

    formatted = await formatter.format([msg])

    video_item = formatted[0]["content"][0]
    assert video_item["type"] == "video_url"
    assert video_item["video_url"]["url"].startswith(
        "data:video/mp4;base64,",
    )
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_openai_hint_skips_local_video_preparation(
    tmp_path,
    monkeypatch,
) -> None:
    """OpenAI must not pre-read a HintBlock video it will discard."""

    def unexpected_reader(path: str):
        raise AssertionError(f"unexpected worker-thread read: {path}")

    monkeypatch.setattr(
        model_factory,
        "_read_local_media",
        unexpected_reader,
    )
    video_path = tmp_path / "openai-hint-clip.mp4"
    video_path.write_bytes(b"video")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            HintBlock(
                hint=[
                    _data_block("video/mp4", f"file://{video_path}"),
                ],
            ),
        ],
    )

    formatted = await formatter.format([msg])

    assert formatted == []


@pytest.mark.asyncio
async def test_openai_hint_prepares_supported_local_media(
    tmp_path,
    monkeypatch,
) -> None:
    """Supported OpenAI hint media is prepared exactly once."""
    original_reader = model_factory._read_local_media
    reads: list[str] = []

    def counted_reader(path: str, max_bytes: int = 0):
        reads.append(path)
        return original_reader(path, max_bytes)

    monkeypatch.setattr(
        model_factory,
        "_read_local_media",
        counted_reader,
    )
    image_path = tmp_path / "openai-hint.png"
    image_path.write_bytes(b"image")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingOpenAIFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            HintBlock(
                hint=[
                    _data_block("image/png", f"file://{image_path}"),
                ],
            ),
        ],
    )

    formatted = await formatter.format([msg])

    image_item = formatted[0]["content"][0]
    assert image_item["type"] == "image_url"
    assert image_item["image_url"]["url"].startswith(
        "data:image/png;base64,",
    )
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_gemini_formatter_prepares_local_video_once(
    tmp_path,
    monkeypatch,
) -> None:
    """Gemini media is prepared before its in-memory formatter call."""
    if GeminiChatFormatter is None:
        pytest.skip("GeminiChatFormatter not available")

    original_reader = model_factory._read_local_media
    reads: list[str] = []

    def counted_reader(path: str, max_bytes: int = 0):
        reads.append(path)
        return original_reader(path, max_bytes)

    monkeypatch.setattr(
        model_factory,
        "_read_local_media",
        counted_reader,
    )
    video_path = tmp_path / "gemini-clip.mp4"
    video_path.write_bytes(b"video")
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingGeminiFormatter,
    )
    formatter = formatter_class()
    msg = Msg(
        name="user",
        role="user",
        content=[
            _data_block("video/mp4", f"file://{video_path}"),
        ],
    )

    formatted = await formatter.format([msg])

    assert formatted[0]["parts"][0]["inline_data"]["data"] == "dmlkZW8="
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_openai_formatter_promotes_prepared_tool_video(
    tmp_path,
) -> None:
    """Tool-result video promotion must use prepared media data."""
    video_path = tmp_path / "tool-clip.mp4"
    video_path.write_bytes(b"video")
    msg = SimpleNamespace(
        content=[
            {
                "type": "tool_result",
                "id": "call_1",
                "name": "view_video",
                "output": [
                    {
                        "type": "video",
                        "source": {
                            "type": "url",
                            "url": f"file://{video_path}",
                            "media_type": "video/mp4",
                        },
                    },
                ],
            },
        ],
    )
    await model_factory._prepare_media_sources(
        [msg],
        _CappingOpenAIFormatter,
        include_hint_videos=True,
    )
    formatted = model_factory._promote_tool_result_videos(
        [msg],
        [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "tool output",
            },
        ],
    )

    video_items = [
        item
        for message in formatted
        for item in message.get("content") or []
        if isinstance(item, dict) and item.get("type") == "video_url"
    ]
    assert len(video_items) == 1
    assert video_items[0]["video_url"]["url"].startswith(
        "data:video/mp4;base64,",
    )


def _distinct_small_pngs(count: int) -> list:
    # Distinct sizes so Anthropic media dedup keeps every image.
    return [
        _base64_data_block("image/png", _png_bytes((8 + i, 8)))
        for i in range(count)
    ]


async def _format_with(formatter_base, blocks: list) -> list:
    formatter_class = model_factory._create_file_block_support_formatter(
        formatter_base,
    )
    msg = Msg(name="user", role="user", content=blocks)
    return await formatter_class().format([msg])


def _anthropic_image_size(item: dict) -> tuple[int, int]:
    data = base64.b64decode(item["source"]["data"])
    with Image.open(BytesIO(data)) as image:
        return image.size


@pytest.mark.asyncio
async def test_anthropic_many_image_request_caps_each_dimension(
    monkeypatch,
) -> None:
    """Anthropic 400s a request with more than 20 images when any image
    side exceeds its many-image cap — and the oversized screenshot stays
    in history, so every later turn of the session fails too."""
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )
    monkeypatch.delenv("QWENPAW_MAX_IMAGE_PIXELS", raising=False)
    wide = _base64_data_block("image/png", _png_bytes((3415, 864)))
    blocks = _distinct_small_pngs(20) + [wide]

    formatted = await _format_with(_CappingAnthropicFormatter, blocks)

    images = [i for i in formatted[0]["content"] if i["type"] == "image"]
    assert len(images) == 21
    width, height = _anthropic_image_size(images[-1])
    assert max(width, height) == 3000
    assert width / height == pytest.approx(3415 / 864, rel=0.01)
    assert _anthropic_image_size(images[0]) == (8, 8)


@pytest.mark.asyncio
async def test_anthropic_few_image_request_keeps_full_resolution(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )
    monkeypatch.delenv("QWENPAW_MAX_IMAGE_PIXELS", raising=False)
    wide = _base64_data_block("image/png", _png_bytes((3415, 864)))
    blocks = _distinct_small_pngs(19) + [wide]

    formatted = await _format_with(_CappingAnthropicFormatter, blocks)

    images = [i for i in formatted[0]["content"] if i["type"] == "image"]
    assert _anthropic_image_size(images[-1]) == (3415, 864)


def _noise_png_block(seed: int, size: tuple[int, int]) -> DataBlock:
    # Random pixels so PNG compression cannot shrink the payload away.
    data = random.Random(seed).randbytes(size[0] * size[1] * 3)
    output = BytesIO()
    Image.frombytes("RGB", size, data).save(output, format="PNG")
    return _base64_data_block("image/png", output.getvalue())


def _b64_len(block: DataBlock) -> int:
    return len(block.source.data)


@pytest.fixture
def _media_budget_env(monkeypatch):
    monkeypatch.setattr(
        model_factory,
        "_supports_multimodal_for_current_model",
        lambda: True,
    )
    monkeypatch.delenv("QWENPAW_MAX_IMAGE_PIXELS", raising=False)


async def _format_turns(formatter_base, turns: list, **fields) -> list:
    """Format one user message per entry of *turns* (a request history)."""
    formatter_class = model_factory._create_file_block_support_formatter(
        formatter_base,
    )
    msgs = [
        Msg(name="user", role="user", content=list(blocks)) for blocks in turns
    ]
    return await formatter_class(**fields).format(msgs)


@pytest.mark.asyncio
async def test_anthropic_media_budget_drops_oldest_images_first(
    _media_budget_env,
) -> None:
    """Anthropic 413s a request body over 32 MB; a screenshot-heavy
    session crossed it and every turn replied "Internal error"."""
    blocks = [_noise_png_block(seed, (64, 64)) for seed in range(4)]
    # Room for the two newest images only.
    budget = _b64_len(blocks[2]) + _b64_len(blocks[3])

    formatted = await _format_turns(
        _CappingAnthropicFormatter,
        [blocks],
        max_request_media_bytes=budget,
    )

    content = formatted[0]["content"]
    assert content[0]["type"] == content[1]["type"] == "text"
    assert "size limit" in content[0]["text"]
    assert content[-1]["source"]["data"] == blocks[3].source.data
    kept = [i["source"]["data"] for i in content if i["type"] == "image"]
    assert sum(len(data) for data in kept) <= budget


@pytest.mark.asyncio
async def test_anthropic_media_under_budget_is_untouched(
    _media_budget_env,
) -> None:
    blocks = [_noise_png_block(seed, (64, 64)) for seed in range(4)]

    formatted = await _format_with(_CappingAnthropicFormatter, blocks)

    assert [item["type"] for item in formatted[0]["content"]] == [
        "image",
    ] * 4


@pytest.mark.asyncio
async def test_openai_compatible_media_budget_drops_oldest_images_first(
    _media_budget_env,
) -> None:
    """agy-rrp rejects a chat body over its byte cap, and every turn
    resends all media in history (inlined, since it refuses image URLs),
    so a screenshot-heavy Gemini session would fail on every turn."""
    blocks = [_noise_png_block(seed, (64, 64)) for seed in range(4)]
    budget = _b64_len(blocks[2]) + _b64_len(blocks[3])

    formatted = await _format_turns(
        _CappingOpenAIFormatter,
        [blocks],
        max_request_media_bytes=budget,
    )

    content = formatted[0]["content"]
    assert content[0]["type"] == content[1]["type"] == "text"
    assert "size limit" in content[0]["text"]
    assert content[-1]["image_url"]["url"].endswith(blocks[3].source.data)


@pytest.mark.asyncio
async def test_media_budget_cut_holds_while_history_grows(
    _media_budget_env,
) -> None:
    """Prompt caching is a prefix match.  Dropping one more old image
    every turn would rewrite the start of the request each time, so the
    cut only moves after a quarter of the budget in new media arrives."""
    history = [_noise_png_block(seed, (64, 64)) for seed in range(8)]
    average = sum(_b64_len(block) for block in history) // len(history)
    budget = average * 9 // 2

    first = await _format_turns(
        _CappingAnthropicFormatter,
        [history],
        max_request_media_bytes=budget,
    )
    # Big enough that dropping exactly the excess would move the cut,
    # well short of a whole step.
    newer = _noise_png_block(100, (48, 48))
    second = await _format_turns(
        _CappingAnthropicFormatter,
        [history, [newer]],
        max_request_media_bytes=budget,
    )
    more = [_noise_png_block(seed, (64, 64)) for seed in (200, 201)]
    third = await _format_turns(
        _CappingAnthropicFormatter,
        [history, [newer], more],
        max_request_media_bytes=budget,
    )

    def dropped(formatted: list) -> int:
        return sum(item["type"] == "text" for item in formatted[0]["content"])

    # Consecutive user turns merge into one wire message; the earlier
    # turn's blocks must still render byte-identically at its start.
    earlier = first[0]["content"]
    assert dropped(first) > 0
    assert second[0]["content"][: len(earlier)] == earlier
    assert dropped(third) > dropped(first)


@pytest.mark.asyncio
async def test_anthropic_image_count_cap_drops_oldest_images(
    _media_budget_env,
    monkeypatch,
) -> None:
    """Anthropic rejects a request with more than 600 images."""
    monkeypatch.setattr(model_factory, "_ANTHROPIC_MAX_IMAGES", 4)
    blocks = [_noise_png_block(seed, (16, 16)) for seed in range(6)]

    formatted = await _format_with(_CappingAnthropicFormatter, blocks)

    assert [item["type"] for item in formatted[0]["content"]] == [
        "text",
        "text",
        "image",
        "image",
        "image",
        "image",
    ]


@pytest.mark.asyncio
async def test_zero_media_budget_disables_dropping(
    _media_budget_env,
) -> None:
    blocks = [_noise_png_block(seed, (64, 64)) for seed in range(4)]

    formatted = await _format_turns(
        _CappingOpenAIFormatter,
        [blocks],
        max_request_media_bytes=0,
    )

    assert [item["type"] for item in formatted[0]["content"]] == [
        "image_url",
    ] * 4


@pytest.mark.parametrize(
    ("provider_id", "dropped"),
    [("claude-oauth", 0), ("anthropic", 0), ("minimax", 2), (None, 2)],
)
@pytest.mark.asyncio
async def test_claude_api_gets_larger_default_media_budget(
    _media_budget_env,
    monkeypatch,
    provider_id,
    dropped,
) -> None:
    """The first-party Claude API raised its body limit from 32 MB to
    128 MB; Anthropic-compatible third parties keep the shared default."""
    blocks = [_noise_png_block(seed, (64, 64)) for seed in range(4)]
    total = sum(_b64_len(block) for block in blocks)
    monkeypatch.setattr(
        model_factory,
        "_DEFAULT_MEDIA_BUDGET_BYTES",
        _b64_len(blocks[2]) + _b64_len(blocks[3]),
    )
    monkeypatch.setattr(model_factory, "_CLAUDE_API_MEDIA_BUDGET_BYTES", total)
    formatter_class = model_factory._create_file_block_support_formatter(
        _CappingAnthropicFormatter,
        provider_id=provider_id,
    )

    formatted = await formatter_class().format(
        [Msg(name="user", role="user", content=blocks)],
    )

    types = [item["type"] for item in formatted[0]["content"]]
    assert types.count("text") == dropped
    assert types.count("image") == 4 - dropped


def test_provider_media_budget_reaches_its_formatter() -> None:
    from qwenpaw.providers.anthropic_provider import AnthropicProvider
    from qwenpaw.providers.openai_provider import OpenAIProvider

    agy = OpenAIProvider(
        id="agy",
        name="agy",
        base_url="http://gateway.local/v1",
        api_key="sk-test",
        chat_model="OpenAIChatModel",
        is_custom=True,
        max_request_media_bytes=90_000_000,
    )
    anthropic = AnthropicProvider(
        id="anthropic",
        name="Anthropic",
        base_url="https://mock-anthropic.local",
        api_key="ant-test",
        chat_model="AnthropicChatModel",
    )

    agy_model = agy.get_chat_model_instance("gemini-4-argon:high")
    anthropic_model = anthropic.get_chat_model_instance("claude-opus-5-5")

    assert agy_model.formatter.max_request_media_bytes == 90_000_000
    assert anthropic_model.formatter.max_request_media_bytes is None
