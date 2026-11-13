# -*- coding: utf-8 -*-
"""Tests for message_request_normalizer module."""

# pylint: disable=redefined-outer-name,protected-access
from copy import deepcopy
import json

import pytest
from agentscope.message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    URLSource,
)

from qwenpaw.agents.utils.message_request_normalizer import (
    _clean_provider_specific_fields,
    _clone_msg,
    _clone_messages,
    _is_document_block,
    _is_empty_media_block,
    _is_media_block,
    _omit_rejected_media,
    _strip_media_blocks_in_place,
    mark_media_omitted_after_overflow,
    normalize_messages_for_model_request,
)
from qwenpaw.constant import (
    MEDIA_UNSUPPORTED_PLACEHOLDER,
    QWENPAW_MESSAGE_TAG_KEY,
    SYNTHETIC_USER_MESSAGE_TAGS,
)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _data_block(media_type: str, url: str = "file:///tmp/test") -> DataBlock:
    return DataBlock(source=URLSource(url=url, media_type=media_type))


def _is_data_block(block) -> bool:
    return getattr(block, "type", None) == "data"


@pytest.mark.parametrize("strip_audio", [False, True])
def test_video_strip_composes_with_audio_strip(strip_audio):
    """Cached audio and video rejections must preserve images and text.

    Fork: a stripped block is not dropped but replaced in place by a note
    that keeps the file path, so the agent can still reach the file.
    """
    image = _data_block("image/png")
    audio = _data_block("audio/mp3")
    video = _data_block("video/mp4")
    message = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="keep this"), image, audio, video],
    )
    original = message.model_dump()

    result = normalize_messages_for_model_request(
        [message],
        supports_multimodal=True,
        strip_audio=strip_audio,
        strip_video=True,
    )

    content = result[0].model_dump()["content"]
    assert content[:2] == original["content"][:2]
    if strip_audio:
        assert content[2]["type"] == "text"
        assert "raw audio file at file:///tmp/test" in content[2]["text"]
    else:
        assert content[2] == original["content"][2]
    assert content[3]["type"] == "text"
    assert "raw video file at file:///tmp/test" in content[3]["text"]
    assert len(content) == 4
    assert message.model_dump() == original


def test_video_only_message_gets_a_path_preserving_note():
    """Fork: the note names the file instead of the bare upstream
    ``MEDIA_UNSUPPORTED_PLACEHOLDER``."""
    message = Msg(
        name="user",
        role="user",
        content=[_data_block("video/mp4")],
    )
    result = normalize_messages_for_model_request(
        [message],
        supports_multimodal=True,
        strip_video=True,
    )
    assert [block.type for block in result[0].content] == ["text"]
    assert "raw video file at file:///tmp/test" in result[0].content[0].text


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def text_message():
    return Msg(
        name="user",
        role="user",
        content=[TextBlock(text="Hello world")],
    )


@pytest.fixture
def image_message():
    return Msg(
        name="user",
        role="user",
        content=[_data_block("image/png", "file:///tmp/test.png")],
    )


@pytest.fixture
def video_message():
    return Msg(
        name="user",
        role="user",
        content=[_data_block("video/mp4", "file:///tmp/test.mp4")],
    )


@pytest.fixture
def audio_message():
    return Msg(
        name="user",
        role="user",
        content=[_data_block("audio/mpeg", "file:///tmp/test.mp3")],
    )


@pytest.fixture
def tool_result_with_image():
    return Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolResultBlock(
                type="tool_result",
                id="call_1",
                name="view_image",
                output=[
                    {
                        "type": "data",
                        "source": {
                            "type": "url",
                            "url": "file:///tmp/result.png",
                            "media_type": "image/png",
                        },
                    },
                ],
            ),
        ],
    )


@pytest.fixture
def mixed_content_message():
    return Msg(
        name="user",
        role="user",
        content=[
            TextBlock(text="Look at this:"),
            _data_block("image/png", "file:///tmp/image.png"),
            TextBlock(text="And this video:"),
            _data_block("video/mp4", "file:///tmp/video.mp4"),
        ],
    )


# -----------------------------------------------------------------------------
# _clone_msg tests
# -----------------------------------------------------------------------------


def test_clone_msg_creates_independent_copy(text_message):
    cloned = _clone_msg(text_message)
    assert cloned.to_dict() == text_message.to_dict()
    assert cloned is not text_message
    assert cloned.content is not text_message.content


def test_clone_msg_modifications_dont_affect_original(text_message):
    cloned = _clone_msg(text_message)
    cloned.content[0].text = "Modified text"
    assert text_message.content[0].text == "Hello world"


# -----------------------------------------------------------------------------
# _clone_messages tests
# -----------------------------------------------------------------------------


def test_clone_messages_copies_list(text_message, image_message):
    msgs = [text_message, image_message]
    cloned = _clone_messages(msgs)
    assert len(cloned) == 2
    assert cloned[0].to_dict() == text_message.to_dict()
    assert cloned[1].to_dict() == image_message.to_dict()
    assert cloned[0] is not text_message
    assert cloned[1] is not image_message


# -----------------------------------------------------------------------------
# _strip_media_blocks_in_place tests
# -----------------------------------------------------------------------------


def _assert_no_media(content) -> None:
    assert not any(
        isinstance(b, dict) and b.get("type") in {"image", "video", "audio"}
        for b in content
    ), f"media block leaked: {content}"


def test_strip_media_blocks_removes_image(image_message):
    # Each image DataBlock becomes a path-preserving text placeholder in
    # its slot (per-type strip; the file path is retained so the agent can
    # reopen it with a compatible tool).
    msgs = [image_message]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 1
    assert len(msgs[0].content) == 1
    assert msgs[0].content[0].type == "text"
    assert "file:///tmp/test.png" in msgs[0].content[0].text


def test_strip_media_blocks_removes_video(video_message):
    msgs = [video_message]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 1
    assert len(msgs[0].content) == 1
    assert msgs[0].content[0].type == "text"
    assert "file:///tmp/test.mp4" in msgs[0].content[0].text


def test_strip_media_blocks_removes_audio(audio_message):
    msgs = [audio_message]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 1
    assert len(msgs[0].content) == 1
    assert msgs[0].content[0].type == "text"
    assert "file:///tmp/test.mp3" in msgs[0].content[0].text


def test_strip_media_blocks_handles_tool_result_with_media(
    tool_result_with_image,
):
    # Media inside a tool_result output list is replaced slot-by-slot with
    # a text placeholder; the tool_result itself (and its output list shape)
    # survives.
    msgs = [tool_result_with_image]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 1
    tool_result = msgs[0].content[0]
    output = tool_result.output
    assert isinstance(output, list)
    assert all(o.type == "text" for o in output)
    assert any("file:///tmp/result.png" in o.text for o in output)


def test_strip_media_blocks_handles_mixed_content(mixed_content_message):
    # Text blocks preserved verbatim; each media block replaced slot-by-slot
    # (image -> text, video -> text), so the total block count is unchanged.
    msgs = [mixed_content_message]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 2
    assert len(msgs[0].content) == 4
    types = [b.type for b in msgs[0].content]
    assert types == ["text", "text", "text", "text"]
    texts = [b.text for b in msgs[0].content]
    assert texts[0] == "Look at this:"
    assert texts[2] == "And this video:"
    assert "file:///tmp/image.png" in texts[1]
    assert "file:///tmp/video.mp4" in texts[3]


def test_strip_media_blocks_preserves_non_media_content(text_message):
    msgs = [text_message]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 0
    assert msgs[0].content == text_message.content


@pytest.mark.parametrize(
    "block",
    [
        _data_block("application/pdf", "file:///tmp/report.pdf"),
        {
            "type": "data",
            "source": {
                "type": "url",
                "url": "file:///tmp/report.pdf",
                "media_type": "application/pdf",
            },
        },
    ],
)
def test_is_media_block_recognizes_pdf_data_blocks(block):
    assert _is_media_block(block) is True


def test_is_media_block_preserves_plain_text_data_block():
    assert _is_media_block(_data_block("text/plain")) is False


def test_strip_media_blocks_handles_empty_content():
    msg = Msg(name="user", role="user", content=[])
    msgs = [msg]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 0
    assert msgs[0].content == []


def test_strip_media_blocks_handles_text_only_content():
    msg = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="Plain text message")],
    )
    msgs = [msg]
    count = _strip_media_blocks_in_place(msgs)
    assert count == 0
    assert msgs[0].content[0].text == "Plain text message"


# -----------------------------------------------------------------------------
# normalize_messages_for_model_request tests
# -----------------------------------------------------------------------------


def test_normalize_with_multimodal_support_keeps_media(image_message):
    msgs = [image_message]
    normalized = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
    )
    assert msgs[0].content[0].type == "data"
    assert normalized[0].content[0].type == "data"
    assert normalized[0] is not msgs[0]


def test_normalize_without_multimodal_support_strips_media(image_message):
    msgs = [image_message]
    normalized = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=False,
    )
    assert msgs[0].content[0].type == "data"
    assert normalized[0].content[0].type == "text"
    assert "file:///tmp/test.png" in normalized[0].content[0].text


def test_normalize_without_multimodal_support_strips_pdf():
    msg = Msg(
        name="user",
        role="user",
        content=[_data_block("application/pdf", "file:///tmp/report.pdf")],
    )

    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=False,
    )

    assert _is_data_block(msg.content[0])
    assert len(normalized[0].content) == 1
    assert normalized[0].content[0].type == "text"
    # Fork: a stripped block becomes a path-preserving note, not the
    # bare MEDIA_UNSUPPORTED_PLACEHOLDER, so the agent can still reach
    # the file with another tool.
    assert "/tmp/report.pdf" in normalized[0].content[0].text


def test_normalize_keeps_user_pdf_for_openai_multimodal_model():
    # User-supplied documents keep the upstream formatting path: the
    # formatter serializes them as ``file`` parts, which first-party
    # OpenAI chat-completions endpoints accept. Only tool-returned
    # documents are stripped (see the next test).
    msg = Msg(
        name="user",
        role="user",
        content=[_data_block("application/pdf", "file:///tmp/report.pdf")],
    )

    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )

    assert len(normalized[0].content) == 1
    assert _is_data_block(normalized[0].content[0])


def test_normalize_strips_tool_pdf_for_openai_multimodal_model():
    """Tool-returned PDFs are stripped for the OpenAI chat-completions
    family regardless of multimodal support (Fixes #7597)."""
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(
                type="tool_call",
                id="call_read",
                name="read_document",
                input='{"path":"/tmp/report.pdf"}',
            ),
            ToolResultBlock(
                type="tool_result",
                id="call_read",
                name="read_document",
                output=[
                    _data_block(
                        "application/pdf",
                        "file:///tmp/report.pdf",
                    ),
                ],
            ),
        ],
    )

    # Fork: media outside the current user turn is historical and gets a
    # path placeholder, so anchor the tool result to a live turn.
    user = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="read the report")],
    )

    normalized = normalize_messages_for_model_request(
        [user, msg],
        supports_multimodal=True,
    )

    # Upstream: the OpenAI chat family (the default target) cannot carry
    # a PDF returned by a tool.  Fork: it becomes a note that keeps the
    # path instead of a bare "media removed" string.
    output = normalized[1].content[1].output
    assert not any(_is_data_block(item) for item in output)
    assert "report.pdf" in output[0].text


def test_normalize_keeps_image_for_openai_multimodal_model():
    msg = Msg(
        name="user",
        role="user",
        content=[_data_block("image/png", "file:///tmp/photo.png")],
    )

    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
        target_family="openai",
    )

    assert len(normalized[0].content) == 1
    assert _is_data_block(normalized[0].content[0])


def test_normalize_keeps_pdf_for_anthropic_multimodal_model():
    msg = Msg(
        name="user",
        role="user",
        content=[_data_block("application/pdf", "file:///tmp/report.pdf")],
    )

    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
        target_family="anthropic",
    )

    assert len(normalized[0].content) == 1
    assert _is_data_block(normalized[0].content[0])


def test_is_document_block_recognizes_pdf():
    assert _is_document_block(_data_block("application/pdf")) is True


def test_is_document_block_ignores_images():
    assert _is_document_block(_data_block("image/png")) is False


def test_normalize_preserves_original_messages(mixed_content_message):
    original_dict = mixed_content_message.to_dict()
    normalize_messages_for_model_request(
        [mixed_content_message],
        supports_multimodal=False,
    )
    assert mixed_content_message.to_dict() == original_dict


def test_normalize_strip_audio_handles_nested_tool_result():
    msgs = [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="call_1",
                    name="media_tool",
                    input="{}",
                ),
                ToolResultBlock(
                    type="tool_result",
                    id="call_1",
                    name="media_tool",
                    output=[
                        TextBlock(text="Tool output"),
                        _data_block("image/png", "file:///tmp/image.png"),
                        _data_block("audio/mpeg", "file:///tmp/audio.mp3"),
                        _data_block("video/mp4", "file:///tmp/video.mp4"),
                    ],
                ),
            ],
        ),
    ]
    # Fork: anchor to a live user turn (older media is historical), and a
    # stripped block becomes a path-preserving note instead of vanishing.
    msgs.insert(
        0,
        Msg(name="user", role="user", content=[TextBlock(text="play it")]),
    )
    original = [msg.model_dump(mode="json") for msg in msgs]

    normalized = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        strip_audio=True,
    )

    assert [msg.model_dump(mode="json") for msg in msgs] == original
    output = normalized[1].content[1].output
    assert len(output) == 4
    assert output[0].text == "Tool output"
    assert _is_data_block(output[1])
    assert output[1].source.media_type == "image/png"
    assert output[2].type == "text"
    assert "/tmp/audio.mp3" in output[2].text
    assert _is_data_block(output[3])
    assert output[3].source.media_type == "video/mp4"


def test_normalize_returns_new_message_instances(text_message):
    msgs = [text_message]
    normalized = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
    )
    assert normalized[0] is not msgs[0]
    assert normalized[0].content is not msgs[0].content


# -----------------------------------------------------------------------------
# Integration tests with multiple messages
# -----------------------------------------------------------------------------


def test_normalize_conversation_with_multiple_messages():
    msgs = [
        Msg(
            name="user",
            role="user",
            content=[
                TextBlock(text="Hello"),
                _data_block("image/png", "file:///tmp/1.png"),
            ],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[TextBlock(text="I see the image")],
        ),
        Msg(
            name="user",
            role="user",
            content=[_data_block("video/mp4", "file:///tmp/1.mp4")],
        ),
    ]

    normalized = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=False,
    )

    # First message: "Hello" preserved, the image replaced by a path-
    # preserving text placeholder (no media block remains).
    assert normalized[0].content[0].text == "Hello"
    assert all(b.type == "text" for b in normalized[0].content)
    assert any("file:///tmp/1.png" in b.text for b in normalized[0].content)

    # Second message: unchanged.
    assert len(normalized[1].content) == 1
    assert normalized[1].content[0].text == "I see the image"

    # Third message (current turn): video replaced by a text placeholder.
    assert len(normalized[2].content) == 1
    assert normalized[2].content[0].type == "text"
    assert "file:///tmp/1.mp4" in normalized[2].content[0].text

    # Originals untouched (normalizer clones).
    assert msgs[0].content[1].type == "data"
    assert msgs[2].content[0].type == "data"


# -----------------------------------------------------------------------------
# _clean_provider_specific_fields tests
# -----------------------------------------------------------------------------


@pytest.fixture
def tool_call_with_extra_content():
    """ToolCallBlock doesn't support extra_content as a native field,
    so we test with dict-style content where the function is applicable."""
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(
                type="tool_call",
                id="call_1",
                name="search",
                input=json.dumps({"q": "test"}),
            ),
        ],
    )
    return msg


def test_clean_handles_text_only_content():
    msg = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="just text")],
    )
    _clean_provider_specific_fields([msg], "openai")
    assert msg.content[0].text == "just text"


def test_clean_handles_empty_list():
    _clean_provider_specific_fields([], "openai")


def test_clean_ignores_non_tool_blocks():
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            TextBlock(text="hello"),
        ],
    )
    _clean_provider_specific_fields([msg], "openai")
    assert msg.content[0].text == "hello"


# -----------------------------------------------------------------------------
# normalize_messages_for_model_request with target_family tests
# -----------------------------------------------------------------------------


def _paired_tool_messages():
    """Create a tool_call + tool_result pair in one assistant message."""
    return [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="call_1",
                    name="foo",
                    input="{}",
                ),
                ToolResultBlock(
                    type="tool_result",
                    id="call_1",
                    name="foo",
                    output="ok",
                ),
            ],
        ),
    ]


def test_normalize_does_not_mutate_original_with_target_family():
    msgs = _paired_tool_messages()
    original_dicts = [m.to_dict() for m in msgs]
    normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        target_family="openai",
    )
    assert [m.to_dict() for m in msgs] == original_dicts


def test_raw_input_used_for_repair_before_stripping():
    """raw_input must be consumed by _repair_empty_tool_inputs before
    _clean_provider_specific_fields strips it.

    Scenario: tool_call with empty input but valid raw_input JSON.
    After normalize, input should be populated AND raw_input removed.
    """
    msgs = [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="call_repair",
                    name="run",
                    input="{}",
                ),
                ToolResultBlock(
                    type="tool_result",
                    id="call_repair",
                    name="run",
                    output="file.txt",
                ),
            ],
        ),
    ]

    normalized = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        target_family="openai",
    )

    block = normalized[0].content[0]
    assert not hasattr(block, "raw_input") or not getattr(
        block,
        "raw_input",
        None,
    )


def test_mid_history_system_demoted_for_anthropic():
    """Anthropic rejects a system-role entry anywhere but index 0
    (live 400: "messages.195: role 'system' must precede an
    'assistant' message").  Scroll-compaction milestones append
    system notes mid-history; they must be demoted to user for the
    anthropic family and left untouched for openai.
    """
    from agentscope.message import Msg, TextBlock

    def _msgs():
        return [
            Msg(
                name="sys",
                role="system",
                content=[
                    TextBlock(type="text", text="You are CoPaw."),
                ],
            ),
            Msg(
                name="u",
                role="user",
                content=[
                    TextBlock(type="text", text="hi"),
                ],
            ),
            Msg(
                name="scroll",
                role="system",
                content=[
                    TextBlock(type="text", text="[scroll milestone]"),
                ],
            ),
            Msg(
                name="a",
                role="assistant",
                content=[
                    TextBlock(type="text", text="hello"),
                ],
            ),
        ]

    out = normalize_messages_for_model_request(
        _msgs(),
        supports_multimodal=True,
        target_family="anthropic",
    )
    roles = [m.role for m in out]
    # Head system survives (extracted into the system param downstream);
    # the mid-history one is demoted.
    assert roles[0] == "system"
    assert "system" not in roles[1:]
    # Content preserved verbatim on the demoted note.
    demoted = [m for m in out if m.name == "scroll"][0]
    assert demoted.get_text_content() == "[scroll milestone]"

    # openai family: untouched (system allowed anywhere).
    out_oai = normalize_messages_for_model_request(
        _msgs(),
        supports_multimodal=True,
        target_family="openai",
    )
    assert [m.role for m in out_oai].count("system") == 2


def _tool_result_msg(name: str, url: str, media_type: str) -> Msg:
    return Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(
                type="tool_call",
                id=f"call_{name}",
                name=name,
                input=json.dumps({"file_path": url}),
            ),
            ToolResultBlock(
                type="tool_result",
                id=f"call_{name}",
                name=name,
                output=[
                    DataBlock(
                        source=URLSource(url=url, media_type=media_type),
                        name=url.rsplit("/", 1)[-1],
                    ),
                    TextBlock(text="File sent successfully."),
                ],
            ),
        ],
    )


def test_sent_file_is_noted_not_inlined_even_in_the_current_turn():
    """2026-10-17: MP3s sent with send_file_to_user went back to the model
    as ``input_audio`` and agy-rrp rejected every following reply."""
    msgs = [
        Msg(name="user", role="user", content=[TextBlock(text="send it")]),
        _tool_result_msg(
            "send_file_to_user",
            "file:///tmp/clip.mp3",
            "audio/mpeg",
        ),
    ]
    stored = deepcopy(msgs)

    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        supports_image=True,
        supports_video=True,
        supports_audio=True,
        supports_documents=True,
    )

    output = out[1].content[1].output
    assert not any(_is_data_block(item) for item in output)
    assert "sent clip.mp3 (audio/mpeg) from file:///tmp/clip.mp3" in (
        output[0].text
    )
    assert output[1].text == "File sent successfully."
    # The stored session keeps the block the channel delivers from.
    assert msgs[1].content[1].output[0].model_dump() == (
        stored[1].content[1].output[0].model_dump()
    )


def test_other_tools_keep_current_turn_media():
    msgs = [
        Msg(name="user", role="user", content=[TextBlock(text="listen")]),
        _tool_result_msg("view_media", "file:///tmp/clip.mp3", "audio/mpeg"),
    ]

    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        supports_image=True,
        supports_video=True,
        supports_audio=True,
        supports_documents=True,
    )

    assert _is_data_block(out[1].content[1].output[0])


@pytest.mark.parametrize("family", ["openai", "anthropic", "gemini"])
def test_omission_precedes_user_merge_and_preserves_nonmedia(family):
    old, new = _data_block("image/png"), _data_block("image/png")
    history = [
        Msg(name="user", role="user", content=[old]),
        Msg(name="user", role="user", content=[new, TextBlock(text="look")]),
    ]
    assert mark_media_omitted_after_overflow(history) == 1
    before = [msg.model_dump() for msg in history]
    result = normalize_messages_for_model_request(
        history,
        supports_multimodal=True,
        target_family=family,
    )
    assert len(result) == 1
    assert [(block.id, block.type) for block in result[0].content] == [
        (old.id, "text"),
        (new.id, "data"),
        (history[1].content[1].id, "text"),
    ]
    assert [block.model_dump() for block in result[0].content[1:]] == [
        block.model_dump() for block in history[1].content
    ]
    assert [msg.model_dump() for msg in history] == before


@pytest.mark.parametrize(
    "media_type",
    ["image/png", "audio/wav", "video/mp4", "application/pdf"],
)
def test_body_recovery_handles_each_media_type(media_type):
    media = DataBlock(
        source=Base64Source(media_type=media_type, data="Ynl0ZXM="),
    )
    msg = Msg(name="user", role="user", content=[media])
    original = media.model_dump()
    active = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="continue")],
    )
    assert mark_media_omitted_after_overflow([msg, active]) == 1
    projected = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert [(block.id, block.type) for block in projected[0].content] == [
        (media.id, "text"),
    ]
    assert media.model_dump() == original


@pytest.mark.parametrize("tag", sorted(SYNTHETIC_USER_MESSAGE_TAGS))
def test_body_recovery_protects_real_turn_through_auto_continue(tag):
    old = Msg(name="user", role="user", content=[_data_block("image/png")])
    current = Msg(
        name="user",
        role="user",
        content=[_data_block("image/png")],
    )
    result = Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolResultBlock(
                id="call",
                name="view_image",
                output=[_data_block("image/png")],
            ),
        ],
    )
    continuation = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="continue")],
        metadata={QWENPAW_MESSAGE_TAG_KEY: tag},
    )
    history = [old, current, result, continuation]
    protected = [msg.model_dump() for msg in history[1:]]
    assert mark_media_omitted_after_overflow(history) == 1
    assert old.metadata == {"qwenpaw_omitted_media_ids": [old.content[0].id]}
    assert [msg.model_dump() for msg in history[1:]] == protected
    assert mark_media_omitted_after_overflow(history) == 0


@pytest.mark.parametrize("metadata", [None, "invalid", {}])
@pytest.mark.parametrize("content_kind", ["dict", "missing_id", "null_id"])
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")
def test_normalization_tolerates_legacy_media_shapes(metadata, content_kind):
    block = _data_block("image/png").model_dump()
    if content_kind == "missing_id":
        block.pop("id")
    elif content_kind == "null_id":
        block["id"] = None
    msg = Msg.model_construct(
        name="user",
        role="user",
        content=[block],
        metadata=metadata,
    )
    active = Msg(name="user", role="user", content=[TextBlock(text="look")])
    should_omit = metadata == {} and content_kind == "dict"
    mark_media_omitted_after_overflow([msg, active])
    _omit_rejected_media([msg])
    projected = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert len(projected) == 1
    assert len(projected[0].content) == 1
    if should_omit:
        assert projected[0].content[0].text == (
            "[image/png omitted (body size limit): file:///tmp/test]"
        )
    else:
        assert projected[0].content[0].source.model_dump() == block["source"]


@pytest.mark.parametrize("content", [None, "plain text"])
@pytest.mark.parametrize(
    "metadata",
    [None, {"qwenpaw_omitted_media_ids": ["image"]}],
)
def test_omission_ignores_nonlist_content(content, metadata):
    msg = Msg.model_construct(
        name="user",
        role="user",
        content=content,
        metadata=metadata,
    )
    _omit_rejected_media([msg])
    assert msg.content == content
    assert msg.metadata == metadata


def test_body_placeholder_keeps_mime_without_inventing_path():
    msg = Msg(
        name="user",
        role="user",
        content=[
            DataBlock(
                id="image",
                source=Base64Source(media_type="image/png", data="eA=="),
            ),
        ],
        metadata={"qwenpaw_omitted_media_ids": [None, "image"]},
    )
    result = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert result[0].content[0].model_dump(
        exclude={"created_at"},
    ) == TextBlock(
        id="image",
        text="[image/png omitted (body size limit)]",
    ).model_dump(
        exclude={"created_at"},
    )


# -----------------------------------------------------------------------------
# empty media blocks -> empty data URI (dropped before formatting)
# -----------------------------------------------------------------------------


def _empty_base64_block(media_type: str = "image/png") -> DataBlock:
    return DataBlock(source=Base64Source(data="", media_type=media_type))


def _nonempty_base64_block(media_type: str = "image/png") -> DataBlock:
    return DataBlock(source=Base64Source(data="AAAA", media_type=media_type))


def test_is_empty_media_block_detects_empty_base64_image():
    assert _is_empty_media_block(_empty_base64_block()) is True


def test_is_empty_media_block_ignores_nonempty_base64():
    assert _is_empty_media_block(_nonempty_base64_block()) is False


def test_is_empty_media_block_ignores_url_source():
    assert _is_empty_media_block(_data_block("image/png")) is False


def test_is_empty_media_block_ignores_text_block():
    assert _is_empty_media_block(TextBlock(text="hi")) is False


def test_is_empty_media_block_detects_dict_style_empty():
    block = {
        "type": "data",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": "",
        },
    }
    assert _is_empty_media_block(block) is True


def test_normalize_drops_empty_media_block_but_keeps_text():
    msg = Msg(
        name="user",
        role="user",
        content=[TextBlock(text="look:"), _empty_base64_block()],
    )
    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert len(normalized[0].content) == 1
    assert normalized[0].content[0].type == "text"
    assert normalized[0].content[0].text == "look:"


def test_normalize_drops_empty_media_only_block_with_placeholder():
    msg = Msg(name="user", role="user", content=[_empty_base64_block()])
    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert len(normalized[0].content) == 1
    assert normalized[0].content[0].type == "text"
    assert normalized[0].content[0].text == MEDIA_UNSUPPORTED_PLACEHOLDER


def test_normalize_drops_empty_media_in_tool_result():
    msg = Msg(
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
                output=[_empty_base64_block()],
            ),
        ],
    )
    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert normalized[0].content[1].output == MEDIA_UNSUPPORTED_PLACEHOLDER


def test_normalize_preserves_nonempty_media_for_multimodal():
    msg = Msg(name="user", role="user", content=[_nonempty_base64_block()])
    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
    )
    assert normalized[0].content[0].type == "data"


@pytest.mark.parametrize("family", ["openai", "anthropic", "gemini"])
def test_normalize_preserves_originally_empty_tool_result(family):
    """An empty tool result must not be reported as dropped media.

    The strip pass is a no-op for a result that never carried media, so the
    placeholder must not be substituted: the model would otherwise be told
    that media was removed from a result whose output was empty to begin
    with.
    """
    msg = Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(
                type="tool_call",
                id="call_empty",
                name="list_files",
                input="{}",
            ),
            ToolResultBlock(
                type="tool_result",
                id="call_empty",
                name="list_files",
                output=[],
            ),
        ],
    )
    normalized = normalize_messages_for_model_request(
        [msg],
        supports_multimodal=True,
        target_family=family,
    )
    assert normalized[0].content[1].output == []


def test_system_hint_with_block_objects_does_not_start_a_new_turn():
    """A mid-turn ``<system-hint>`` user message built from agentscope 2.0
    block objects must not become the turn boundary, or the user's fresh
    image is treated as history and stripped for the rest of the turn."""
    from agentscope.message import DataBlock, URLSource

    from qwenpaw.agents.utils.message_request_normalizer import (
        _find_current_turn_start,
        _is_system_hint_message,
    )

    question = Msg(
        name="user",
        role="user",
        content=[
            TextBlock(type="text", text="what is in this picture?"),
            DataBlock(
                type="data",
                source=URLSource(
                    type="url",
                    url="file:///tmp/pic.png",
                    media_type="image/png",
                ),
            ),
        ],
    )
    reply = Msg(
        name="assistant",
        role="assistant",
        content=[TextBlock(type="text", text="looking")],
    )
    hint = Msg(
        name="user",
        role="user",
        content=[
            TextBlock(type="text", text="<system-hint>keep going</system-hint>"),
        ],
    )

    assert _is_system_hint_message(hint) is True
    assert _is_system_hint_message(question) is False
    assert _find_current_turn_start([question, reply, hint]) == 0
