# -*- coding: utf-8 -*-
"""Unit tests for ``message_request_normalizer``'s per-media-type
strip + path-preserving placeholder.

Regression guard for the Claude OAuth 413 observed in production:
a vision-only model (``supports_image=True``, ``supports_video=False``)
received a ``view_video`` tool_result carrying a video ``DataBlock`` with
a local path, and the Anthropic formatter forwarded it verbatim.
The old all-or-nothing strip (keyed on ``supports_multimodal``)
kept the block in, because ``supports_multimodal`` was True due to
the image flag.  This suite locks in the new per-type behaviour
and the path-preserving placeholder.
"""

from __future__ import annotations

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
    _extract_media_path,
    normalize_messages_for_model_request,
)


# ---------------------------------------------------------------- #
# Helpers                                                          #
# ---------------------------------------------------------------- #


def _data(media_type: str, url: str) -> DataBlock:
    """2.0 media block: ``DataBlock`` carrying a URL source."""
    return DataBlock(source=URLSource(url=url, media_type=media_type))


def _user_with_blocks(blocks: list) -> Msg:
    return Msg(
        name="user",
        role="user",
        content=blocks,
    )


def _paired_tool_result(output: list) -> list[Msg]:
    """Return a matched [user input, assistant tool_call, assistant
    tool_result] sequence.

    The normalizer's sanitizer drops orphaned tool_results, so tests
    that care about tool_result shape must feed a matched pair.  A
    leading real user message also establishes the current-turn
    boundary so the tool_result is treated as current-turn context
    (capability strip) rather than historical media (which would be
    placeholdered regardless of model capability).  In agentscope 2.0
    ``tool_result`` blocks live on an ``assistant`` message (``user`` /
    ``system`` messages only accept text/data blocks).
    """
    return [
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="have a look at this")],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="tr1",
                    name="view_video",
                    input="{}",
                ),
            ],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolResultBlock(
                    type="tool_result",
                    id="tr1",
                    name="view_video",
                    output=output,
                ),
            ],
        ),
    ]


def _btype(block) -> object:
    return block.get("type") if isinstance(block, dict) else getattr(
        block,
        "type",
        None,
    )


def _btext(block) -> str:
    if isinstance(block, dict):
        return block.get("text", "") or ""
    return getattr(block, "text", "") or ""


def _media_source_media_type(block) -> str:
    if isinstance(block, dict):
        src = block.get("source") or {}
        return src.get("media_type", "") if isinstance(src, dict) else ""
    src = getattr(block, "source", None)
    return getattr(src, "media_type", "") or ""


def _resolve_kind(block) -> object:
    """Logical block kind: ``data`` blocks map to image/video/audio so
    assertions can reason about media type regardless of the 2.0
    ``DataBlock`` wrapper."""
    btype = _btype(block)
    if btype != "data":
        return btype
    mt = _media_source_media_type(block)
    if mt.startswith("image/"):
        return "image"
    if mt.startswith("video/"):
        return "video"
    if mt.startswith("audio/"):
        return "audio"
    return "file"


def _block_types(msg: Msg) -> list:
    return [_resolve_kind(b) for b in msg.content]


def _find_tool_result(msg: Msg):
    for b in msg.content:
        if _btype(b) == "tool_result":
            return b
    return None


def _tool_result_output_types(msg: Msg) -> list:
    tr = _find_tool_result(msg)
    if tr is None:
        return []
    output = tr["output"] if isinstance(tr, dict) else tr.output
    if not isinstance(output, list):
        return []
    return [_resolve_kind(o) for o in output]


# ---------------------------------------------------------------- #
# Per-type strip: image-capable model still strips video           #
# ---------------------------------------------------------------- #


def test_image_capable_model_strips_video_not_image() -> None:
    # Claude-family capability profile.
    msgs = [
        _user_with_blocks(
            [
                TextBlock(type="text", text="see both"),
                _data("image/png", "file:///tmp/a.png"),
                _data("video/webm", "file:///tmp/b.webm"),
            ],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        supports_image=True,
        supports_video=False,
        supports_audio=False,
    )
    types = _block_types(out[0])
    assert "image" in types  # kept — model has vision
    assert "video" not in types  # stripped — model can't see video
    # Stripped video got replaced by a text placeholder that
    # preserves the path.
    placeholder_text = " ".join(
        _btext(b) for b in out[0].content if _btype(b) == "text"
    )
    assert "/tmp/b.webm" in placeholder_text
    assert "video" in placeholder_text.lower()


def test_video_capable_model_keeps_video() -> None:
    # Gemini-family capability profile.
    msgs = [
        _user_with_blocks(
            [
                _data("video/webm", "file:///tmp/b.webm"),
            ],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        supports_image=True,
        supports_video=True,
        supports_audio=True,
    )
    assert _block_types(out[0]) == ["video"]


def test_text_only_model_strips_everything() -> None:
    # Strict no-media: every block stripped.
    msgs = [
        _user_with_blocks(
            [
                _data("image/png", "file:///tmp/x.png"),
                _data("video/mp4", "file:///tmp/y.mp4"),
                _data("audio/wav", "file:///tmp/z.wav"),
            ],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=False,
        supports_image=False,
        supports_video=False,
        supports_audio=False,
    )
    types = _block_types(out[0])
    # Each media block becomes exactly one text placeholder in its
    # original slot.
    assert types == ["text", "text", "text"]


def test_per_type_flag_none_defers_to_supports_multimodal() -> None:
    # Legacy behaviour: when per-type flags are None, the normalizer
    # falls back to the catch-all.  supports_multimodal=False means
    # every media type is stripped.
    msgs = [
        _user_with_blocks(
            [
                _data("image/png", "file:///tmp/x.png"),
            ],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=False,
    )
    assert _block_types(out[0]) == ["text"]


# ---------------------------------------------------------------- #
# tool_result output shape is the actual regression site           #
# ---------------------------------------------------------------- #


def test_tool_result_output_strips_video_preserves_image() -> None:
    # The precise shape that blew up on Claude OAuth in production.
    msgs = _paired_tool_result(
        [
            _data("video/webm", "file:///tmp/clip.webm"),
            TextBlock(type="text", text="view_video loaded the clip"),
            _data("image/jpeg", "file:///tmp/thumb.jpg"),
        ],
    )
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        supports_image=True,
        supports_video=False,
        supports_audio=False,
    )
    # Find the tool_result message in the normalized output.
    tr_msg = next(m for m in out if _find_tool_result(m) is not None)
    output_types = _tool_result_output_types(tr_msg)
    # video → placeholder text, original text preserved, image kept.
    assert output_types == ["text", "text", "image"]
    tool_result = _find_tool_result(tr_msg)
    output = (
        tool_result["output"]
        if isinstance(tool_result, dict)
        else tool_result.output
    )
    all_text = " ".join(
        _btext(o) for o in output if _btype(o) == "text"
    )
    assert "/tmp/clip.webm" in all_text


def test_tool_result_with_non_list_output_untouched() -> None:
    # tool_result.output can be a plain str (no media), and the
    # normalizer must leave it alone.
    msgs = [
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    type="tool_call",
                    id="tr1",
                    name="echo",
                    input="{}",
                ),
            ],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolResultBlock(
                    type="tool_result",
                    id="tr1",
                    name="echo",
                    output="just text",
                ),
            ],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=False,
    )
    tool_result = _find_tool_result(out[-1])
    output = (
        tool_result["output"]
        if isinstance(tool_result, dict)
        else tool_result.output
    )
    assert output == "just text"


# ---------------------------------------------------------------- #
# Path preservation detail                                         #
# ---------------------------------------------------------------- #


def test_path_preserved_from_different_source_shapes() -> None:
    # Blocks can carry the path under several keys depending on how
    # the tool built them; the extractor walks the common ones.  These
    # cover legacy/alternate dict shapes ``_extract_media_path`` still
    # has to recover from (tool outputs, chat-log enriched blocks).
    cases = [
        ({"type": "video", "source": {"type": "url", "url": "/p1"}}, "/p1"),
        (
            {"type": "video", "source": {"type": "file_path", "path": "/p2"}},
            "/p2",
        ),
        ({"type": "audio", "audio_url": "/p3"}, "/p3"),
        ({"type": "image", "image_url": {"url": "/p4"}}, "/p4"),
    ]
    for block, expected in cases:
        assert _extract_media_path(block) == expected


def test_no_path_falls_back_to_generic_placeholder() -> None:
    # No recoverable path (base64 source, no url/file_path) ⇒ falls
    # back to the MEDIA_UNSUPPORTED_PLACEHOLDER string.
    msgs = [
        _user_with_blocks(
            [
                DataBlock(
                    source=Base64Source(
                        type="base64",
                        data="AAAA",
                        media_type="video/mp4",
                    ),
                ),
            ],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=False,
    )
    text = _btext(out[0].content[0])
    assert "Media content removed" in text


def test_historical_document_datablock_is_placeholdered() -> None:
    """A document ``DataBlock`` (non-media media_type like ``text/plain``)
    in a PRIOR turn must be replaced by a path-preserving placeholder —
    the historical replay guard strips regardless of kind.  Before the
    fix, file/document DataBlocks slipped through both detectors
    (``_is_media_block``/``_media_kind``) and got re-inlined on every
    request — the exact 413 replay bloat this module exists to prevent.
    Uses a fully multimodal-capable profile to prove the strip is the
    *historical* guard, not a capability strip.
    """
    msgs = [
        Msg(
            name="user",
            role="user",
            content=[
                TextBlock(type="text", text="here's the log"),
                _data("text/plain", "file:///tmp/big.log"),
            ],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[TextBlock(type="text", text="ok")],
        ),
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="summarize it")],
        ),
    ]
    out = normalize_messages_for_model_request(
        msgs,
        supports_multimodal=True,
        supports_image=True,
        supports_video=True,
        supports_audio=True,
    )
    # The historical document block is gone — replaced by a text
    # placeholder that preserves the path.
    hist_types = _block_types(out[0])
    assert "data" not in hist_types
    assert "file" not in hist_types
    placeholder = " ".join(
        _btext(b) for b in out[0].content if _btype(b) == "text"
    )
    assert "/tmp/big.log" in placeholder
