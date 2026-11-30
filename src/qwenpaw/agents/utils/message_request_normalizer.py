# -*- coding: utf-8 -*-
"""Normalization helpers for provider chat payloads.

The persisted session history remains AgentScope ``Msg`` objects. For
provider requests we build a normalized copy before formatting so
request-time repair and multimodal downgrade logic does not mutate the
stored conversation state.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any

from agentscope.message import Msg, TextBlock

from ...constant import (
    MEDIA_UNSUPPORTED_PLACEHOLDER,
    QWENPAW_MESSAGE_TAG_KEY,
    SCROLL_MEMORY_MESSAGE_TAG,
    SYNTHETIC_USER_MESSAGE_TAGS,
)
from .tool_message_utils import _sanitize_tool_messages

# Formerly the all-or-nothing ``supports_multimodal`` decision
# stripped every media block regardless of the model's actual
# per-type capabilities.  That mis-handles the common case of a
# vision-only model (Claude, ChatGPT-OAuth) receiving a VideoBlock:
# the model can't process video, the normalizer left the block in,
# the Anthropic-family formatter passed it through verbatim, and
# Anthropic's API rejected the request (observed in production as
# a 413 Request Too Large on Claude OAuth).
#
# Per-type flags let the normalizer keep image blocks for an
# image-capable model while stripping video / audio that would
# otherwise reach an endpoint that doesn't understand them.
# Stripped blocks become a TextBlock that preserves the file path,
# so the agent can still reason about "there is a video at X" and
# call other tools (ffmpeg frames + view_image, transcribe) against
# the same file.
#
# ``file`` is included in the set below so the OpenAI/Anthropic strip
# path matches the model-rejection fallback in QwenPawAgent.  Note:
# ``model_factory._fixup_media_list`` converts ``file`` blocks to text
# placeholders rather than stripping them — that path preserves
# user-facing history; this one prepares retryable requests.
_MEDIA_BLOCK_TYPES = {"image", "audio", "video", "file"}
_MEDIA_MIME_PREFIXES = ("image/", "audio/", "video/")
_DOCUMENT_MIME_TYPES = frozenset({"application/pdf"})

# Fields that are provider-specific and should not leak across families.
# Gemini: extra_content carries thought_signature.
# AgentScope internal: raw_input is a stream-parsing artefact.
_PROVIDER_ONLY_TOOL_USE_FIELDS = frozenset({"extra_content", "raw_input"})

# The subset that is preserved when the target is its native family.
_GEMINI_NATIVE_FIELDS = frozenset({"extra_content"})

# Tools whose media result is the file being delivered to the user, not
# something for the model to look at or listen to.  The channel sends it
# from the tool result; the provider request only needs to know it went.
_OUTBOUND_MEDIA_TOOLS = frozenset({"send_file_to_user"})

_OMITTED_MEDIA_IDS = "qwenpaw_omitted_media_ids"


def _get(value: Any, key: str, default: Any = None) -> Any:
    return (
        value.get(key, default)
        if isinstance(value, dict)
        else getattr(value, key, default)
    )


def _omitted_ids(msg: Msg) -> set[str]:
    metadata = getattr(msg, "metadata", None)
    value = (
        metadata.get(_OMITTED_MEDIA_IDS) if isinstance(metadata, dict) else []
    )
    return (
        {item for item in value if isinstance(item, str) and item}
        if isinstance(value, list)
        else set()
    )


def _media_block_lists(msg: Msg) -> Iterator[list[Any]]:
    """Yield top-level and nested media-bearing block lists."""
    content = _get(msg, "content")
    if not isinstance(content, list):
        return
    yield content
    for block in content:
        block_type = _get(block, "type")
        field = {"tool_result": "output", "hint": "hint"}.get(block_type)
        nested = _get(block, field) if field else None
        if isinstance(nested, list):
            yield nested


def _historical_media(msgs: list[Msg]) -> Iterator[tuple[Msg, Any]]:
    """Yield eligible media before the latest real user turn, oldest first."""
    boundary = 0
    for index, msg in enumerate(msgs):
        metadata = getattr(msg, "metadata", None)
        tag = (
            metadata.get(QWENPAW_MESSAGE_TAG_KEY)
            if isinstance(metadata, dict)
            else None
        )
        if (
            msg.role == "user"
            and (
                not isinstance(tag, str)
                or tag not in SYNTHETIC_USER_MESSAGE_TAGS
            )
            and tag != SCROLL_MEMORY_MESSAGE_TAG
        ):
            boundary = index
    for msg in msgs[:boundary]:
        if not isinstance(getattr(msg, "metadata", None), dict):
            continue
        omitted = _omitted_ids(msg)
        for blocks in _media_block_lists(msg):
            for block in blocks:
                block_id = _get(block, "id")
                if (
                    _is_media_block(block)
                    and isinstance(block_id, str)
                    and block_id
                    and block_id not in omitted
                ):
                    omitted.add(block_id)
                    yield msg, block


def mark_media_omitted_after_overflow(msgs: list[Msg]) -> int:
    """Mark historical omissions in memory while retaining original media.

    Keep original assets and the active turn. Only mark historical media
    after the provider has rejected the request body size. The next session
    state save serializes these markers; this function does not write to
    disk or update history.db.
    """
    count = 0
    for msg, block in _historical_media(msgs):
        block_id = _get(block, "id")
        msg.metadata[_OMITTED_MEDIA_IDS] = sorted(
            _omitted_ids(msg) | {block_id},
        )
        count += 1
    return count


def _media_placeholder(block: Any) -> str:
    source = _get(block, "source")
    media_type = _get(source, "media_type") or _get(block, "type", "media")
    reference = (
        _get(source, "path")
        or _get(source, "url")
        or _get(source, "name")
        or _get(block, "name")
    )
    if not isinstance(reference, str) or reference.startswith("data:"):
        reference = None
    suffix = f": {reference}" if reference else ""
    return f"[{media_type} omitted (body size limit){suffix}]"


def _omit_rejected_media(msgs: list[Msg]) -> None:
    """Replace rejected media only in request copies, before merging."""
    for msg in msgs:
        omitted = _omitted_ids(msg)
        if not omitted:
            continue
        for blocks in _media_block_lists(msg):
            for index, block in enumerate(blocks):
                block_id = _get(block, "id")
                if (
                    _is_media_block(block)
                    and isinstance(block_id, str)
                    and block_id in omitted
                ):
                    blocks[index] = TextBlock(
                        id=block_id,
                        text=_media_placeholder(block),
                    )


def _clean_provider_specific_fields(
    msgs: list[Msg],
    target_family: str,
) -> None:
    """Remove provider-specific fields that may leak from a previous provider.

    Operates **in-place** on already-cloned messages so the stored
    conversation history is never mutated.

    Current rules
    ~~~~~~~~~~~~~
    * ``extra_content`` – Gemini-specific (``thought_signature``).
      Kept only when *target_family* is ``"gemini"``.
    * ``raw_input`` – AgentScope stream-parsing artefact.
      Stripped unconditionally; some providers reject unknown fields.
    """
    preserve = (
        _GEMINI_NATIVE_FIELDS if target_family == "gemini" else frozenset()
    )
    strip_fields = _PROVIDER_ONLY_TOOL_USE_FIELDS - preserve

    if not strip_fields:
        return

    for msg in msgs:
        if not isinstance(msg.content, list):
            continue
        for block in msg.content:
            btype = (
                block.get("type")
                if isinstance(block, dict)
                else getattr(block, "type", None)
            )
            if btype not in ("tool_use", "tool_call"):
                continue
            for field in strip_fields:
                if isinstance(block, dict):
                    block.pop(field, None)
                elif hasattr(block, field):
                    try:
                        delattr(block, field)
                    except (AttributeError, ValueError):
                        pass


def _strip_unsigned_thinking_for_anthropic(msgs: list[Msg]) -> None:
    """Drop thinking blocks that lack a non-empty ``signature``.

    Anthropic requires ``thinking.signature`` on every thinking block in the
    request. Blocks carried over from other providers (OpenAI/Qwen reasoning,
    Gemini thoughts, etc.) have no signature and would 400 the request. Native
    Claude thinking blocks always carry one, so they survive untouched.
    """
    for msg in msgs:
        if not isinstance(msg.content, list):
            continue

        def _is_unsigned_thinking(block: Any) -> bool:
            btype = (
                block.get("type")
                if isinstance(block, dict)
                else getattr(block, "type", None)
            )
            if btype != "thinking":
                return False
            sig = (
                block.get("signature")
                if isinstance(block, dict)
                else getattr(block, "signature", None)
            )
            return not sig

        msg.content = [b for b in msg.content if not _is_unsigned_thinking(b)]


def _clone_msg(msg: Msg) -> Msg:
    """Return a deep copy of an AgentScope message."""
    payload = deepcopy(msg.model_dump(mode="json"))
    if not isinstance(payload.get("metadata"), dict):
        payload["metadata"] = {}
    for blocks in _media_block_lists(payload):
        for block in blocks:
            if _is_media_block(block) and block.get("id") is None:
                block.pop("id", None)
    return Msg.model_validate(payload)


def _clone_messages(msgs: list[Msg]) -> list[Msg]:
    """Return deep-copied messages suitable for request-time normalization."""
    return [_clone_msg(msg) for msg in msgs]


def _is_media_block(block: Any) -> bool:
    """True for a block that carries model media or a PDF document.

    This is upstream's contract, and ``react_agent`` relies on it for its
    strip-media-and-retry path: image / audio / video / file blocks, 2.0
    ``DataBlock``s whose ``source.media_type`` is a media MIME, and PDFs.
    A plain-text ``DataBlock`` is deliberately NOT media — stripping it
    would throw away content every model can read.

    The fork's own placeholder passes below want the broader notion
    ("anything with a media_type is a document worth placeholdering once
    it is historical") and therefore key on :func:`_media_kind` instead.
    """
    btype = _block_type(block)
    if btype in _MEDIA_BLOCK_TYPES:
        return True
    if btype == "data":
        media_type = _block_media_type(block)
        return (
            media_type.startswith(_MEDIA_MIME_PREFIXES)
            or media_type in _DOCUMENT_MIME_TYPES
        )
    return False


def _block_type(block: Any) -> Any:
    """Return a block's ``type`` for dict or Pydantic-object blocks."""
    if isinstance(block, dict):
        return block.get("type")
    return getattr(block, "type", None)


def _media_kind(block: Any) -> str | None:
    """Resolve a block to its logical media kind — ``"image"`` /
    ``"video"`` / ``"audio"`` / ``"file"`` — or ``None`` for non-media.

    2.0 ``DataBlock``s carry ``type="data"`` with the real media type in
    ``source.media_type``.  The legacy strip decision keyed on
    ``block.type`` being ``image`` / ``video`` / ``audio`` never fired for
    them, so a video could reach a vision-only endpoint unstripped (the
    Claude OAuth 413 this module guards against).  Resolve ``data`` blocks
    to the kind the strip decision needs.
    """
    btype = _block_type(block)
    if btype in _MEDIA_BLOCK_TYPES:
        return btype
    if btype == "data":
        source = (
            block.get("source")
            if isinstance(block, dict)
            else getattr(block, "source", None)
        )
        media_type = (
            source.get("media_type")
            if isinstance(source, dict)
            else getattr(source, "media_type", None)
        ) or ""
        if media_type.startswith("image/"):
            return "image"
        if media_type.startswith("video/"):
            return "video"
        if media_type.startswith("audio/"):
            return "audio"
        # Any other non-empty media_type (text/plain, application/pdf,
        # application/octet-stream, …) is a document/file DataBlock.  2.0
        # dropped the 1.x ``type="file"`` shape, so without this a large
        # historical document (e.g. an uploaded .txt/log) is re-inlined on
        # every request — the exact replay bloat / 413 this module prevents.
        if media_type:
            return "file"
    return None


def _extract_media_path(block: Any) -> str | None:
    """Best-effort recovery of the file path / URL a media block
    refers to, so the path-preserving placeholder can keep pointing
    the agent at the file it just lost.
    """
    if not isinstance(block, dict):
        # 2.0 object block: coerce to a plain dict so the dict-based
        # source/url lookups below apply uniformly.
        dump = getattr(block, "model_dump", None)
        block = dump(mode="json") if callable(dump) else {}
        if not isinstance(block, dict):
            return None
    source = block.get("source")
    if isinstance(source, dict):
        # Prefer durable local paths over signed/remote URLs.  Chat-log
        # serialisation may enrich signed media-server URLs with
        # ``source.file_path`` so historical placeholders remain useful
        # after the URL expires.
        u = source.get("file_path") or source.get("path") or source.get("url")
        if isinstance(u, str) and u:
            return u
    for key in (
        "image_url",
        "video_url",
        "audio_url",
        "file_url",
        "url",
        "file_path",
    ):
        v = block.get(key)
        if isinstance(v, str) and v:
            return v
        if isinstance(v, dict):
            vu = v.get("url")
            if isinstance(vu, str) and vu:
                return vu
    return None


def _path_preserving_placeholder(
    block_type: str,
    path: str | None,
) -> TextBlock:
    """Text block that replaces a stripped media block because the
    current target model cannot decode that media type.  Includes
    the original path when we could recover one — the agent can
    then invoke other tools on the same file instead of blindly
    apologising to the user.

    **Wording is load-bearing.**  An earlier version led with
    ``"removed — this model cannot process video"`` which agents
    (Claude in particular) parsed as "the tool failed" and
    quoted verbatim in their reply, even when sibling content
    blocks carried a full description from a fallback model.
    The neutral phrasing below reads as an *informational note*
    and lets any actual description in adjacent blocks win.
    """
    if path:
        return TextBlock(
            type="text",
            text=(
                f"[Note: raw {block_type} file at {path} isn't inlined "
                f"in this turn — the current model doesn't decode "
                f"{block_type} directly.  If another block carries a "
                f"description or transcription, trust that; the file "
                f"itself is still at the path and can be reopened with "
                f"a compatible tool / fallback model.]"
            ),
        )
    return TextBlock(type="text", text=MEDIA_UNSUPPORTED_PLACEHOLDER)


def _historical_media_placeholder(
    block_type: str,
    path: str | None,
) -> TextBlock:
    """Text block replacing a media block from a previous conversation
    turn.  Unlike ``_path_preserving_placeholder`` this is **not** a
    capability downgrade: even image-capable models should not receive
    old screenshots / uploads / tool media over and over.

    The raw session memory is left untouched; this placeholder only
    exists in the cloned provider request, preserving restart/error
    recovery while avoiding historical native-media replay.
    """
    label = "media file" if block_type == "file" else f"{block_type} file"
    if path:
        return TextBlock(
            type="text",
            text=(
                f"[Note: historical raw {label} is available "
                f"at {path}, but it is not re-inlined in this request "
                f"to avoid replaying old media. Reopen that path with "
                f"a compatible tool if the current user explicitly asks "
                f"about it.]"
            ),
        )
    return TextBlock(
        type="text",
        text=(
            f"[Note: historical raw {block_type} content was present "
            f"in session history but is not re-inlined in this request.]"
        ),
    )


def _sent_file_note(block: Any) -> TextBlock:
    """Text block replacing a file the agent just sent to the user."""
    name = (
        block.get("name")
        if isinstance(block, dict)
        else getattr(block, "name", None)
    )
    path = _extract_media_path(block)
    label = " ".join(
        part for part in (name, f"({_block_media_type(block)})") if part
    )
    where = f" from {path}" if path else ""
    return TextBlock(
        type="text",
        text=(
            f"[Note: sent {label}{where} to the user. The file itself is "
            f"not re-inlined in this request.]"
        ),
    )


def _fold_outbound_media_in_place(msgs: list[Msg]) -> int:
    """Replace media in ``send_file_to_user`` results with a short note.

    The file was delivered to the user; inlining it back into the next
    model call only resends it (3 MP3s made a 3.7 MB request) and can
    break a model that rejects the media type.  On 2026-10-17 the
    MP3s went out as OpenAI ``input_audio`` parts, which agy-rrp's
    schema rejects, so every reply after sending audio failed with
    ``messages.N.content: Invalid input``.  Applies in every turn and
    for every model; the stored session keeps the original blocks.
    """
    folded = 0
    for msg in msgs:
        if not isinstance(msg.content, list):
            continue
        for block in msg.content:
            if _block_type(block) != "tool_result":
                continue
            if isinstance(block, dict):
                name, output = block.get("name"), block.get("output")
            else:
                name = getattr(block, "name", None)
                output = getattr(block, "output", None)
            if name not in _OUTBOUND_MEDIA_TOOLS or not isinstance(
                output,
                list,
            ):
                continue
            new_output = []
            for item in output:
                if _media_kind(item) is not None:
                    new_output.append(_sent_file_note(item))
                    folded += 1
                else:
                    new_output.append(item)
            if isinstance(block, dict):
                block["output"] = new_output
            else:
                block.output = new_output
    return folded


def _iter_text_fragments(value) -> list[str]:
    """Collect text strings from a Msg content value or nested blocks."""
    texts: list[str] = []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        if value.get("type") == "text" and isinstance(value.get("text"), str):
            texts.append(value["text"])
        for child in value.values():
            texts.extend(_iter_text_fragments(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            texts.extend(_iter_text_fragments(child))
    elif getattr(value, "type", None) == "text" and isinstance(
        getattr(value, "text", None),
        str,
    ):
        # agentscope 2.0 content blocks are objects, not dicts.
        texts.append(value.text)
    return texts


def _is_system_hint_message(msg: Msg) -> bool:
    """Best-effort detection for one-shot ReAct hint messages.

    AgentScope stores HINT marks separately from Msg objects, so the
    provider normalizer only sees a plain user/system message.  If a
    ``<system-hint>`` message is appended after the real user input,
    treating it as the current-turn boundary would incorrectly mark the
    user's freshly uploaded image as historical.
    """
    texts = [t.strip() for t in _iter_text_fragments(msg.content) if t.strip()]
    return bool(texts) and all(
        t.startswith("<system-hint>") or t.startswith("<system-note:hint>")
        for t in texts
    )


def _is_real_user_message(msg: Msg) -> bool:
    """Return True for user input messages that should start a turn."""
    if getattr(msg, "role", None) != "user":
        return False
    return not _is_system_hint_message(msg)


def _find_current_turn_start(msgs: list[Msg]) -> int:
    """Find the first message of the current user turn.

    ReAct stores the active user message, then assistant tool_use and
    system tool_result messages for the same turn.  Therefore everything
    from the last *real* user message onward is current-turn context and
    may keep native media (subject to model capability).  Everything
    before it is historical context and should keep only path-preserving
    placeholders.
    """
    for idx in range(len(msgs) - 1, -1, -1):
        if _is_real_user_message(msgs[idx]):
            # ``reply(msg=[...])`` can append multiple user messages as one
            # turn.  Keep adjacent trailing user inputs together instead of
            # treating all but the last as historical.
            start = idx
            while start > 0 and (
                _is_real_user_message(msgs[start - 1])
                or _is_system_hint_message(msgs[start - 1])
            ):
                start -= 1
            return start
    # No active user turn (rare internal calls): fail safe by treating all
    # existing memory as historical.
    return len(msgs)


def _should_strip(block_type: str, support: "_MediaSupport") -> bool:
    if block_type == "image":
        return not support.image
    if block_type == "video":
        return not support.video
    if block_type == "audio":
        return not support.audio
    return False


def _block_media_type(block: Any) -> str:
    """Return ``source.media_type`` for a dict or pydantic DataBlock."""
    source = (
        block.get("source")
        if isinstance(block, dict)
        else getattr(block, "source", None)
    )
    media_type = (
        source.get("media_type")
        if isinstance(source, dict)
        else getattr(source, "media_type", None)
    )
    return media_type or ""


def _should_strip_block(
    block: Any,
    block_type: str,
    support: "_MediaSupport",
) -> bool:
    """Per-block strip decision: media kinds by capability, plus the
    upstream #7621 rule that a text-only model cannot take a PDF payload
    (its text was already extracted upstream of the request)."""
    if block_type == "file":
        return (
            not support.documents
            and _block_media_type(block) in _DOCUMENT_MIME_TYPES
        )
    return _should_strip(block_type, support)


class _MediaSupport:
    """Compact view of per-type multimodal capability.

    Any of ``image`` / ``video`` / ``audio`` defaulting to the
    legacy ``supports_multimodal`` flag preserves the old
    all-or-nothing behaviour for callers that haven't been updated
    yet.
    """

    __slots__ = (
        "image",
        "video",
        "audio",
        "documents",
        "tool_result_documents",
    )

    def __init__(
        self,
        *,
        supports_multimodal: bool,
        supports_image: bool | None = None,
        supports_video: bool | None = None,
        supports_audio: bool | None = None,
        supports_documents: bool | None = None,
        supports_tool_result_documents: bool = True,
    ) -> None:
        fallback = supports_multimodal
        # Documents (PDF) follow the catch-all flag unless the caller
        # knows better — never the per-type image/video/audio probes.
        self.documents = (
            fallback if supports_documents is None else supports_documents
        )
        # A PDF a *tool* returned: the OpenAI chat family cannot carry it
        # (see ``normalize_messages_for_model_request``), whatever the
        # model itself can read.
        self.tool_result_documents = (
            self.documents and supports_tool_result_documents
        )
        self.image = fallback if supports_image is None else supports_image
        self.video = fallback if supports_video is None else supports_video
        self.audio = fallback if supports_audio is None else supports_audio

    @property
    def all_unsupported(self) -> bool:
        return not (self.image or self.video or self.audio)


_STRIP_ALL = None  # sentinel — see default below


def _replace_media_in_tool_result_output(
    output: list,
    *,
    historical: bool,
    support: "_MediaSupport | None" = None,
) -> tuple[list, int]:
    """Replace media blocks inside a tool_result output list.

    ``historical=True`` always placeholders native media because old tool
    results should not be re-sent as raw image/video/audio.  Otherwise,
    media is only replaced when unsupported by the current model.
    """
    new_output: list = []
    replaced = 0
    for item in output:
        block_type = _media_kind(item)
        if block_type:
            if historical:
                new_output.append(
                    _historical_media_placeholder(
                        block_type,
                        _extract_media_path(item),
                    ),
                )
                replaced += 1
                continue
            if support is not None and (
                _should_strip_block(item, block_type, support)
                or (
                    not support.tool_result_documents
                    and _is_document_block(item)
                )
            ):
                new_output.append(
                    _path_preserving_placeholder(
                        block_type,
                        _extract_media_path(item),
                    ),
                )
                replaced += 1
                continue
        new_output.append(item)
    return new_output, replaced


def _strip_historical_media_blocks_in_place(msgs: list[Msg]) -> int:
    """Replace native media blocks before the current user turn.

    This is the core replay guard: session memory and chat logs keep
    the original blocks for restart/error recovery and UI rendering,
    but provider requests should not keep re-sending old uploads,
    screenshots, stickers, videos, or view_media tool outputs.

    Current-turn media remains untouched here, so a freshly uploaded
    image or a just-called ``view_image`` tool can still be consumed by
    a vision-capable model.
    """
    current_turn_start = _find_current_turn_start(msgs)
    total_replaced = 0

    for idx, msg in enumerate(msgs):
        if idx >= current_turn_start:
            break
        if not isinstance(msg.content, list):
            continue

        new_content: list = []
        replaced_this_message = 0
        for block in msg.content:
            historical_kind = _media_kind(block)
            if historical_kind is not None:
                new_content.append(
                    _historical_media_placeholder(
                        historical_kind,
                        _extract_media_path(block),
                    ),
                )
                total_replaced += 1
                replaced_this_message += 1
                continue

            output = (
                block.get("output")
                if isinstance(block, dict)
                else getattr(block, "output", None)
            )
            if _block_type(block) == "tool_result" and isinstance(
                output,
                list,
            ):
                new_output, replaced = _replace_media_in_tool_result_output(
                    output,
                    historical=True,
                )
                if replaced:
                    if isinstance(block, dict):
                        block["output"] = new_output
                    else:
                        block.output = new_output
                    total_replaced += replaced
                    replaced_this_message += replaced

            new_content.append(block)

        if not new_content and replaced_this_message > 0:
            new_content.append(
                TextBlock(
                    type="text",
                    text=(
                        "[Note: historical raw media content was present "
                        "in session history but is not re-inlined in this "
                        "request.]"
                    ),
                ),
            )

        msg.content = new_content

    return total_replaced


def _is_document_block(block: Any) -> bool:
    """Check if a block carries a PDF document payload.

    ``application/pdf`` is rendered as an OpenAI ``file`` content part (or
    ``input_file`` on the Responses API). OpenAI-compatible Chat Completions
    servers (vLLM, DeepSeek, DashScope, ...) reject ``file`` parts, so
    document blocks must be stripped at request time irrespective of the
    model's multimodal support.
    """
    if isinstance(block, dict):
        block_type = block.get("type")
        if block_type == "file":
            return True
        if block_type == "data":
            source = block.get("source")
            media_type = (
                source.get("media_type", "")
                if isinstance(source, dict)
                else ""
            )
            return media_type == "application/pdf"
        return False

    block_type = getattr(block, "type", None)
    if block_type == "file":
        return True
    if block_type == "data":
        source = getattr(block, "source", None)
        media_type = getattr(source, "media_type", "") or ""
        return media_type == "application/pdf"
    return False


def _is_empty_media_block(block: Any) -> bool:
    """Check if a media block carries an empty payload.

    A zero-length base64 payload is serialized by the formatters as an empty
    data URI (``data:image/png;base64,``), which every provider rejects
    (e.g. OpenAI's *"Image data cannot be empty"*). Such a block carries no
    information and must be dropped before formatting. URL sources are left
    alone: their emptiness cannot be determined without fetching them.
    """
    if not _is_media_block(block):
        return False
    source = (
        block.get("source")
        if isinstance(block, dict)
        else getattr(block, "source", None)
    )
    if source is None:
        return False
    stype = (
        source.get("type")
        if isinstance(source, dict)
        else getattr(source, "type", None)
    )
    if stype != "base64":
        return False
    data = (
        source.get("data")
        if isinstance(source, dict)
        else getattr(source, "data", None)
    )
    return not data


def _drop_empty_media_blocks_in_place(msgs: list[Msg]) -> int:
    """Remove media blocks with a zero-length payload from request copies.

    Top-level blocks are dropped; inside a tool result the output keeps
    its remaining items, or becomes the unsupported-media placeholder when
    nothing else is left.  A result that carried no empty media is not
    touched, so an already-empty tool result stays empty.
    """
    total_stripped = 0
    for msg in msgs:
        if not isinstance(msg.content, list):
            continue

        new_content = []
        stripped_this_message = 0
        for block in msg.content:
            if _is_empty_media_block(block):
                total_stripped += 1
                stripped_this_message += 1
                continue

            output = _get(block, "output")
            if _block_type(block) == "tool_result" and isinstance(
                output,
                list,
            ):
                filtered = [
                    item for item in output if not _is_empty_media_block(item)
                ]
                stripped_count = len(output) - len(filtered)
                if stripped_count:
                    total_stripped += stripped_count
                    stripped_this_message += stripped_count
                    replacement: Any = (
                        filtered if filtered else MEDIA_UNSUPPORTED_PLACEHOLDER
                    )
                    if isinstance(block, dict):
                        block["output"] = replacement
                    else:
                        block.output = replacement

            new_content.append(block)

        if not new_content and stripped_this_message > 0:
            new_content.append(
                TextBlock(type="text", text=MEDIA_UNSUPPORTED_PLACEHOLDER),
            )

        msg.content = new_content

    return total_stripped


def _strip_media_blocks_in_place(
    msgs: list[Msg],
    support: "_MediaSupport | None" = None,
) -> int:
    """Strip only the media types the model can't process; replace
    each stripped block with a path-preserving text placeholder so
    the agent retains a reference to the source file.

    ``support=None`` defaults to strip-everything — matches the
    pre-per-type default so existing callers / tests that don't
    know about capabilities keep working and fail-safe.
    """
    if support is None:
        support = _MediaSupport(supports_multimodal=False)
    total_stripped = 0

    for msg in msgs:
        if not isinstance(msg.content, list):
            continue

        new_content = []
        stripped_this_message = 0
        for block in msg.content:
            block_type = _media_kind(block)
            if block_type is not None:
                if _should_strip_block(
                    block,
                    block_type,
                    support,
                ):
                    path = _extract_media_path(block)
                    new_content.append(
                        _path_preserving_placeholder(block_type, path),
                    )
                    total_stripped += 1
                    stripped_this_message += 1
                    continue

            # Handle tool_result with nested media (dict or object block).
            btype = _block_type(block)
            output = (
                block.get("output")
                if isinstance(block, dict)
                else getattr(block, "output", None)
            )
            if btype == "tool_result" and isinstance(output, list):
                (
                    new_output,
                    local_stripped,
                ) = _replace_media_in_tool_result_output(
                    output,
                    historical=False,
                    support=support,
                )
                total_stripped += local_stripped
                stripped_this_message += local_stripped
                if local_stripped:
                    if isinstance(block, dict):
                        block["output"] = new_output
                    else:
                        block.output = new_output

            new_content.append(block)

        if not new_content and stripped_this_message > 0:
            new_content.append(
                TextBlock(type="text", text=MEDIA_UNSUPPORTED_PLACEHOLDER),
            )

        msg.content = new_content

    return total_stripped


def _collapse_consecutive_user_messages(msgs: list[Msg]) -> list[Msg]:
    """Merge runs of consecutive ``user`` messages into a single message.

    Why this exists: virtually every LLM API (Anthropic, OpenAI, DashScope's
    anthropic-compat, ...) requires strict ``user``/``assistant``
    alternation.  CoPaw's state can drift into broken shapes when a prior
    reply failed mid-stream (the user input was already appended to
    ``state.context`` but no assistant message followed); the next user
    message then sits next to the orphan, and the request 400s with
    ``"Request body format invalid"``.

    Strategy: for any run of ``N`` consecutive user messages, concat their
    text-block content into the first one and drop the rest.  Non-text
    blocks (images, etc.) on the later messages are preserved.  We **do
    not** drop information — duplicate "hello" runs become a single
    multi-line "hello\\nhello..." which is ugly but unblocks the chat
    instead of failing it.

    Only ``user`` is collapsed; assistant message runs are rarer and
    usually meaningful (different tool-call rounds), so they're left
    alone — if the API really rejects them, that surfaces a different
    upstream bug worth seeing.
    """
    if not msgs:
        return msgs

    collapsed: list[Msg] = []
    for msg in msgs:
        if collapsed and msg.role == "user" and collapsed[-1].role == "user":
            prev = collapsed[-1]
            prev_content = (
                list(prev.content) if isinstance(prev.content, list) else []
            )
            this_content = (
                list(msg.content) if isinstance(msg.content, list) else []
            )
            prev.content = prev_content + this_content
        else:
            collapsed.append(msg)
    return collapsed


def _demote_mid_history_system_for_anthropic(msgs: list[Msg]) -> None:
    """Convert mid-history ``system``-role messages to ``user`` role.

    Anthropic's /v1/messages rejects a ``system`` entry anywhere except
    the head of the array (its content belongs in the top-level
    ``system`` param, which the 2.0 ``_call_api`` extracts only from
    index 0).  CoPaw features append system-role notes mid-history —
    e.g. scroll-compaction milestones (``scroll/manager.py``) — which
    produced live 400s (``messages.N: role 'system' must precede an
    'assistant' message or end the array``).  The 1.x fork demoted
    these inside its ``_format_anthropic_messages`` (dropped in the
    2.0 merge); this restores that behaviour at the normalizer layer.
    Mutates the (already-cloned) list in place.
    """
    for index, msg in enumerate(msgs):
        if index != 0 and msg.role == "system":
            msg.role = "user"


def normalize_messages_for_model_request(
    msgs: list[Msg],
    *,
    supports_multimodal: bool,
    supports_image: bool | None = None,
    supports_video: bool | None = None,
    supports_audio: bool | None = None,
    target_family: str = "openai",
    strip_audio: bool = False,
    supports_documents: bool | None = None,
    strip_video: bool = False,
) -> list[Msg]:
    """Return a normalized copy for provider request formatting.

    Args:
        msgs: Source messages (will **not** be mutated).
        supports_multimodal: Catch-all flag.  Used when a per-type
            flag below is ``None`` — callers that haven't been
            updated for per-type strip get the old all-or-nothing
            behaviour.
        supports_image / supports_video / supports_audio: Per-type
            overrides.  ``True`` keeps that media type in the
            message stream; ``False`` strips it and replaces with a
            path-preserving text placeholder so the agent keeps
            the file reference.  ``None`` defers to
            ``supports_multimodal``.
        target_family: Provider family of the *current* model
            (``"openai"`` | ``"anthropic"`` | ``"gemini"``).  Used
            to strip fields that belong to other providers.
        strip_audio: Force audio out of the request copy even when the
            model is otherwise multimodal (upstream #7024, DashScope
            audio fallback retry).  Other media types are unaffected.
        supports_documents: Whether PDF payloads may stay in the request
            (upstream #7621).  ``None`` follows ``supports_multimodal``.
            The formatter passes an explicit value so a model whose
            capabilities are merely *unknown* keeps its PDFs, while a
            known text-only model (or a strip-media retry) loses them.
        strip_video: Force video out of the request copy even when the
            model otherwise takes it (upstream's rejected-video retry).
            Like ``strip_audio`` it leaves a path-preserving note.
    """
    normalized = _clone_messages(msgs)
    # Media the provider already rejected for body size (marked by
    # ``mark_media_omitted_after_overflow``) goes first, before user
    # messages are merged and their metadata is lost.
    _omit_rejected_media(normalized)
    # Sanitize first: _repair_empty_tool_inputs needs raw_input to fix
    # empty input fields.  _clean_provider_specific_fields runs after so
    # that raw_input (and other provider artefacts) are stripped only once
    # the repair has had its chance.
    normalized = _sanitize_tool_messages(normalized)
    normalized = _collapse_consecutive_user_messages(normalized)
    _clean_provider_specific_fields(normalized, target_family)
    # Upstream: drop unsigned thinking blocks that Anthropic rejects.
    if target_family == "anthropic":
        _strip_unsigned_thinking_for_anthropic(normalized)
        _demote_mid_history_system_for_anthropic(normalized)
    # Empty media blocks (e.g. a tool returning a zero-byte image) would be
    # serialized as ``data:<mime>;base64,`` — an empty data URI every
    # provider rejects.  Drop them unconditionally: no endpoint accepts
    # one, and a placeholder for nothing would only mislead the model.
    _drop_empty_media_blocks_in_place(normalized)

    # First enforce the turn boundary regardless of model capability:
    # historical media becomes path placeholders, while current-turn media
    # remains available for vision/multimodal models.  This keeps raw
    # session memory durable but prevents 50+ old images/videos from being
    # replayed on every request.
    _strip_historical_media_blocks_in_place(normalized)
    _fold_outbound_media_in_place(normalized)

    support = _MediaSupport(
        supports_multimodal=supports_multimodal,
        supports_image=supports_image,
        supports_video=False if strip_video else supports_video,
        supports_audio=False if strip_audio else supports_audio,
        supports_documents=supports_documents,
        # OpenAI-compatible Chat Completions servers (vLLM, DeepSeek,
        # DashScope, ...) reject ``file`` content parts — that shape
        # exists only in the Responses API.  A PDF returned by a tool
        # would be serialized as ``{"type": "file"}`` and rejected with a
        # 400 even by multimodal servers, so it is replaced for the
        # OpenAI chat family whatever the model supports.  User-supplied
        # documents keep the formatter's own path.
        supports_tool_result_documents=target_family != "openai",
    )
    # Skip the capability walk when every media type is supported —
    # historical media was already handled above, and current-turn media
    # can safely stay native for multimodal-capable models.
    if not (
        support.documents
        and support.tool_result_documents
        and support.image
        and support.video
        and support.audio
    ):
        _strip_media_blocks_in_place(normalized, support)
    return normalized


__all__ = [
    "mark_media_omitted_after_overflow",
    "normalize_messages_for_model_request",
]
