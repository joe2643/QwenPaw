# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the Signal channel (subprocess JSON-RPC transport).

The transport (SignalSubprocessClient) is replaced with a fake that
records calls and lets tests push notifications — no real signal-cli
subprocess is spawned.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest

from qwenpaw.schemas import ContentType

from qwenpaw.app.channels.signal.channel import (
    SignalChannel,
    _markdown_to_signal,
)


# ───────────────────────────── fakes ─────────────────────────────────


class FakeClient:
    """Records outbound calls, exposes `connected` flag, pushes
    notifications through the registered callback."""

    def __init__(self, *_args, **_kwargs):
        self.connected = False
        # Mirror the real SignalSubprocessClient init args that
        # SignalChannel.update_config compares against — without
        # these attributes the hard-field check raises
        # ``AttributeError: 'FakeClient' object has no attribute
        # '_signal_cli_path'`` instead of returning a clean True/False.
        self._signal_cli_path = _kwargs.get("signal_cli_path") or "signal-cli"
        self._extra_args: List[str] = list(_kwargs.get("extra_args") or [])
        self.sent: List[Dict[str, Any]] = []
        self.reactions: List[Dict[str, Any]] = []
        self.typing: List[Dict[str, Any]] = []
        self._on_notify = None

    async def connect(self, on_notify) -> bool:
        self._on_notify = on_notify
        self.connected = True
        return True

    async def disconnect(self) -> None:
        self.connected = False

    async def send_message(
        self,
        target: str,
        text: str,
        is_group: bool = False,
        quote_timestamp: int = 0,
        quote_author: str = "",
        attachments: Optional[List[str]] = None,
        text_style: Optional[List[str]] = None,
        mentions: Optional[List[str]] = None,
    ) -> Optional[int]:
        self.sent.append(
            {
                "target": target,
                "text": text,
                "is_group": is_group,
                "quote_timestamp": quote_timestamp,
                "quote_author": quote_author,
                "attachments": list(attachments or []),
                "text_style": list(text_style or []),
                "mentions": list(mentions or []),
            },
        )
        return 1_700_000_000

    async def send_reaction(self, *args, **kwargs) -> bool:
        self.reactions.append({"args": args, "kwargs": kwargs})
        return True

    async def send_typing(self, *args, **kwargs) -> None:
        self.typing.append({"args": args, "kwargs": kwargs})

    async def download_attachment(self, attachment_id, dest_dir):
        return None

    async def get_sticker(
        self,
        pack_id,
        sticker_id,
        dest_dir,
        *,
        pack_key=None,
    ):
        """Default behaviour: write a stub webp into dest_dir and
        return the path.  Tests that want to exercise failure paths
        override this attribute directly on the instance.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        p = dest_dir / f"signal_sticker_{pack_id[:8]}_{sticker_id}.webp"
        p.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
        return p


# ───────────────────────────── helpers ───────────────────────────────


def _make_channel(**overrides: Any) -> SignalChannel:
    """Build a SignalChannel with the subprocess client swapped for a fake."""

    async def _noop_process(_request):
        if False:
            yield None  # pragma: no cover

    defaults: Dict[str, Any] = {
        "process": _noop_process,
        "enabled": True,
        "account": "+85200000001",
        "account_uuid": "00000000-0000-4000-a000-000000000000",
    }
    defaults.update(overrides)
    ch = SignalChannel(**defaults)
    # Replace the real client with the fake
    ch.client = FakeClient()
    return ch


# ───────────────────────────── markdown ──────────────────────────────


def test_markdown_bold_produces_text_style_range() -> None:
    plain, styles = _markdown_to_signal("hello **world** foo")
    assert plain == "hello world foo"
    assert len(styles) == 1
    assert styles[0] == {"start": 6, "length": 5, "style": "BOLD"}


def test_markdown_header_becomes_bold() -> None:
    plain, styles = _markdown_to_signal("## Heading\nbody")
    assert plain == "Heading\nbody"
    assert styles and styles[0]["style"] == "BOLD"
    assert styles[0]["start"] == 0
    assert styles[0]["length"] == len("Heading")


def test_markdown_monospace_and_italic() -> None:
    plain, styles = _markdown_to_signal("run `foo` then *go*")
    assert plain == "run foo then go"
    kinds = sorted(s["style"] for s in styles)
    assert kinds == ["ITALIC", "MONOSPACE"]


def test_markdown_double_bar_becomes_spoiler() -> None:
    plain, styles = _markdown_to_signal("佢係 ||最終頭目|| 嚟㗎")
    assert plain == "佢係 最終頭目 嚟㗎"
    assert styles == [{"start": 3, "length": 4, "style": "SPOILER"}]


def test_markdown_spoiler_can_span_lines() -> None:
    plain, styles = _markdown_to_signal("||line one\nline two|| end")
    assert plain == "line one\nline two end"
    assert styles == [{"start": 0, "length": 17, "style": "SPOILER"}]


def test_markdown_shell_or_is_not_spoiler() -> None:
    text = "run a || b || c"
    plain, styles = _markdown_to_signal(text)
    assert plain == text
    assert styles == []


def test_markdown_bars_inside_code_stay_monospace() -> None:
    plain, styles = _markdown_to_signal("try `||x||` now")
    assert plain == "try ||x|| now"
    assert styles == [{"start": 4, "length": 5, "style": "MONOSPACE"}]


# ───────────────────────────── reply-to (quote) ──────────────────────


async def test_quote_with_image_attachment_inlines_local_path(
    tmp_path,
) -> None:
    # Mirrors the WhatsApp channel fix: when the quoted message had an
    # image attachment and we successfully downloaded it, the
    # ``Media:`` label in the reply-to block must include the absolute
    # local path.  Without it the agent sees "Media: image" and has
    # nothing to hand to tools like codex image i2i / view_image.
    ch = _make_channel()
    ch._media_dir = tmp_path

    fake_local = tmp_path / "sig_quote_123.jpg"
    fake_local.write_bytes(b"\xff\xd8\xff" + b"x" * 64)

    # Override the download to return the path we just wrote.
    ch.client.download_attachment = AsyncMock(return_value=fake_local)

    data_message = {
        "quote": {
            "text": "earlier text",
            "author": "+85298765432",
            "authorUuid": "",
            "id": "quote-id-1",
            "mentions": [],
            "attachments": [
                {
                    "id": "att-123",
                    "contentType": "image/jpeg",
                    "fileName": "sig_quote_123.jpg",
                },
            ],
        },
    }

    parts = await ch._extract_quote_content(data_message)
    text_parts = [p for p in parts if hasattr(p, "text")]
    assert text_parts, "expected a reply-to text block"
    joined = " ".join(p.text for p in text_parts)
    assert "=== UNTRUSTED reply-to" in joined
    assert "Media: image:" in joined
    assert str(fake_local) in joined


async def test_quote_with_video_attachment_inlines_local_path(
    tmp_path,
) -> None:
    # Generalises the guarantee to video attachments — same reason:
    # the agent needs the path to invoke view_video downstream.
    ch = _make_channel()
    ch._media_dir = tmp_path
    fake_local = tmp_path / "sig_quote_vid.mp4"
    fake_local.write_bytes(b"x" * 1024)
    ch.client.download_attachment = AsyncMock(return_value=fake_local)

    data_message = {
        "quote": {
            "text": "check this clip",
            "author": "+85298765432",
            "authorUuid": "",
            "id": "quote-id-2",
            "mentions": [],
            "attachments": [
                {
                    "id": "att-vid",
                    "contentType": "video/mp4",
                    "fileName": "clip.mp4",
                },
            ],
        },
    }

    parts = await ch._extract_quote_content(data_message)
    text = next(p.text for p in parts if hasattr(p, "text"))
    assert "Media: video:" in text
    assert str(fake_local) in text


async def test_quote_with_sticker_inlines_image_and_emoji(tmp_path) -> None:
    """Quoted messages that reference a sticker must surface both
    the webp path (so the agent can reuse it with
    ``signal_send_sticker`` / view it) and the emoji (so the agent
    can grasp the tone of what the user is quoting).
    """
    ch = _make_channel()
    ch._media_dir = tmp_path

    data_message = {
        "quote": {
            "text": "",
            "author": "+85298765432",
            "authorUuid": "",
            "id": "quote-sticker-1",
            "sticker": {
                "packId": "PACKID" * 8,
                "packKey": "PACKKEY" * 8,
                "stickerId": 4,
                "emoji": "🦀",
            },
        },
    }

    parts = await ch._extract_quote_content(data_message)
    # Reply-to block should name the sticker with emoji + path.
    text = next(p.text for p in parts if hasattr(p, "text"))
    assert "Media: sticker 🦀" in text
    # An ImageContent block should have been appended for vision.
    images = [p for p in parts if getattr(p, "type", None) == "image"]
    assert len(images) == 1
    # The file written by FakeClient.get_sticker must be under
    # the channel's media_dir.
    sticker_files = list(tmp_path.glob("signal_sticker_*.webp"))
    assert len(sticker_files) == 1
    assert str(sticker_files[0]) in text


async def test_quote_with_sticker_fetch_failure_labels_as_failed(
    tmp_path,
) -> None:
    """When the sticker pack is unreachable (no key + RPC errors)
    we still surface the fact that the quoted message was a
    sticker, just without the path — better than silently
    dropping the quote context."""
    ch = _make_channel()
    ch._media_dir = tmp_path

    async def _fail(*_a, **_kw):
        return None

    ch.client.get_sticker = _fail

    parts = await ch._extract_quote_content(
        {
            "quote": {
                "text": "",
                "author": "+85298765432",
                "sticker": {
                    "packId": "PID" * 10,
                    "stickerId": 0,
                    "emoji": "😀",
                },
            },
        },
    )
    text = next(p.text for p in parts if hasattr(p, "text"))
    assert "Media: sticker 😀 (fetch failed)" in text


# ───────────────────────────── outbound mentions ─────────────────────


def test_compile_outbound_mentions_phone_bare() -> None:
    ch = _make_channel()
    text, mentions = ch._compile_outbound_mentions("Ping @+85298765432 now")
    assert text == "Ping \ufffc now"
    assert mentions == [{"start": 5, "length": 1, "number": "+85298765432"}]


def test_compile_outbound_mentions_uuid_bare() -> None:
    ch = _make_channel()
    text, mentions = ch._compile_outbound_mentions(
        "Hi @uuid:abc12345 there",
    )
    assert "\ufffc" in text
    # Unknown short-prefix passes through unchanged (resolver falls back
    # to the raw value when no prefix map entry exists).
    assert mentions and mentions[0]["uuid"].startswith("abc12345")


def test_compile_outbound_mentions_name_with_phone_parens() -> None:
    ch = _make_channel()
    text, mentions = ch._compile_outbound_mentions(
        "See @Bob (+85200000001)!",
    )
    assert text.count("\ufffc") == 1
    assert mentions == [{"start": 4, "length": 1, "number": "+85200000001"}]


def test_compile_outbound_mentions_resolves_short_uuid_to_full() -> None:
    """Short uuid:<8-char> prefix expands to full ACI via the channel's
    prefix lookup, populated as senders appear in a group. Without this
    outgoing mentions would ship to signal-cli with an 8-char ACI —
    not a valid contact, so the mention silently fails and the
    recipient sees raw UUID text."""
    ch = _make_channel()
    full = "00000000-0000-4000-8000-000000000001"
    ch._remember_sender("", full, "Alice")
    text, mentions = ch._compile_outbound_mentions(
        f"Tag @Alice (uuid:{full[:8]}) please",
    )
    assert mentions and mentions[0]["uuid"] == full


def test_compile_outbound_mentions_keeps_full_uuid_as_is() -> None:
    """Full UUID already in text → pass through without resolver lookup."""
    ch = _make_channel()
    full = "1a2b3c4d-1111-2222-3333-444455556666"
    text, mentions = ch._compile_outbound_mentions(
        f"Heads-up @Bob (uuid:{full})",
    )
    assert mentions and mentions[0]["uuid"] == full


# ───────────────────────────── outbound send ─────────────────────────


@pytest.mark.asyncio
async def test_send_sets_target_and_style_and_mention_params() -> None:
    ch = _make_channel()
    ch.client.connected = True  # pretend the subprocess is up

    await ch.send(
        "+85298765432",
        "Hey @+85200000005, please run **this**",
        meta={"group_id": "", "quote_timestamp": 0, "quote_author": ""},
    )
    assert len(ch.client.sent) == 1
    frame = ch.client.sent[0]
    assert frame["target"] == "+85298765432"
    assert frame["is_group"] is False
    # Placeholder present in the sent text (U+FFFC)
    assert "\ufffc" in frame["text"]
    # Bold style in `text_style`
    assert any(s.endswith(":BOLD") for s in frame["text_style"])
    # Mention compiled to "start:1:+number" form
    assert any(m.split(":")[-1] == "+85200000005" for m in frame["mentions"])


@pytest.mark.asyncio
async def test_send_group_uses_group_id_as_target() -> None:
    ch = _make_channel()
    ch.client.connected = True
    await ch.send(
        "somehandle",
        "hello",
        meta={"group_id": "ZW5jb2RlZC1ncm91cC1pZA==", "quote_timestamp": 0},
    )
    assert ch.client.sent[0]["target"] == "ZW5jb2RlZC1ncm91cC1pZA=="
    assert ch.client.sent[0]["is_group"] is True


@pytest.mark.asyncio
async def test_send_includes_quote_when_reply_to_trigger_on() -> None:
    ch = _make_channel(reply_to_trigger=True)
    ch.client.connected = True
    await ch.send(
        "+85298765432",
        "ack",
        meta={
            "group_id": "",
            "quote_timestamp": 1_700_000_000,
            "quote_author": "+85298765432",
        },
    )
    sent = ch.client.sent[0]
    assert sent["quote_timestamp"] == 1_700_000_000
    assert sent["quote_author"] == "+85298765432"


@pytest.mark.asyncio
async def test_send_disabled_channel_is_noop() -> None:
    ch = _make_channel(enabled=False)
    ch.client.connected = True
    await ch.send("+85298765432", "should not send", meta={})
    assert ch.client.sent == []


# ───────────────────────────── inbound ───────────────────────────────


@pytest.mark.asyncio
# ───────────────────────────── update_config ─────────────────────────


def test_signal_channel_requests_sequential_restart() -> None:
    """Two signal-cli daemons cannot share an account — the default
    zero-downtime ``replace_channel`` (start-new-then-stop-old)
    contests the lock and stalls RPCs in the overlap window.  This
    flag pins the channel to the safe stop-old-then-start-new path."""
    from qwenpaw.app.channels.signal.channel import SignalChannel

    assert SignalChannel.requires_sequential_restart is True


@pytest.mark.asyncio
async def test_update_config_soft_patches_runtime_fields() -> None:
    """Fields that Python reads at request time (read-receipts,
    chunk limit, allowlists, ack reactions, etc.) get patched into
    the live channel WITHOUT bouncing the signal-cli subprocess.
    Before this, every Console save triggered a daemon respawn +
    file-lock contest just to flip ``send_read_receipts``."""
    ch = _make_channel(send_read_receipts=True, text_chunk_limit=4000)
    ch.client.connected = True

    res = await ch.update_config(
        {
            "enabled": True,
            "account": "+85200000001",  # same as fixture default
            "signal_cli_path": "signal-cli",
            "send_read_receipts": False,
            "text_chunk_limit": 1234,
            "ack_reaction_thinking": "✨",
            "groups": ["GROUPABC=="],
            "group_allow_from": ["+85299999999"],
            "dm_policy": "allowlist",
            "group_policy": "allowlist",
            "allow_from": ["+85211111111"],
            "require_mention": True,
            "reply_to_trigger": False,
        },
    )
    assert res is True, "soft-patchable fields must NOT request a restart"
    assert ch._send_read_receipts is False
    assert ch._text_chunk_limit == 1234
    assert ch._ack_reaction_thinking == "✨"
    assert ch._groups == ["GROUPABC=="]
    assert ch._group_allow_from == ["+85299999999"]
    assert ch.dm_policy == "allowlist"
    assert ch.allow_from == ["+85211111111"]
    assert ch.require_mention is True
    assert ch._reply_to_trigger is False


@pytest.mark.parametrize(
    "hard_field,changed_value",
    [
        ("enabled", False),
        ("account", "+85299999999"),
        ("signal_cli_path", "/opt/different/signal-cli"),
        ("extra_args", ["--trust-new-identities", "always"]),
    ],
)
@pytest.mark.asyncio
async def test_update_config_returns_false_on_hard_field_change(
    hard_field,
    changed_value,
) -> None:
    """Hard fields are baked into the signal-cli spawn cmdline (or
    determine whether to spawn at all) — patching them in-place
    would leave a stale daemon talking to the wrong account.  The
    channel must fall through to a full restart in this case."""
    ch = _make_channel()
    ch.client.connected = True

    cfg = {
        "enabled": True,
        "account": "+85200000001",
        "signal_cli_path": "signal-cli",
        "extra_args": [],
    }
    cfg[hard_field] = changed_value
    res = await ch.update_config(cfg)
    assert (
        res is False
    ), f"changing hard field {hard_field!r} must trigger restart"


@pytest.mark.asyncio
async def test_update_config_returns_false_when_subprocess_dead() -> None:
    """If signal-cli isn't connected, in-place patch would just
    perpetuate a broken channel.  Force a full restart so the
    daemon respawns and the file lock is re-acquired cleanly."""
    ch = _make_channel()
    ch.client.connected = False  # subprocess crashed or never connected

    res = await ch.update_config(
        {
            "enabled": True,
            "account": "+85200000001",
            "signal_cli_path": "signal-cli",
        },
    )
    assert res is False


async def test_reload_refreshes_tool_filter_after_in_place_patch() -> None:
    """Regression: hiding tool messages in agent.json while the service is
    running must take effect on hot-reload.

    Signal.update_config() soft-patches live state and returns True, so
    the reload orchestrator skips clone() (the only path that re-applies
    these settings). The renderer is cached in __init__, so unless the
    reload explicitly refreshes it via ``_apply_render_flags``, tool-call
    messages keep leaking to the channel until a full restart.

    v2.0.1 replaced the negative per-flag kwargs (``filter_tool_messages``
    / ``filter_thinking``) with a positive ``ChannelDisplayConfig``
    (``show_tool_calls`` / ``show_tool_results`` / ``show_thinking``), so
    the same contract is expressed inverted here.
    """
    from qwenpaw.app.channels.renderer import ChannelDisplayConfig

    ch = _make_channel(display_config=ChannelDisplayConfig())
    ch.client.connected = True
    assert ch._render_style.display_config.show_tool_calls is True
    assert ch._renderer.style.display_config.show_tool_calls is True

    new_cfg = {
        "enabled": True,
        "account": "+85200000001",  # same as fixture default
        "signal_cli_path": "signal-cli",
        "show_tool_calls": False,
        "show_tool_results": False,
    }

    res = await ch.update_config(new_cfg)
    assert res is True, "soft-patch path returns True (no full restart)"
    # update_config alone does NOT rebuild the cached renderer — this stale
    # renderer is exactly the leak the orchestrator must repair.
    assert ch._renderer.style.display_config.show_tool_calls is True

    # What the reload orchestrator now does after an in-place patch:
    ch._apply_render_flags(new_cfg)
    assert ch._display_config.show_tool_calls is False
    assert ch._render_style.display_config.show_tool_calls is False
    # Cached renderer rebuilt — it now drops tool-call messages.
    assert ch._renderer.style.display_config.show_tool_calls is False
    assert ch._renderer.style.display_config.show_tool_results is False


# ───────────────────────────── inbound flow ──────────────────────────


async def test_inbound_dm_enqueues_agent_request() -> None:
    enqueue_calls: List[Any] = []

    ch = _make_channel()
    ch._enqueue = enqueue_calls.append  # attach fake enqueue
    ch.client.connected = True

    notification = {
        "envelope": {
            "sourceNumber": "+85298765432",
            "sourceUuid": "abcd1234-0000-0000-0000-000000000000",
            "sourceName": "Alice",
            "timestamp": 1_700_000_000,
            "dataMessage": {"message": "hi bot"},
        },
    }
    await ch._on_notification(notification)

    assert len(enqueue_calls) == 1
    req = enqueue_calls[0]
    meta = req.channel_meta
    assert meta["platform"] == "signal"
    assert meta["group_id"] == ""
    assert meta["source"] == "+85298765432"


@pytest.mark.asyncio
async def test_group_without_mention_buffers_into_history() -> None:
    ch = _make_channel(require_mention=True, group_policy="open")
    ch._enqueue = lambda _r: (_ for _ in ()).throw(
        AssertionError("should NOT enqueue when unmentioned"),
    )
    ch.client.connected = True

    group_id = "GID=="
    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85211111111",
                "sourceName": "Bob",
                "timestamp": 1,
                "dataMessage": {
                    "message": "casual chat",
                    "groupInfo": {"groupId": group_id},
                },
            },
        },
    )
    # Nothing sent, but history now has the line
    assert group_id in ch._group_history
    assert ch._group_history[group_id][0]["body"] == "casual chat"


@pytest.mark.asyncio
async def test_group_with_mention_enqueues_and_injects_history() -> None:
    enqueue_calls: List[Any] = []
    ch = _make_channel(require_mention=True)
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True

    group_id = "GID=="
    # Prior unmentioned chatter → captured as history
    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85211111111",
                "sourceName": "Bob",
                "timestamp": 1,
                "dataMessage": {
                    "message": "weather is nice",
                    "groupInfo": {"groupId": group_id},
                },
            },
        },
    )
    # Now a mention triggers the bot
    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85222222222",
                "sourceName": "Carol",
                "timestamp": 2,
                "dataMessage": {
                    "message": "@+85200000001 summarise",
                    "mentions": [
                        {"number": "+85200000001", "start": 0, "length": 1},
                    ],
                    "groupInfo": {"groupId": group_id},
                },
            },
        },
    )
    assert len(enqueue_calls) == 1
    # Collect text chunks from the enqueued request and assert that the
    # group-history context snippet actually made it into the prompt.
    texts = (
        [
            p.text
            for p in enqueue_calls[0].input[-1].content
            if hasattr(p, "text") and p.text
        ]
        if hasattr(enqueue_calls[0], "input")
        else []
    )
    assert any(
        "weather is nice" in t for t in texts
    ), "group-history context should have been injected into the prompt"
    # History should be drained after injection
    assert ch._group_history.get(group_id) == []


# ───────────────────────────── inbound sticker ───────────────────────


@pytest.mark.asyncio
async def test_inbound_sticker_only_message_enqueues_with_hint(
    tmp_path,
) -> None:
    """Sticker-only envelope (no body, no attachments) is enqueued
    with both a `[Signal sticker … at <path>]` hint TextContent and
    the actual ImageContent block — mirrors how the WhatsApp
    channel surfaces stickers so the agent can decide to reply in
    kind.
    """
    enqueue_calls: List[Any] = []

    ch = _make_channel()
    ch._media_dir = tmp_path / "media"
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True

    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85298765432",
                "sourceUuid": "abcd1234-0000-0000-0000-000000000000",
                "sourceName": "Alice",
                "timestamp": 1_700_000_000,
                "dataMessage": {
                    "sticker": {
                        "packId": "abcdef0123456789" * 2,
                        "packKey": "fedcba9876543210" * 4,
                        "stickerId": 7,
                        "emoji": "🔥",
                    },
                },
            },
        },
    )

    assert len(enqueue_calls) == 1
    req = enqueue_calls[0]
    # Find the TextContent + ImageContent pair the channel builds
    # from the sticker reference.  The envelope-prefix hint
    # rewrites the first TextContent to prefix the sender, which
    # is why we scan instead of hard-indexing.
    content = req.input[-1].content
    texts = [c.text for c in content if getattr(c, "type", None) == "text"]
    images = [c for c in content if getattr(c, "type", None) == "image"]
    assert any("Signal sticker" in t for t in texts), texts
    assert any("🔥" in t for t in texts), "emoji should survive"
    # Path in the hint should point at the file we wrote into the
    # channel's media_dir.
    sticker_files = list((tmp_path / "media").glob("signal_sticker_*.webp"))
    assert len(sticker_files) == 1
    assert any(str(sticker_files[0]) in t for t in texts)
    assert len(images) == 1


@pytest.mark.asyncio
async def test_inbound_sticker_without_emoji_omits_emoji_token(
    tmp_path,
) -> None:
    """No emoji → hint reads `[Signal sticker at <path>]`."""
    enqueue_calls: List[Any] = []
    ch = _make_channel()
    ch._media_dir = tmp_path / "media"
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True

    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85298765432",
                "timestamp": 1_700_000_000,
                "dataMessage": {
                    "sticker": {
                        "packId": "abc" * 10,
                        "packKey": "def" * 20,
                        "stickerId": 0,
                    },
                },
            },
        },
    )

    req = enqueue_calls[0]
    texts = [
        c.text
        for c in req.input[-1].content
        if getattr(c, "type", None) == "text"
    ]
    hint = next(t for t in texts if "Signal sticker" in t)
    # No emoji glyph between the word and "at"
    assert " at " in hint
    assert "🔥" not in hint


@pytest.mark.asyncio
async def test_inbound_sticker_fetch_failure_drops_sticker_silently(
    tmp_path,
) -> None:
    """When get_sticker returns None the message continues with
    whatever body/attachments exist — we don't want a single bad
    sticker to black-hole the text the user typed alongside it.
    """
    enqueue_calls: List[Any] = []
    ch = _make_channel()
    ch._media_dir = tmp_path / "media"
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True

    async def _fail_sticker(*_args, **_kwargs):
        return None

    ch.client.get_sticker = _fail_sticker

    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85298765432",
                "timestamp": 1_700_000_000,
                "dataMessage": {
                    "message": "check this out",
                    "sticker": {
                        "packId": "abc" * 10,
                        "packKey": "def" * 20,
                        "stickerId": 0,
                    },
                },
            },
        },
    )

    assert len(enqueue_calls) == 1
    texts = [
        c.text
        for c in enqueue_calls[0].input[-1].content
        if getattr(c, "type", None) == "text"
    ]
    assert any("check this out" in t for t in texts)
    assert not any("Signal sticker" in t for t in texts)


# ───────────────────────────── allowlist ─────────────────────────────


def test_is_source_allowed_phone() -> None:
    ch = _make_channel(dm_policy="allowlist", allow_from=["+85298765432"])
    assert ch._is_source_allowed("+85298765432", "")
    assert not ch._is_source_allowed("+85299999999", "")


def test_is_source_allowed_uuid_prefix() -> None:
    ch = _make_channel(
        dm_policy="allowlist",
        allow_from=["uuid:abcd1234-0000-0000-0000-000000000000"],
    )
    assert ch._is_source_allowed("", "abcd1234-0000-0000-0000-000000000000")
    assert not ch._is_source_allowed(
        "",
        "11111111-0000-0000-0000-000000000000",
    )


@pytest.mark.asyncio
async def test_dm_allowlist_empty_rejects_all() -> None:
    """Regression: DM `allowlist` policy + empty `allow_from` blocks all.

    Earlier the guard was
    ``if self.dm_policy == "allowlist" and self.allow_from``, which
    short-circuited on an empty list — so setting policy to allowlist
    and clearing the list silently let every DM through. Ensure the
    check now runs unconditionally for allowlist mode.
    """
    enqueue_calls: List[Any] = []
    ch = _make_channel(dm_policy="allowlist", allow_from=[])
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True

    notification = {
        "envelope": {
            "sourceNumber": "+85299999999",
            "sourceUuid": "ffffffff-0000-0000-0000-000000000000",
            "sourceName": "Stranger",
            "timestamp": 1_700_000_000,
            "dataMessage": {"message": "hi bot"},
        },
    }
    await ch._on_notification(notification)

    # Message should be dropped — nothing enqueued to the agent runner.
    assert enqueue_calls == [], (
        "DM from non-allowlisted sender was not blocked when allow_from "
        "is empty + dm_policy=allowlist"
    )


# ───────────────────────────── bot self-mention strip ────────────────


def test_strip_bot_self_mention_plain_phone() -> None:
    ch = _make_channel()
    stripped = ch._strip_bot_self_mention("@+85200000001 /stop now")
    assert stripped == "/stop now"


def test_strip_bot_self_mention_name_with_id() -> None:
    ch = _make_channel()
    stripped = ch._strip_bot_self_mention("@Bot (+85200000001) hello")
    assert stripped == "hello"


# ───────────────────────────── data_dir resolution ───────────────────


def test_data_dir_resolves_from_explicit(tmp_path) -> None:
    from qwenpaw.app.channels.signal.channel import _resolve_signal_data_dir

    custom = tmp_path / "custom-dir"
    resolved = _resolve_signal_data_dir(str(custom), None)
    assert resolved == custom


def test_data_dir_resolves_from_workspace_dir(tmp_path) -> None:
    from qwenpaw.app.channels.signal.channel import _resolve_signal_data_dir

    ws = tmp_path / "agent-ws"
    resolved = _resolve_signal_data_dir("", ws)
    assert resolved == ws / "credentials" / "signal" / "default"


def test_data_dir_resolves_from_working_dir_fallback() -> None:
    """With no workspace and no explicit path, falls back to WORKING_DIR."""
    from qwenpaw.app.channels.signal.channel import (
        _resolve_signal_data_dir,
        _DEFAULT_DATA_DIR,
    )

    resolved = _resolve_signal_data_dir("", None)
    assert resolved == _DEFAULT_DATA_DIR


def test_data_dir_explicit_expands_tilde(tmp_path) -> None:
    """Explicit ``~/foo`` is expanded to the user's home."""
    from pathlib import Path as _P
    from qwenpaw.app.channels.signal.channel import _resolve_signal_data_dir

    resolved = _resolve_signal_data_dir("~/foo", None)
    assert str(resolved).startswith(str(_P.home()))
    assert resolved.name == "foo"


def test_channel_stores_resolved_data_dir(tmp_path) -> None:
    """SignalChannel(workspace_dir=...) picks up the workspace-scoped default."""
    ws = tmp_path / "ws"
    ch = _make_channel(workspace_dir=ws, account="+85200000001")
    assert ch._data_dir == ws / "credentials" / "signal" / "default"


# ───────────────────────────── subprocess -c flag ────────────────────


def test_subprocess_cmd_includes_config_flag(tmp_path) -> None:
    """data_dir string/Path produces `-c <path>` before `-a`."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    target = tmp_path / "signal-data"
    client = SignalSubprocessClient(
        account="+85200000001",
        data_dir=target,
    )
    cmd = client._build_cmd()
    assert "-c" in cmd
    c_idx = cmd.index("-c")
    assert cmd[c_idx + 1] == str(target)
    # -c must come before -a (signal-cli CLI requires it that way).
    assert c_idx < cmd.index("-a")


def test_subprocess_cmd_no_config_flag_when_unset() -> None:
    """When data_dir is None or empty, -c flag is omitted (backward compat)."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    for v in (None, ""):
        client = SignalSubprocessClient(account="+1", data_dir=v)
        cmd = client._build_cmd()
        assert "-c" not in cmd, f"-c should not appear for data_dir={v!r}"


# ───────────────────────────── download_attachment dest_dir ─────────


async def test_download_attachment_copies_into_dest_dir(
    tmp_path,
    monkeypatch,
) -> None:
    # Without this copy the returned path sits under
    # ~/.local/share/signal-cli/attachments/, which isn't in the
    # media server's allowed_dirs — /sign 403s, resolve_media_url
    # falls back to the raw path, and remote LLMs can't reach the
    # file.  This test locks the invariant: returned path must be
    # under dest_dir (signed-URL-eligible) when signal-cli has
    # autosaved the file.
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    # Spoof the signal-cli autosave location with a temp dir we
    # actually own (the real code reads ``Path.home() / .local ...``).
    fake_autosave = tmp_path / "signal_autosave"
    fake_autosave.mkdir()
    att_id = "AtXxXzQq123.jpg"
    (fake_autosave / att_id).write_bytes(b"\xff\xd8\xff" + b"x" * 64)
    monkeypatch.setattr(
        "qwenpaw.app.channels.signal.subprocess_client.Path.home",
        lambda: tmp_path,
    )
    # Path.home() / .local / share / signal-cli / attachments →
    # tmp_path / .local / share / signal-cli / attachments.  Make it
    # point at our seeded autosave dir.
    real_dir = tmp_path / ".local" / "share" / "signal-cli" / "attachments"
    real_dir.mkdir(parents=True, exist_ok=True)
    (real_dir / att_id).write_bytes((fake_autosave / att_id).read_bytes())

    client = SignalSubprocessClient(account="+1")
    dest_dir = tmp_path / "copaw_media"

    result = await client.download_attachment(att_id, dest_dir)
    assert result is not None
    # The returned path MUST be under dest_dir, not the autosave dir.
    assert str(result).startswith(str(dest_dir))
    assert result.is_file()
    # Same bytes — not a zero-length stub.
    assert result.read_bytes() == b"\xff\xd8\xff" + b"x" * 64


# ───────────────────────────── subprocess client: get_sticker ───────


async def test_get_sticker_writes_under_dest_dir(tmp_path) -> None:
    """Happy path: RPC returns base64 bytes, get_sticker persists
    them under dest_dir with a deterministic filename and the pack
    key is NOT needed for the first attempt.
    """
    import base64 as _b64
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")
    # Bypass the "connected" gate by stubbing .call directly.
    rpc_calls: List[Dict[str, Any]] = []

    async def _fake_call(method, params=None, timeout=None):
        rpc_calls.append({"method": method, "params": params})
        if method == "getSticker":
            return {"data": _b64.b64encode(b"WEBPBYTES").decode("ascii")}
        raise AssertionError(f"unexpected method {method}")

    client.call = _fake_call  # type: ignore[method-assign]

    dest_dir = tmp_path / "m"
    result = await client.get_sticker(
        "PACKHEXID" * 4,
        3,
        dest_dir,
    )
    assert result is not None
    assert result.parent == dest_dir
    assert result.name.endswith("_3.webp")
    assert result.read_bytes() == b"WEBPBYTES"
    # Only one RPC — pack was already local, no addStickerPack fallback.
    assert [c["method"] for c in rpc_calls] == ["getSticker"]


async def test_get_sticker_falls_back_to_add_pack_then_retries(
    tmp_path,
) -> None:
    """getSticker raises (pack unknown) → addStickerPack → getSticker
    succeeds.  Uses the fragment-URI format Signal Desktop / signal-cli
    expect (``pack_id=...&pack_key=...`` in the URL hash).
    """
    import base64 as _b64
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")
    calls: List[Dict[str, Any]] = []
    attempt = {"n": 0}

    async def _fake_call(method, params=None, timeout=None):
        calls.append({"method": method, "params": params})
        if method == "getSticker":
            attempt["n"] += 1
            if attempt["n"] == 1:
                raise RuntimeError("StickerPackNotFoundException")
            return _b64.b64encode(b"OK").decode("ascii")
        if method == "addStickerPack":
            return None
        raise AssertionError(f"unexpected method {method}")

    client.call = _fake_call  # type: ignore[method-assign]

    result = await client.get_sticker(
        "PACKID" * 10,
        0,
        tmp_path,
        pack_key="PACKKEY" * 10,
    )
    assert result is not None
    assert result.read_bytes() == b"OK"
    # Order: getSticker (fail) → addStickerPack → getSticker (ok)
    assert [c["method"] for c in calls] == [
        "getSticker",
        "addStickerPack",
        "getSticker",
    ]
    uri = calls[1]["params"]["uri"]
    assert uri.startswith("https://signal.art/addstickers/#")
    assert "pack_id=PACKID" in uri
    assert "pack_key=PACKKEY" in uri


async def test_get_sticker_cache_hit_skips_rpc(tmp_path) -> None:
    """Pre-existing webp at the deterministic cache path must be
    returned immediately without any ``getSticker`` RPC — Signal
    packs are protocol-immutable so cached bytes are always
    current.  Without this short-circuit every preview burns
    50-300 KB of base64 + a round-trip."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    # Seed the cache file with the exact name ``get_sticker`` uses.
    pack_id = "ABCDEF1234567890" * 2
    cached = tmp_path / f"signal_sticker_{pack_id[:8]}_7.webp"
    cached.write_bytes(b"cached-webp-bytes")

    calls: List[str] = []

    async def _fake_call(method, params=None, timeout=None):
        calls.append(method)
        raise AssertionError("RPC should not fire on cache hit")

    client.call = _fake_call  # type: ignore[method-assign]

    result = await client.get_sticker(pack_id, 7, tmp_path)
    assert result == cached
    assert calls == [], f"expected zero RPCs, got {calls}"


async def test_get_sticker_refresh_bypasses_cache(tmp_path) -> None:
    """``refresh=True`` forces a re-fetch even when the cache file
    exists — used when a previous write was truncated (e.g.
    ``readline()`` overflow before we bumped the buffer)."""
    import base64 as _b64
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")
    pack_id = "FFFFFFFF" + "0" * 24
    cached = tmp_path / f"signal_sticker_{pack_id[:8]}_0.webp"
    cached.write_bytes(b"stale")

    async def _fake_call(method, params=None, timeout=None):
        assert method == "getSticker"
        return {"data": _b64.b64encode(b"fresh-bytes").decode("ascii")}

    client.call = _fake_call  # type: ignore[method-assign]

    result = await client.get_sticker(
        pack_id,
        0,
        tmp_path,
        refresh=True,
    )
    assert result == cached
    assert cached.read_bytes() == b"fresh-bytes"


async def test_get_sticker_cache_miss_ignores_empty_file(tmp_path) -> None:
    """A zero-byte cache file (e.g. partial write from a previous
    crash) must not count as cached — re-fetch and overwrite."""
    import base64 as _b64
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")
    pack_id = "1234" + "0" * 28
    cached = tmp_path / f"signal_sticker_{pack_id[:8]}_2.webp"
    cached.write_bytes(b"")  # truncated

    async def _fake_call(method, params=None, timeout=None):
        return {"data": _b64.b64encode(b"fresh-bytes").decode("ascii")}

    client.call = _fake_call  # type: ignore[method-assign]

    result = await client.get_sticker(pack_id, 2, tmp_path)
    assert result == cached
    assert cached.read_bytes() == b"fresh-bytes"


async def test_get_sticker_returns_none_without_key_when_fetch_fails(
    tmp_path,
) -> None:
    """No pack_key → we can't install the pack, so the single
    getSticker failure is terminal (caller should fall through to
    its own handling — e.g. drop the sticker block).
    """
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _fake_call(method, params=None, timeout=None):
        raise RuntimeError("nope")

    client.call = _fake_call  # type: ignore[method-assign]

    result = await client.get_sticker("PID" * 10, 0, tmp_path)
    assert result is None


async def test_get_sticker_uses_local_signal_cli_cache_and_detects_format(
    tmp_path,
) -> None:
    """Fast path: signal-cli autosaves inbound stickers under
    ``<data_dir>/stickers/<pack_id>/<sticker_id>`` (often PNG/APNG or GIF).
    ``get_sticker`` copies them into ``dest_dir`` with the detected extension
    without issuing any JSON-RPC call.
    """
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    data_dir = tmp_path / "signal_data"
    png_pack = "e7ed66afeee9ab3da0cb7d3356ddf2a5"
    gif_pack = "451eb50a2a6f117391e5833f09e541ee"
    (data_dir / "stickers" / png_pack).mkdir(parents=True)
    (data_dir / "stickers" / gif_pack).mkdir(parents=True)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    gif_bytes = b"GIF89a" + b"\x00" * 32
    (data_dir / "stickers" / png_pack / "14").write_bytes(png_bytes)
    (data_dir / "stickers" / gif_pack / "1").write_bytes(gif_bytes)

    client = SignalSubprocessClient(account="+1", data_dir=data_dir)

    async def _forbid_rpc(method, params=None, timeout=None):
        raise AssertionError(f"RPC should not fire when local file exists: {method}")

    client.call = _forbid_rpc  # type: ignore[method-assign]

    dest_dir = tmp_path / "media"
    png_path = await client.get_sticker(png_pack, 14, dest_dir)
    gif_path = await client.get_sticker(gif_pack, 1, dest_dir)

    assert png_path == dest_dir / f"signal_sticker_{png_pack[:8]}_14.png"
    assert png_path.read_bytes() == png_bytes
    assert gif_path == dest_dir / f"signal_sticker_{gif_pack[:8]}_1.gif"
    assert gif_path.read_bytes() == gif_bytes

    # Second call hits dest_dir cache even if signal-cli's copy disappears.
    (data_dir / "stickers" / png_pack / "14").unlink()
    cached_png = await client.get_sticker(png_pack, 14, dest_dir)
    assert cached_png == png_path


async def test_get_sticker_rejects_path_traversal_on_local_lookup(
    tmp_path,
) -> None:
    """Malformed pack_id must never escape ``<data_dir>/stickers``."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    data_dir = tmp_path / "signal_data"
    (data_dir / "stickers").mkdir(parents=True)
    secret = data_dir / "0"
    secret.write_bytes(b"\x89PNG\r\n\x1a\nsecret")

    client = SignalSubprocessClient(account="+1", data_dir=data_dir)

    async def _fail_rpc(method, params=None, timeout=None):
        raise RuntimeError("nope")

    client.call = _fail_rpc  # type: ignore[method-assign]

    result = await client.get_sticker("..", 0, tmp_path / "media")
    assert result is None


async def test_sticker_rpcs_wait_long_and_raise_on_timeout() -> None:
    """``send`` (sticker) and ``addStickerPack`` must wait longer than the
    15 s default, because the first send from a new pack downloads the
    whole pack.  A timeout must surface as ``TimeoutError`` (the request
    may still complete) instead of the ``None`` / ``False`` used for real
    failures."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        _RPC_TIMEOUT,
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")
    seen: List[tuple] = []

    async def _slow_call(method, params=None, timeout=_RPC_TIMEOUT):
        seen.append((method, timeout))
        raise asyncio.TimeoutError()

    client.call = _slow_call  # type: ignore[method-assign]

    with pytest.raises(TimeoutError):
        await client.send_sticker_message(
            "GROUPBASE64==",
            "PACKID",
            3,
            is_group=True,
        )
    with pytest.raises(TimeoutError):
        await client.add_sticker_pack("PACKID", "PACKKEY")

    assert [m for m, _ in seen] == ["send", "addStickerPack"]
    assert all(t >= 60 for _, t in seen), seen


async def test_sticker_rpc_errors_still_return_falsey() -> None:
    """Non-timeout RPC errors keep the old contract: ``None`` for send,
    ``False`` for install."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _broken_call(method, params=None, timeout=None):
        raise RuntimeError("StickerPackNotFoundException")

    client.call = _broken_call  # type: ignore[method-assign]

    assert await client.send_sticker_message("+2", "PACKID", 0) is None
    assert await client.add_sticker_pack("PACKID", "PACKKEY") is False


async def test_get_sticker_falls_back_to_local_after_add_sticker_pack(
    tmp_path,
) -> None:
    """When ``getSticker`` RPC fails even after ``addStickerPack``, fall back
    to the pack file that ``addStickerPack`` just synced to disk.
    """
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    data_dir = tmp_path / "signal_data"
    pack_id = "abcd1234" * 4
    png_bytes = b"\x89PNG\r\n\x1a\nSYNCED"

    client = SignalSubprocessClient(account="+1", data_dir=data_dir)

    async def _fake_call(method, params=None, timeout=None):
        if method == "addStickerPack":
            pack_dir = data_dir / "stickers" / pack_id
            pack_dir.mkdir(parents=True, exist_ok=True)
            (pack_dir / "5").write_bytes(png_bytes)
            return None
        raise asyncio.TimeoutError()

    client.call = _fake_call  # type: ignore[method-assign]

    dest = await client.get_sticker(
        pack_id,
        5,
        tmp_path / "media",
        pack_key="k" * 32,
    )
    assert dest is not None
    assert dest.suffix == ".png"
    assert dest.read_bytes() == png_bytes


async def test_inbound_receive_can_issue_rpc_without_deadlocking_reader() -> None:
    """Regression guard for the _read_stdout ↔ _on_notify deadlock.

    Previously ``_dispatch`` awaited ``_on_notify`` inline inside
    ``_read_stdout``. Any inbound handler that issued a JSON-RPC call
    (``getSticker``, ``getAttachment``, etc.) deadlocked for the full
    15s ``_RPC_TIMEOUT`` because ``_read_stdout`` was the only task
    reading JSON-RPC responses from stdout.
    """
    import json as _json
    from types import SimpleNamespace
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    stdout_reader = asyncio.StreamReader()
    client = SignalSubprocessClient(account="+1")

    class _FakeStdin:
        def write(self, data: bytes) -> None:
            req = _json.loads(data.decode("utf-8"))
            resp = {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {"echo": req["params"]["seq"]},
            }
            stdout_reader.feed_data(
                (_json.dumps(resp) + "\n").encode("utf-8"),
            )

        async def drain(self) -> None:
            return None

    client._proc = SimpleNamespace(  # type: ignore[assignment]
        returncode=None,
        stdin=_FakeStdin(),
        stdout=stdout_reader,
        stderr=None,
        terminate=lambda: None,
        kill=lambda: None,
        wait=AsyncMock(return_value=0),
    )
    client._connected.set()

    seen: List[int] = []
    done = asyncio.Event()

    async def _on_notify(params: Dict[str, Any]) -> None:
        seq = params["seq"]
        res = await client.call("getSticker", {"seq": seq}, timeout=2.0)
        seen.append(res["echo"])
        if len(seen) == 2:
            done.set()

    client._on_notify = _on_notify
    reader_task = asyncio.create_task(client._read_stdout())

    try:
        for seq in (1, 2):
            notif = {
                "jsonrpc": "2.0",
                "method": "receive",
                "params": {"seq": seq},
            }
            stdout_reader.feed_data(
                (_json.dumps(notif) + "\n").encode("utf-8"),
            )
        await asyncio.wait_for(done.wait(), timeout=2.0)
        assert seen == [1, 2]
    finally:
        stdout_reader.feed_eof()
        await asyncio.wait_for(reader_task, timeout=2.0)
        await client.disconnect()


async def test_inbound_png_sticker_preserves_png_mime(tmp_path) -> None:
    """PNG/APNG inbound stickers must keep ``image/png`` rather than
    hardcoded ``image/webp``."""
    enqueue_calls: List[Any] = []
    ch = _make_channel()
    ch._media_dir = tmp_path / "media"
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True

    png_path = ch._media_dir / "signal_sticker_e7ed66af_14.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(b"\x89PNG\r\n\x1a\nPNGDATA")

    async def _fake_get_sticker(*_args, **_kwargs):
        return png_path

    ch.client.get_sticker = _fake_get_sticker  # type: ignore[method-assign]

    recorded: List[List[Dict[str, str]]] = []
    orig_record = ch._record_inbound_media

    def _spy_record(bucket, ts, media):
        recorded.append(list(media))
        return orig_record(bucket, ts, media)

    ch._record_inbound_media = _spy_record  # type: ignore[method-assign]

    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85298765432",
                "sourceUuid": "abcd1234-0000-0000-0000-000000000000",
                "timestamp": 1795851800000,
                "dataMessage": {
                    "sticker": {
                        "packId": "e7ed66afeee9ab3da0cb7d3356ddf2a5",
                        "stickerId": 14,
                    },
                },
            },
        },
    )

    assert len(enqueue_calls) == 1
    assert len(recorded) == 1
    assert recorded[0][0]["type"] == "image/png"
    assert recorded[0][0]["path"] == str(png_path)


# ───────────────────────── subprocess client: orphan reap ──────────


async def test_reap_account_orphans_sigterms_matches_and_noops_otherwise(
    monkeypatch,
) -> None:
    """The pre-spawn reap step must target ONLY signal-cli pids that
    match our account AND aren't the current self._proc — killing
    anything else would be a footgun for devs running parallel
    signal-cli on other accounts."""
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("orphan reap is Linux-only")

    from qwenpaw.app.channels.signal import subprocess_client as sc

    client = sc.SignalSubprocessClient(account="+1")
    client._proc = None

    kills: List[Dict[str, Any]] = []

    def _fake_kill(pid, sig):
        kills.append({"pid": pid, "sig": int(sig)})

    monkeypatch.setattr(sc.os, "kill", _fake_kill)

    # First probe returns an orphan; second probe (after grace) says
    # it's gone — simulating SIGTERM taking effect quickly.
    state = {"calls": 0}

    def _fake_iter(account):
        state["calls"] += 1
        if state["calls"] == 1:
            return [9999]
        return []

    monkeypatch.setattr(sc, "_iter_signal_cli_pids", _fake_iter)

    await client._reap_account_orphans()

    assert len(kills) == 1
    assert kills[0]["pid"] == 9999
    # First call should be SIGTERM, not SIGKILL.
    import signal as _sig

    assert kills[0]["sig"] == int(_sig.SIGTERM)


async def test_reap_account_orphans_escalates_to_sigkill(monkeypatch) -> None:
    """An orphan that shrugs off SIGTERM must get SIGKILL — otherwise
    the next signal-cli stalls on the file lock indefinitely."""
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("orphan reap is Linux-only")

    from qwenpaw.app.channels.signal import subprocess_client as sc

    client = sc.SignalSubprocessClient(account="+1")
    client._proc = None

    kills: List[Dict[str, Any]] = []

    def _fake_kill(pid, sig):
        kills.append({"pid": pid, "sig": int(sig)})

    monkeypatch.setattr(sc.os, "kill", _fake_kill)

    # Orphan survives all probes — must end in SIGKILL.
    monkeypatch.setattr(
        sc,
        "_iter_signal_cli_pids",
        lambda _acct: [4242],
    )

    # Speed up the wait loop so the test isn't slow.
    async def _fast_sleep(_):
        return None

    monkeypatch.setattr(sc.asyncio, "sleep", _fast_sleep)

    await client._reap_account_orphans()

    import signal as _sig

    sigs = [k["sig"] for k in kills]
    assert int(_sig.SIGTERM) in sigs
    assert int(_sig.SIGKILL) in sigs


async def test_reap_ignores_self_child(monkeypatch) -> None:
    """Our own live child (self._proc.pid) must never be treated as
    an orphan — that would just kill the signal-cli we want to
    keep."""
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("orphan reap is Linux-only")

    from qwenpaw.app.channels.signal import subprocess_client as sc

    client = sc.SignalSubprocessClient(account="+1")

    class _FakeProc:
        pid = 12345

    client._proc = _FakeProc()  # type: ignore[assignment]

    kills: List[int] = []
    monkeypatch.setattr(sc.os, "kill", lambda pid, sig: kills.append(pid))
    monkeypatch.setattr(
        sc,
        "_iter_signal_cli_pids",
        lambda _acct: [12345, 67890],
    )

    async def _fast_sleep(_):
        return None

    monkeypatch.setattr(sc.asyncio, "sleep", _fast_sleep)
    # Also keep the post-SIGTERM probe deterministic.
    call = {"n": 0}

    def _iter(_acct):
        call["n"] += 1
        if call["n"] == 1:
            return [12345, 67890]
        return [12345]  # our child still running; orphan gone

    monkeypatch.setattr(sc, "_iter_signal_cli_pids", _iter)

    await client._reap_account_orphans()
    assert kills == [
        67890,
    ], f"expected only the orphan to be signalled, got {kills}"


async def test_iter_signal_cli_pids_filters_own_children_via_ppid(
    tmp_path,
    monkeypatch,
) -> None:
    """The crash loop in prod was caused by ``_iter_signal_cli_pids``
    returning every signal-cli matching the account, including
    children of our own copaw process (i.e. spawns from a parallel
    supervise task during agent hot-reload).  The reaper then
    SIGTERM'd those, killing live signal-cli daemons every <1s.

    Real fix: filter by ``PPid`` from ``/proc/<pid>/status``.  A
    process whose parent IS the current copaw is never an orphan.
    Only init-adopted (PPid==1) or other-parent processes qualify
    for reaping.
    """
    import os
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("/proc-based reap is Linux-only")

    from qwenpaw.app.channels.signal import subprocess_client as sc

    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    my_pid = os.getpid()
    my_uid = os.getuid()

    def _make_pid(pid: int, ppid: int, account: str) -> None:
        d = fake_proc / str(pid)
        d.mkdir()
        (d / "status").write_text(
            f"Name:\tjava\nUid:\t{my_uid}\t{my_uid}\t{my_uid}\t{my_uid}\n"
            f"PPid:\t{ppid}\n",
            encoding="utf-8",
        )
        # cmdline is null-separated argv.
        argv = [
            "signal-cli",
            "-c",
            "/data",
            "-a",
            account,
            "--output=json",
            "jsonRpc",
        ]
        (d / "cmdline").write_bytes(b"\x00".join(a.encode() for a in argv))

    # Three candidates on the same account:
    #   our own child  (PPid = copaw)        → must NOT be reaped
    #   reparented orphan (PPid = 1)         → must be reaped
    #   live foreign signal-cli (PPid = 999) → must be reaped
    _make_pid(11111, my_pid, "+8521")  # our child
    _make_pid(22222, 1, "+8521")  # init-adopted orphan
    _make_pid(33333, 999, "+8521")  # foreign-parent
    _make_pid(44444, my_pid, "+8522")  # different account, our child
    _make_pid(55555, 1, "+8522")  # different account orphan

    hits = sc._iter_signal_cli_pids(
        "+8521",
        _proc_dir_override=fake_proc,
    )
    # Our own child must be excluded; orphan + foreign-parent included.
    assert sorted(hits) == [
        22222,
        33333,
    ], f"expected only orphans on +8521, got {sorted(hits)}"
    # Different-account scan must skip the wrong-account orphan +
    # our own child, returning only the init-adopted orphan on the
    # second account.
    hits_other = sc._iter_signal_cli_pids(
        "+8522",
        _proc_dir_override=fake_proc,
    )
    assert hits_other == [
        55555,
    ], f"expected only init-adopted orphan on +8522, got {hits_other}"


# ───────────────────────── subprocess client: pack RPCs ─────────────


async def test_list_sticker_packs_returns_array_on_list_result(
    tmp_path,
) -> None:
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _fake_call(method, params=None, timeout=None):
        assert method == "listStickerPacks"
        return [{"packId": "A" * 32, "title": "x"}]

    client.call = _fake_call  # type: ignore[method-assign]
    packs = await client.list_sticker_packs()
    assert len(packs) == 1
    assert packs[0]["title"] == "x"


async def test_list_sticker_packs_tolerates_packs_key_wrapper() -> None:
    """signal-cli older versions wrap the array in ``{packs: [...]}``.
    The client should unwrap that shape transparently."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _fake_call(method, params=None, timeout=None):
        return {"packs": [{"packId": "B", "title": "y"}]}

    client.call = _fake_call  # type: ignore[method-assign]
    packs = await client.list_sticker_packs()
    assert packs == [{"packId": "B", "title": "y"}]


async def test_list_sticker_packs_returns_empty_on_rpc_error() -> None:
    """Read-only RPC: failures surface as ``[]`` instead of a raise,
    so callers treat them as "no packs" — the tool layer already
    returns an empty array in that case."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _fake_call(method, params=None, timeout=None):
        raise RuntimeError("boom")

    client.call = _fake_call  # type: ignore[method-assign]
    assert await client.list_sticker_packs() == []


async def test_add_sticker_pack_uses_signal_art_uri() -> None:
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")
    calls: List[Dict[str, Any]] = []

    async def _fake_call(method, params=None, timeout=None):
        calls.append({"method": method, "params": params})
        return None

    client.call = _fake_call  # type: ignore[method-assign]

    ok = await client.add_sticker_pack("PACKID", "PACKKEY")
    assert ok is True
    assert calls == [
        {
            "method": "addStickerPack",
            "params": {
                "uri": (
                    "https://signal.art/addstickers/"
                    "#pack_id=PACKID&pack_key=PACKKEY"
                ),
            },
        },
    ]


async def test_upload_sticker_pack_handles_plain_url_string() -> None:
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _fake_call(method, params=None, timeout=None):
        assert method == "uploadStickerPack"
        assert params == {"path": "/tmp/pack/manifest.json"}
        return "https://signal.art/addstickers/#pack_id=X&pack_key=Y"

    client.call = _fake_call  # type: ignore[method-assign]

    url = await client.upload_sticker_pack("/tmp/pack/manifest.json")
    assert url == "https://signal.art/addstickers/#pack_id=X&pack_key=Y"


async def test_upload_sticker_pack_handles_dict_url_field() -> None:
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+1")

    async def _fake_call(method, params=None, timeout=None):
        return {"url": "https://signal.art/addstickers/#pack_id=Z&pack_key=W"}

    client.call = _fake_call  # type: ignore[method-assign]

    url = await client.upload_sticker_pack("/x.json")
    assert url == "https://signal.art/addstickers/#pack_id=Z&pack_key=W"


async def test_send_sticker_message_wires_sticker_param() -> None:
    """send with sticker param must NOT carry ``message`` — signal-cli
    routes the send purely on the sticker reference.  Bonus check:
    group vs DM target shape."""
    from qwenpaw.app.channels.signal.subprocess_client import (
        SignalSubprocessClient,
    )

    client = SignalSubprocessClient(account="+85200000001")
    calls: List[Dict[str, Any]] = []

    async def _fake_call(method, params=None, timeout=None):
        calls.append({"method": method, "params": params})
        return {"timestamp": 42}

    client.call = _fake_call  # type: ignore[method-assign]

    # DM
    ts = await client.send_sticker_message(
        "+85298765432",
        "PACKID",
        3,
        is_group=False,
    )
    assert ts == 42
    dm_params = calls[0]["params"]
    assert dm_params["sticker"] == "PACKID:3"
    # signal-cli 0.14.x's documented JSON-RPC schema for ``send``
    # uses singular ``recipient`` (still accepts plural
    # ``recipients`` as a compat fallback, but using the canonical
    # field avoids any version-specific routing quirks for sticker
    # sends — observed in prod where ``recipients`` made 0.14.3
    # render as a non-sticker payload on the receiver).
    assert dm_params["recipient"] == ["+85298765432"]
    assert "recipients" not in dm_params
    assert "groupId" not in dm_params

    # Group
    ts2 = await client.send_sticker_message(
        "GROUPBASE64==",
        "PACKID",
        0,
        is_group=True,
    )
    assert ts2 == 42
    grp_params = calls[1]["params"]
    assert grp_params["groupId"] == "GROUPBASE64=="
    assert "recipient" not in grp_params
    assert "recipients" not in grp_params


# ───────────────────────────── mention prefix collision ──────────────


def test_is_mentioned_plain_text_phone() -> None:
    """Account +85200000005 in body '@+85200000005 hello' → mentioned."""
    ch = _make_channel(account="+85200000005", account_uuid="")
    assert ch._is_bot_mentioned({}, "@+85200000005 hello") is True


def test_is_mentioned_phone_prefix_no_false_positive() -> None:
    """Account +123 should NOT match body '@+12345 hi' (prefix collision)."""
    ch = _make_channel(account="+123", account_uuid="")
    assert ch._is_bot_mentioned({}, "@+12345 hi") is False


def test_is_mentioned_uuid_word_boundary() -> None:
    """UUID prefix requires a non-word char boundary (no substring match)."""
    ch = _make_channel(account="", account_uuid="447e")
    assert ch._is_bot_mentioned({}, "@447efoo") is False
    assert ch._is_bot_mentioned({}, "@447e hello") is True


def test_is_mentioned_via_structured_mention() -> None:
    """Structured mentions dict (from signal-cli) marks bot mentioned."""
    ch = _make_channel(
        account="+85200000001",
        account_uuid="00000000-0000-4000-a000-000000000000",
    )
    mentions = [{"uuid": "00000000-0000-4000-a000-000000000000"}]
    assert ch._is_bot_mentioned({"mentions": mentions}, "") is True


# ───────────────────────────── link-endpoint helpers ─────────────────


def test_read_signal_accounts_missing_file(tmp_path) -> None:
    from qwenpaw.app.routers.config import _read_signal_accounts

    res = _read_signal_accounts(tmp_path / "does-not-exist")
    assert res == {"accounts": []}


def test_read_signal_accounts_valid_file(tmp_path) -> None:
    import json as _json
    from qwenpaw.app.routers.config import _read_signal_accounts

    data_dir = tmp_path / "sig"
    (data_dir / "data").mkdir(parents=True)
    (data_dir / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [
                    {
                        "number": "+85200000005",
                        "uuid": "00000000-0000-4000-b000-000000000000",
                        "path": "some/path",
                    },
                ],
            },
        ),
    )
    res = _read_signal_accounts(data_dir)
    assert res["accounts"][0]["number"] == "+85200000005"
    assert res["accounts"][0]["uuid"].startswith("00000000")


def test_read_signal_accounts_malformed_file(tmp_path) -> None:
    """Garbage JSON → empty accounts (treated as not-linked)."""
    from qwenpaw.app.routers.config import _read_signal_accounts

    data_dir = tmp_path / "sig"
    (data_dir / "data").mkdir(parents=True)
    (data_dir / "data" / "accounts.json").write_text("not json {{")
    assert _read_signal_accounts(data_dir) == {"accounts": []}


def test_get_signal_link_state_idempotent() -> None:
    from qwenpaw.app.routers.config import _get_signal_link_state

    s1 = _get_signal_link_state("test-agent-zzz")
    s2 = _get_signal_link_state("test-agent-zzz")
    # Same dict object — idempotent and preserves in-flight state.
    assert s1 is s2
    assert s1["status"] == "idle"


# ───────────────────────────── auto-discover account_uuid ────────────
# Signal-UI @bot taps emit structured mentions carrying only the bot's
# ACI ``uuid`` (no phone, for privacy). If ``account_uuid`` is blank
# ``_is_bot_mentioned`` can't match ANY Signal-UI tap — only manually
# typed ``@+<number>`` forms. The channel now auto-populates
# ``account_uuid`` from signal-cli's own ``accounts.json`` on startup.


def test_auto_discover_account_uuid_from_accounts_json(tmp_path) -> None:
    import json as _json

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [
                    {
                        "number": "+85200000005",
                        "uuid": "00000000-0000-4000-8000-000000000003",
                        "path": "750890",
                    },
                ],
            },
        ),
    )
    uuid = SignalChannel._auto_discover_account_uuid(
        "+85200000005",
        tmp_path,
    )
    assert uuid == "00000000-0000-4000-8000-000000000003"


def test_auto_discover_account_uuid_lowercased(tmp_path) -> None:
    """Mixed-case UUIDs from signal-cli are normalized to lowercase so the
    equality check against structured mentions is case-insensitive."""
    import json as _json

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [{"number": "+1", "uuid": "AB-CD-EF"}],
            },
        ),
    )
    assert (
        SignalChannel._auto_discover_account_uuid("+1", tmp_path) == "ab-cd-ef"
    )


def test_auto_discover_account_uuid_missing_file(tmp_path) -> None:
    """Missing accounts.json → empty string (channel boots without UUID,
    falls back to plain-text mention detection)."""
    assert SignalChannel._auto_discover_account_uuid("+1", tmp_path) == ""


def test_auto_discover_account_uuid_wrong_account(tmp_path) -> None:
    """Account not listed → empty string (don't pick someone else's UUID)."""
    import json as _json

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [{"number": "+111", "uuid": "not-ours"}],
            },
        ),
    )
    assert SignalChannel._auto_discover_account_uuid("+999", tmp_path) == ""


def test_auto_discover_account_uuid_malformed_json(tmp_path) -> None:
    """Corrupt accounts.json → empty string, no exception."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text("garbage {{")
    assert SignalChannel._auto_discover_account_uuid("+1", tmp_path) == ""


def test_channel_auto_populates_account_uuid_when_unset(tmp_path) -> None:
    """End-to-end: constructing a SignalChannel with account_uuid=""
    pulls the UUID from data_dir/data/accounts.json."""
    import json as _json

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [
                    {
                        "number": "+85200000005",
                        "uuid": "00000000-0000-4000-b000-000000000000",
                    },
                ],
            },
        ),
    )
    ch = _make_channel(
        account="+85200000005",
        account_uuid="",
        data_dir=str(tmp_path),
    )
    assert ch._account_uuid == "00000000-0000-4000-b000-000000000000"


def test_channel_respects_explicit_account_uuid(tmp_path) -> None:
    """If caller provides account_uuid, discovery does NOT override it."""
    import json as _json

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [{"number": "+1", "uuid": "from-file"}],
            },
        ),
    )
    ch = _make_channel(
        account="+1",
        account_uuid="from-config",
        data_dir=str(tmp_path),
    )
    assert ch._account_uuid == "from-config"


def test_mention_detection_after_auto_discover_fixes_ui_tap(tmp_path) -> None:
    """Regression: Signal-UI @bot tap (structured mention, UUID-only)
    is now correctly recognised as a bot mention after auto-discovery.
    Before the fix, ``account_uuid=""`` made the structured check
    always fall through to plain-text, which missed UUID-only mentions
    entirely."""
    import json as _json

    bot_uuid = "00000000-0000-4000-8000-000000000003"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "accounts.json").write_text(
        _json.dumps(
            {
                "accounts": [{"number": "+85200000005", "uuid": bot_uuid}],
            },
        ),
    )
    ch = _make_channel(
        account="+85200000005",
        account_uuid="",
        data_dir=str(tmp_path),
    )
    # Typical UI-tap payload: structured mention carries ACI only.
    data_message = {"mentions": [{"uuid": bot_uuid}]}
    assert ch._is_bot_mentioned(data_message, "hello bot") is True


# ───────────────────────────── _expand_mentions round-trip ───────────
# _expand_mentions used to truncate UUIDs to 8 chars (``uuid:abc12345``)
# for the bot's context — minor token saving but fatal on outbound:
# the 8-char prefix is not a valid Signal ACI, so signal-cli could not
# resolve the contact and the mention was dropped, leaving raw UUID text
# in the recipient's view. We now emit the full UUID so the outbound
# parser can round-trip the mention back into a proper structured form.


def test_expand_mentions_uuid_only_emits_full_uuid() -> None:
    """When signal-cli gives us a UUID-only mention (privacy: no phone),
    ``_expand_mentions`` now emits ``uuid:<full>`` instead of the
    truncated ``uuid:<8char>`` form, so outbound round-trip works."""
    ch = _make_channel()
    full = "00000000-0000-4000-8000-000000000001"
    mentions = [
        {"start": 0, "length": 1, "uuid": full, "name": "Alice"},
    ]
    body = "￼ hey"
    expanded = ch._expand_mentions(body, mentions)
    # Must contain the full UUID, not just the 8-char prefix.
    assert full in expanded
    # Format: "@uuid:<full> (Name) hey"
    assert expanded.startswith(f"@uuid:{full}")


def test_expand_mentions_prefers_phone_over_uuid() -> None:
    """When a mention has both, the text form uses the phone number
    (shorter and rounds-trips via the phone-bare regex)."""
    ch = _make_channel()
    mentions = [
        {
            "start": 0,
            "length": 1,
            "number": "+85200000001",
            "uuid": "00000000-0000-4000-8000-000000000001",
            "name": "Alice",
        },
    ]
    expanded = ch._expand_mentions("￼ hi", mentions)
    assert "+85200000001" in expanded
    # UUID must NOT leak into the bot's view when phone is available.
    assert "uuid:" not in expanded


# ===================================================================
# TestLocalTimestampShared
# ===================================================================


def test_signal_imports_shared_timestamp_helper():
    """Signal must use the same ``_format_local_timestamp`` helper
    as WhatsApp so the envelope timestamp shape stays consistent
    across channels — agents can rely on a single regex to extract
    the time."""
    from qwenpaw.app.channels.signal import channel as sig_mod
    from qwenpaw.app.channels._format import format_local_timestamp

    # Same callable, not a re-implementation.
    assert sig_mod._format_local_timestamp is format_local_timestamp


def test_signal_timestamp_renders_in_local_tz():
    """Smoke test: the helper produces a parseable local-tz
    string for the kind of epoch values Signal hands us."""
    from qwenpaw.app.channels.signal import channel as sig_mod

    out = sig_mod._format_local_timestamp(1777106276, style="short")
    # Format: YYYY-MM-DD HH:MM <ZONE>
    assert "-04-" in out
    assert ":" in out


# ───────────────────────────── quote cache (filename embedding) ──────


def test_chat_bucket_uses_group_prefix_when_group_id_present() -> None:
    assert SignalChannel._chat_bucket("GID==", "+852123") == "g:GID=="
    assert SignalChannel._chat_bucket("", "+85298765432") == "dm:+85298765432"
    assert SignalChannel._chat_bucket("", "") == ""


def test_safe_bucket_token_sanitizes_filename_unsafe_chars() -> None:
    # Group IDs are base64-ish and contain +/= ; phone numbers start
    # with +.  The on-disk filename must round-trip through glob safely.
    assert SignalChannel._safe_bucket_token("g:AAA/BBB+CCC==") == (
        "g_AAA_BBB_CCC__"
    )
    assert SignalChannel._safe_bucket_token("dm:+85298765432") == (
        "dm__85298765432"
    )


def test_guess_mime_prefers_extension_then_header(tmp_path) -> None:
    jpg = tmp_path / "foo.jpg"
    jpg.write_bytes(b"\xff\xd8\xff" + b"x" * 16)
    assert SignalChannel._guess_mime(jpg) == "image/jpeg"

    # No extension → falls through to header sniff.
    noext = tmp_path / "noextfile"
    noext.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 16)
    assert SignalChannel._guess_mime(noext) == "image/png"


def test_record_then_lookup_inbound_media_round_trip(tmp_path) -> None:
    """Hard-link a source file into the embed-named slot, glob it back."""
    ch = _make_channel()
    ch._media_dir = tmp_path

    src = tmp_path / "att-abc.jpg"
    src.write_bytes(b"\xff\xd8\xff" + b"x" * 64)

    bucket = "dm:+85298765432"
    ts = 1_700_000_000_001

    ch._record_inbound_media(
        bucket,
        ts,
        [{"path": str(src), "type": "image/jpeg"}],
    )

    hits = ch._lookup_inbound_media(bucket, ts)
    assert len(hits) == 1
    assert "image/jpeg" in hits[0]["type"]
    assert Path(hits[0]["path"]).is_file()
    # Embedded filename encodes both bucket and timestamp.
    assert f"sig_dm__85298765432_{ts}_" in hits[0]["path"]


def test_lookup_inbound_media_survives_simulated_restart(tmp_path) -> None:
    """The whole point of filename embedding: a new channel instance
    with the same media_dir sees previously-embedded files via glob,
    no in-memory state required."""
    ch_a = _make_channel()
    ch_a._media_dir = tmp_path
    src = tmp_path / "live.jpg"
    src.write_bytes(b"\xff\xd8\xff" + b"x" * 32)
    bucket = "g:GID=="
    ts = 1_700_000_001_234
    ch_a._record_inbound_media(
        bucket,
        ts,
        [{"path": str(src), "type": "image/jpeg"}],
    )

    # Fresh channel, same media_dir — no shared in-memory state.
    ch_b = _make_channel()
    ch_b._media_dir = tmp_path
    hits = ch_b._lookup_inbound_media(bucket, ts)
    assert len(hits) == 1
    assert Path(hits[0]["path"]).is_file()


def test_record_inbound_media_is_idempotent(tmp_path) -> None:
    ch = _make_channel()
    ch._media_dir = tmp_path
    src = tmp_path / "dup.jpg"
    src.write_bytes(b"\xff\xd8\xff" + b"x" * 16)
    bucket = "dm:+85298765432"
    ts = 42

    for _ in range(3):
        ch._record_inbound_media(
            bucket,
            ts,
            [{"path": str(src), "type": "image/jpeg"}],
        )

    # Glob should still see exactly one embedded file (no _1 / _2 / etc.)
    matches = list(tmp_path.glob(f"sig_dm__85298765432_{ts}_*"))
    assert len(matches) == 1


def test_lookup_returns_empty_when_bucket_or_ts_missing(tmp_path) -> None:
    ch = _make_channel()
    ch._media_dir = tmp_path
    assert ch._lookup_inbound_media("", 123) == []
    assert ch._lookup_inbound_media("dm:x", 0) == []


async def test_extract_quote_uses_cached_path_when_available(tmp_path) -> None:
    """Quote handler must short-circuit to the cache when an embedded
    file exists for (bucket, quote.id) — this is the whole reason the
    cache exists (signal-cli quotes can't be re-downloaded for bot's
    own outbound)."""
    ch = _make_channel()
    ch._media_dir = tmp_path

    bucket = "dm:+85298765432"
    quote_ts = 1_778_916_478_789
    src = tmp_path / "bot_image.jpg"
    src.write_bytes(b"\xff\xd8\xff" + b"x" * 64)
    ch._record_inbound_media(
        bucket,
        quote_ts,
        [{"path": str(src), "type": "image/jpeg"}],
    )

    # download_attachment must NOT be called when cache hits.
    ch.client.download_attachment = AsyncMock(
        side_effect=AssertionError("cache hit should skip download"),
    )

    data_message = {
        "quote": {
            "text": "look at this",
            "author": "+85298765432",
            "id": quote_ts,
            "attachments": [
                {
                    "contentType": "image/jpeg",
                    "fileName": "bot_image.jpg",
                    # No "id" — the bot's own outbound has no
                    # download key, which is the entire reason
                    # the cache exists.
                },
            ],
        },
    }

    parts = await ch._extract_quote_content(data_message, bucket)
    images = [p for p in parts if getattr(p, "type", None) == "image"]
    assert len(images) == 1
    text_block = next(p for p in parts if hasattr(p, "text"))
    # Embedded filename, not the original src name.
    assert "sig_dm__85298765432_" in text_block.text
    assert "image:" in text_block.text


# ───────────────────────────── send_content_parts override ──────────


async def test_send_content_parts_routes_text_and_media_separately(
    tmp_path,
) -> None:
    """The override exists to stop duplicate sending: with an
    ImageContent + TextContent reply, base's default would have
    appended ``[Image: <url>]`` to the body AND called send_media,
    so the image went out twice (once as regex-extracted attachment,
    once as native).  Our override sends one text msg + one media
    msg, full stop."""
    from qwenpaw.schemas import (
        ImageContent as ImgC,
        TextContent as TxtC,
    )

    ch = _make_channel()
    ch.client.connected = True
    ch._media_dir = tmp_path

    img = tmp_path / "outbound.jpg"
    img.write_bytes(b"\xff\xd8\xff" + b"x" * 32)

    await ch.send_content_parts(
        "+85298765432",
        [
            TxtC(type=ContentType.TEXT, text="here you go"),
            ImgC(type=ContentType.IMAGE, image_url=str(img)),
        ],
    )

    # Two send_message calls: one text (no [Image: ...] appended),
    # one media-only attachment.
    assert len(ch.client.sent) == 2
    text_frame = ch.client.sent[0]
    media_frame = ch.client.sent[1]
    assert "[Image:" not in text_frame["text"]
    assert text_frame["text"].strip() == "here you go"
    assert not text_frame["attachments"]
    assert media_frame["attachments"] == [str(img)]


async def test_send_media_records_outbound_to_cache(tmp_path) -> None:
    """After send_media, a later quote-lookup keyed on the returned
    timestamp must find the embedded copy."""
    from qwenpaw.schemas import (
        ImageContent as ImgC,
    )

    ch = _make_channel()
    ch.client.connected = True
    ch._media_dir = tmp_path

    img = tmp_path / "out.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 32)

    await ch.send_media(
        "+85298765432",
        ImgC(type=ContentType.IMAGE, image_url=str(img)),
    )

    sent_ts = 1_700_000_000  # FakeClient.send_message returns this.
    hits = ch._lookup_inbound_media("dm:+85298765432", sent_ts)
    assert len(hits) == 1
    assert hits[0]["type"].startswith("image/")


# ───────────────────────────── inbound + require_mention ─────────────


async def test_require_mention_drop_still_caches_inbound_media(
    tmp_path,
) -> None:
    """User's explicit ask: in a group with require_mention=True,
    if Alice (allowed sender) sends an image without @-tagging the
    bot, the bot must NOT process the message but MUST still embed
    the file — so a later @-mentioned reply quoting Alice's image
    resolves the local path."""
    ch = _make_channel(require_mention=True, group_policy="open")
    ch.client.connected = True
    ch._media_dir = tmp_path
    ch._enqueue = lambda _r: (_ for _ in ()).throw(
        AssertionError("require_mention should not enqueue"),
    )

    # Fake the per-attachment download.
    fake_path = tmp_path / "alice_img.jpg"
    fake_path.write_bytes(b"\xff\xd8\xff" + b"x" * 64)
    ch.client.download_attachment = AsyncMock(return_value=fake_path)

    group_id = "GID=="
    ts = 1_700_000_500
    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85211111111",
                "sourceName": "Alice",
                "timestamp": ts,
                "dataMessage": {
                    "message": "no mention",
                    "groupInfo": {"groupId": group_id},
                    "attachments": [
                        {"id": "att-x", "contentType": "image/jpeg"},
                    ],
                },
            },
        },
    )

    hits = ch._lookup_inbound_media(f"g:{group_id}", ts)
    assert len(hits) == 1
    assert Path(hits[0]["path"]).is_file()


async def test_out_of_allowlist_group_does_not_cache(tmp_path) -> None:
    """Defence: groups blocked by allowlist should NOT embed — we
    don't keep evidence for conversations the bot has no business
    processing."""
    ch = _make_channel(
        group_policy="allowlist",
        groups=["OTHER_GID"],
    )
    ch.client.connected = True
    ch._media_dir = tmp_path

    fake = tmp_path / "blocked.jpg"
    fake.write_bytes(b"\xff\xd8\xff" + b"x" * 32)
    ch.client.download_attachment = AsyncMock(return_value=fake)

    group_id = "GID=="
    ts = 1_700_000_777
    await ch._on_notification(
        {
            "envelope": {
                "sourceNumber": "+85211111111",
                "timestamp": ts,
                "dataMessage": {
                    "groupInfo": {"groupId": group_id},
                    "attachments": [
                        {"id": "att-y", "contentType": "image/jpeg"},
                    ],
                },
            },
        },
    )

    assert ch._lookup_inbound_media(f"g:{group_id}", ts) == []


# ───────────────────────────── outbound→quote round-trip ─────────────


async def test_outbound_image_then_inbound_quote_resolves_local_path(
    tmp_path,
) -> None:
    """The headline scenario: bot sends image, user quotes it,
    quote handler returns ImageContent with the embedded path.
    This is what was previously surfacing as 'Media: image/jpeg'
    with no path because signal-cli's quote envelope can't be
    re-downloaded for outbound parents."""
    from qwenpaw.schemas import (
        ImageContent as ImgC,
    )

    ch = _make_channel()
    ch.client.connected = True
    ch._media_dir = tmp_path

    # 1. Bot sends an image to a DM.
    img = tmp_path / "kayan_out.jpg"
    img.write_bytes(b"\xff\xd8\xff" + b"x" * 64)
    await ch.send_media(
        "+85298765432",
        ImgC(type=ContentType.IMAGE, image_url=str(img)),
    )
    # FakeClient.send_message returned 1_700_000_000 — the user's
    # quote.id should match.
    sent_ts = 1_700_000_000

    # 2. User replies, quoting the bot's image.
    parts = await ch._extract_quote_content(
        {
            "quote": {
                "text": "nice",
                "author": "+85298765432",
                "id": sent_ts,
                "attachments": [
                    {"contentType": "image/jpeg"},  # no id — bot outbound
                ],
            },
        },
        "dm:+85298765432",
    )

    images = [p for p in parts if getattr(p, "type", None) == "image"]
    assert len(images) == 1
    text = next(p.text for p in parts if hasattr(p, "text")).lower()
    assert "image:" in text
    assert "sig_dm__85298765432_" in text


# ───────────────────── access control whitelist ──────────────────────
# Upstream access_control_dm/_group flags checked against the workspace
# access_control.json whitelist. Groups listed in `groups` answer
# everyone; other groups only whitelisted senders.


def _make_acl_channel(tmp_path, whitelist, **overrides):
    from unittest.mock import MagicMock

    from qwenpaw.app.channels.access_control import get_access_control_store

    store = get_access_control_store(tmp_path)
    for user_id in whitelist:
        store.add_to_whitelist("signal", user_id)
    ch = _make_channel(**overrides)
    ch.set_workspace(MagicMock(workspace_dir=str(tmp_path)))
    enqueue_calls: List[Any] = []
    ch._enqueue = enqueue_calls.append
    ch.client.connected = True
    return ch, enqueue_calls


def _acl_notification(number, uuid, group_id=""):
    data: Dict[str, Any] = {"message": "hi bot"}
    if group_id:
        data = {
            "message": "@+85200000001 hi bot",
            "mentions": [{"number": "+85200000001", "start": 0, "length": 1}],
            "groupInfo": {"groupId": group_id},
        }
    return {
        "envelope": {
            "sourceNumber": number,
            "sourceUuid": uuid,
            "sourceName": "Someone",
            "timestamp": 1_700_000_000,
            "dataMessage": data,
        },
    }


_STRANGER_UUID = "ffffffff-0000-0000-0000-000000000000"
_FRIEND_UUID = "abcd1234-0000-0000-0000-000000000000"


async def test_acl_dm_from_whitelisted_phone_enqueued(tmp_path) -> None:
    ch, calls = _make_acl_channel(
        tmp_path,
        ["+85298765432"],
        access_control_dm=True,
    )
    await ch._on_notification(
        _acl_notification("+85298765432", _FRIEND_UUID),
    )
    assert len(calls) == 1


async def test_acl_dm_from_whitelisted_uuid_enqueued(tmp_path) -> None:
    """Number-privacy senders arrive without sourceNumber."""
    ch, calls = _make_acl_channel(
        tmp_path,
        [f"uuid:{_FRIEND_UUID}"],
        access_control_dm=True,
    )
    await ch._on_notification(_acl_notification(None, _FRIEND_UUID))
    assert len(calls) == 1


async def test_acl_dm_from_stranger_dropped_silently(tmp_path) -> None:
    ch, calls = _make_acl_channel(
        tmp_path,
        ["+85298765432"],
        access_control_dm=True,
    )
    await ch._on_notification(
        _acl_notification("+85299999999", _STRANGER_UUID),
    )
    assert calls == []
    assert ch.client.sent == []


async def test_acl_allowed_group_stranger_enqueued(tmp_path) -> None:
    ch, calls = _make_acl_channel(
        tmp_path,
        ["+85298765432"],
        access_control_group=True,
        require_mention=True,
        groups=["GID=="],
    )
    await ch._on_notification(
        _acl_notification("+85299999999", _STRANGER_UUID, group_id="GID=="),
    )
    assert len(calls) == 1


async def test_acl_unlisted_group_whitelisted_sender_enqueued(
    tmp_path,
) -> None:
    ch, calls = _make_acl_channel(
        tmp_path,
        ["+85298765432"],
        access_control_group=True,
        require_mention=True,
        groups=["OTHER=="],
    )
    await ch._on_notification(
        _acl_notification("+85298765432", _FRIEND_UUID, group_id="GID=="),
    )
    assert len(calls) == 1


async def test_acl_unlisted_group_stranger_kept_as_history(tmp_path) -> None:
    ch, calls = _make_acl_channel(
        tmp_path,
        ["+85298765432"],
        access_control_group=True,
        require_mention=True,
    )
    await ch._on_notification(
        _acl_notification("+85299999999", _STRANGER_UUID, group_id="GID=="),
    )
    assert calls == []
    history = ch._group_history["GID=="]
    assert len(history) == 1
    assert history[0]["body"].endswith("hi bot")


async def test_acl_base_gate_defers_to_channel_checks() -> None:
    """The base gate would reply with a pending/deny message keyed on
    the request sender; Signal enforces access itself."""
    ch = _make_channel(access_control_dm=True, access_control_group=True)
    assert ch.access_control_enabled is True
    payload = {
        "sender_id": "group:GID==",
        "meta": {"is_group": True},
    }
    assert await ch._access_control_gate(payload) is False


def test_acl_from_config_reads_flags() -> None:
    async def _noop_process(_request):
        if False:
            yield None  # pragma: no cover

    ch = SignalChannel.from_config(
        process=_noop_process,
        config={
            "enabled": True,
            "account": "+85200000001",
            "access_control_dm": True,
            "access_control_group": True,
        },
    )
    assert ch.access_control_dm is True
    assert ch.access_control_group is True


async def test_acl_update_config_reads_flags() -> None:
    ch = _make_channel()
    ch.client.connected = True
    assert await ch.update_config(
        {
            "enabled": True,
            "account": "+85200000001",
            "signal_cli_path": "signal-cli",
            "access_control_dm": True,
            "access_control_group": True,
        },
    )
    assert ch.access_control_dm is True
    assert ch.access_control_group is True
