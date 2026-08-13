# -*- coding: utf-8 -*-
"""Tool-guard approval prompts must reach the channel that asked.

``runtime/builder.py`` copies ``request.channel_instance`` into the guard
ctx as ``_channel_instance``, and ``ApprovalService._notify_channel`` uses
it to push the prompt.  It was set only in ``_stream_with_tracker``, so
every request arriving through the queue path (``_consume_with_tracker``
— WhatsApp, Signal, …) carried ``None``.  ``_notify_channel`` then took
its ``if channel_instance is None: return`` branch and dropped the prompt
without sending or logging, so the tool call blocked for the full 300s
timeout with nothing to explain it.  Live counts before the fix: 132
approval timeouts against 14 approvals.
"""

from types import SimpleNamespace

import pytest

from qwenpaw.app.approvals.service import ApprovalService
from qwenpaw.app.channels.base import BaseChannel


def _stub_channel(name="whatsapp", built=None):
    return SimpleNamespace(
        channel=name,
        build_agent_request_from_native=lambda _p: built
        or SimpleNamespace(session_id="s", input="i"),
    )


class TestPayloadToRequestAttachesChannel:
    """Every entry path builds its request here, so this is the one place
    the handle has to be attached."""

    def test_native_payload_gets_the_channel(self):
        stub = _stub_channel()

        request = BaseChannel._payload_to_request(stub, {"text": "hi"})

        assert request.channel_instance is stub

    def test_passthrough_payload_gets_the_channel(self):
        """A payload that already looks like an AgentRequest is returned
        as-is — that is the queue path that used to lose the handle."""
        stub = _stub_channel()
        payload = SimpleNamespace(session_id="whatsapp:+123", input="hi")

        request = BaseChannel._payload_to_request(stub, payload)

        assert request is payload
        assert request.channel_instance is stub

    def test_none_payload_still_rejected(self):
        with pytest.raises(ValueError):
            BaseChannel._payload_to_request(_stub_channel(), None)

    def test_unattachable_payload_warns_rather_than_raising(self, caplog):
        """A payload that cannot take the attribute must not break the
        turn — but it must say so, since the symptom is otherwise an
        unexplained 300s stall."""

        class _Frozen:
            __slots__ = ("session_id", "input")

            def __init__(self):
                self.session_id = "s"
                self.input = "i"

        stub = _stub_channel()
        payload = _Frozen()

        with caplog.at_level("WARNING"):
            request = BaseChannel._payload_to_request(stub, payload)

        assert request is payload
        assert "channel_instance" in caplog.text


class TestNotifyChannelIsNeverSilent:
    @pytest.mark.asyncio
    async def test_missing_handle_is_logged(self, caplog):
        """The branch that hid the bug. The tool call still blocks until
        it times out, so a dropped prompt has to be visible."""
        pending = SimpleNamespace(
            channel="whatsapp",
            extra={},
            request_id="abcd1234efgh",
            agent_id="default",
            owner_agent_id="default",
            session_id="whatsapp:+123",
            root_session_id="whatsapp:+123",
        )

        with caplog.at_level("WARNING"):
            await ApprovalService()._notify_channel(pending, "body")

        assert "abcd1234" in caplog.text
        assert "whatsapp" in caplog.text

    @pytest.mark.asyncio
    async def test_console_returns_without_warning(self, caplog):
        """The Console polls for pending approvals, so it has no push to
        drop — staying quiet there is correct, not a silent failure."""
        pending = SimpleNamespace(
            channel="console",
            extra={},
            request_id="abcd1234efgh",
            agent_id="default",
            owner_agent_id="default",
            session_id="console:1",
            root_session_id="console:1",
        )

        with caplog.at_level("WARNING"):
            await ApprovalService()._notify_channel(pending, "body")

        assert caplog.text == ""

    @pytest.mark.asyncio
    async def test_handle_present_sends_the_prompt(self):
        sent = {}

        async def _send(**kwargs):
            sent.update(kwargs)

        pending = SimpleNamespace(
            channel="whatsapp",
            extra={
                "_channel_instance": SimpleNamespace(
                    send_approval_notification=_send,
                ),
            },
            request_id="abcd1234efgh",
            agent_id="default",
            owner_agent_id="default",
            session_id="whatsapp:+123",
            root_session_id="whatsapp:+123",
            user_id="+123",
            tool_name="Bash",
            severity="HIGH",
        )

        await ApprovalService()._notify_channel(pending, "body")

        assert sent["request_id"] == "abcd1234efgh"
        assert sent["tool_name"] == "Bash"
        assert sent["session_id"] == "whatsapp:+123"
