# -*- coding: utf-8 -*-
"""Tests for QwenPawAgent._drain_pending_steer_messages.

The drain is the consumer side of the steer pipeline: input queued on
``TaskTracker.enqueue_pending_input`` while a run is active must land in
the agent context before the next model call.
"""
from types import SimpleNamespace

import pytest

from agentscope.message import Msg, TextBlock

from qwenpaw.agents.react_agent import QwenPawAgent


class _FakeTracker:
    def __init__(self, pending=None):
        self.pending = list(pending or [])
        self.drained_keys = []

    async def drain_pending_input(self, run_key):
        self.drained_keys.append(run_key)
        out, self.pending = self.pending, []
        return out


class _FakeChatManager:
    def __init__(self, chat_id="chat-123"):
        self.chat_id = chat_id
        self.calls = []

    async def get_chat_id_by_session(self, session_id, channel, user_id=None):
        self.calls.append((session_id, channel, user_id))
        return self.chat_id


def _make_agent(request_context):
    """Bare QwenPawAgent with only the attrs the drain touches."""
    agent = object.__new__(QwenPawAgent)
    agent._request_context = request_context
    agent.state = SimpleNamespace(context=[])
    return agent


def _user_msg(text):
    return Msg(
        name="user",
        role="user",
        content=[TextBlock(type="text", text=text)],
    )


@pytest.mark.asyncio
async def test_drain_inserts_pending_msgs_into_context():
    msg = _user_msg("actually, use Python instead")
    tracker = _FakeTracker(pending=[msg])
    agent = _make_agent(
        {
            "task_tracker": tracker,
            "chat_id": "chat-123",
        },
    )

    count = await agent._drain_pending_steer_messages()

    assert count == 1
    assert agent.state.context == [msg]
    assert tracker.drained_keys == ["chat-123"]


@pytest.mark.asyncio
async def test_drain_resolves_and_caches_chat_id():
    msg = _user_msg("steer me")
    tracker = _FakeTracker(pending=[msg])
    chat_manager = _FakeChatManager(chat_id="chat-abc")
    rc = {
        "task_tracker": tracker,
        "chat_manager": chat_manager,
        "session_id": "console:user1",
        "channel": "console",
        "user_id": "user1",
    }
    agent = _make_agent(rc)

    count = await agent._drain_pending_steer_messages()

    assert count == 1
    assert chat_manager.calls == [("console:user1", "console", "user1")]
    assert rc["chat_id"] == "chat-abc"

    # Second drain reuses the cached chat_id — no second lookup.
    tracker.pending = [_user_msg("more")]
    await agent._drain_pending_steer_messages()
    assert len(chat_manager.calls) == 1


@pytest.mark.asyncio
async def test_drain_flattens_lists_and_wraps_strings():
    msgs = [_user_msg("a"), _user_msg("b")]
    tracker = _FakeTracker(pending=[msgs, "raw text"])
    agent = _make_agent(
        {
            "task_tracker": tracker,
            "chat_id": "chat-123",
        },
    )

    count = await agent._drain_pending_steer_messages()

    assert count == 3
    assert agent.state.context[:2] == msgs
    wrapped = agent.state.context[2]
    assert wrapped.role == "user"
    assert wrapped.get_text_content() == "raw text"


@pytest.mark.asyncio
async def test_drain_after_final_text_appends_no_repeat_hint():
    msg = _user_msg("one more thing")
    tracker = _FakeTracker(pending=[msg])
    agent = _make_agent(
        {
            "task_tracker": tracker,
            "chat_id": "chat-123",
        },
    )

    count = await agent._drain_pending_steer_messages(after_final_text=True)

    assert count == 1
    assert len(agent.state.context) == 2
    assert agent.state.context[0] is msg
    hint = agent.state.context[1]
    assert hint.role == "user"
    assert "Do not repeat" in hint.get_text_content()


@pytest.mark.asyncio
async def test_drain_mid_turn_has_no_hint():
    msg = _user_msg("mid-turn steer")
    tracker = _FakeTracker(pending=[msg])
    agent = _make_agent(
        {
            "task_tracker": tracker,
            "chat_id": "chat-123",
        },
    )

    count = await agent._drain_pending_steer_messages()

    assert count == 1
    assert agent.state.context == [msg]


@pytest.mark.asyncio
async def test_drain_noop_without_tracker():
    agent = _make_agent({})
    assert await agent._drain_pending_steer_messages() == 0
    assert agent.state.context == []


@pytest.mark.asyncio
async def test_drain_noop_when_nothing_pending():
    tracker = _FakeTracker(pending=[])
    agent = _make_agent(
        {
            "task_tracker": tracker,
            "chat_id": "chat-123",
        },
    )
    assert await agent._drain_pending_steer_messages() == 0
    assert agent.state.context == []


@pytest.mark.asyncio
async def test_drain_noop_when_chat_id_unresolvable():
    tracker = _FakeTracker(pending=[_user_msg("lost")])
    agent = _make_agent(
        {
            "task_tracker": tracker,
            # no chat_manager, no session_id → cannot resolve chat_id
        },
    )
    assert await agent._drain_pending_steer_messages() == 0
    assert agent.state.context == []
