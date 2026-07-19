# -*- coding: utf-8 -*-
"""Tests for Runtime._drain_steer_leftovers.

The safety net for steer input that arrives after the agent's last
reasoning pass: instead of being dropped when the tracker pops the run
state, leftovers are fed to a follow-up ``executor.run`` cycle.
"""
from types import SimpleNamespace

import pytest

from agentscope.message import Msg, TextBlock

from qwenpaw.runtime.runtime import Runtime


class _FakeTracker:
    def __init__(self, pending=None):
        self.pending = list(pending or [])
        self.drained_keys = []

    async def drain_pending_input(self, run_key):
        self.drained_keys.append(run_key)
        out, self.pending = self.pending, []
        return out


class _FakeChatManager:
    def __init__(self, chat_id="chat-xyz"):
        self.chat_id = chat_id
        self.calls = []

    async def get_chat_id_by_session(self, session_id, channel, user_id=None):
        self.calls.append((session_id, channel, user_id))
        return self.chat_id


def _user_msg(text):
    return Msg(
        name="user",
        role="user",
        content=[TextBlock(type="text", text=text)],
    )


def _make_runtime(tracker, chat_manager=None):
    workspace = SimpleNamespace(
        task_tracker=tracker,
        chat_manager=chat_manager,
    )
    return Runtime(workspace=workspace, app_services=None)


def _make_ctx(agent_rc=None, session_id="console:u1"):
    agent = SimpleNamespace(_request_context=agent_rc or {})
    request = SimpleNamespace(channel="console", user_id="u1")
    return SimpleNamespace(
        agent=agent,
        request=request,
        session_id=session_id,
    )


@pytest.mark.asyncio
async def test_leftovers_drained_via_cached_chat_id():
    msg = _user_msg("late steer")
    tracker = _FakeTracker(pending=[msg])
    runtime = _make_runtime(tracker)
    ctx = _make_ctx(agent_rc={"chat_id": "chat-cached"})

    msgs = await runtime._drain_steer_leftovers(ctx)

    assert msgs == [msg]
    assert tracker.drained_keys == ["chat-cached"]


@pytest.mark.asyncio
async def test_leftovers_resolve_chat_id_when_not_cached():
    msg = _user_msg("late steer")
    tracker = _FakeTracker(pending=[msg])
    chat_manager = _FakeChatManager(chat_id="chat-resolved")
    runtime = _make_runtime(tracker, chat_manager)
    ctx = _make_ctx()

    msgs = await runtime._drain_steer_leftovers(ctx)

    assert msgs == [msg]
    assert chat_manager.calls == [("console:u1", "console", "u1")]
    assert tracker.drained_keys == ["chat-resolved"]


@pytest.mark.asyncio
async def test_leftovers_flatten_and_wrap():
    inner = [_user_msg("a"), _user_msg("b")]
    tracker = _FakeTracker(pending=[inner, "raw"])
    runtime = _make_runtime(tracker)
    ctx = _make_ctx(agent_rc={"chat_id": "c1"})

    msgs = await runtime._drain_steer_leftovers(ctx)

    assert msgs[:2] == inner
    assert msgs[2].role == "user"
    assert msgs[2].get_text_content() == "raw"


@pytest.mark.asyncio
async def test_leftovers_empty_without_tracker():
    runtime = _make_runtime(tracker=None)
    ctx = _make_ctx(agent_rc={"chat_id": "c1"})
    assert await runtime._drain_steer_leftovers(ctx) == []


@pytest.mark.asyncio
async def test_leftovers_empty_when_chat_unresolvable():
    tracker = _FakeTracker(pending=[_user_msg("lost?")])
    runtime = _make_runtime(tracker, chat_manager=None)
    ctx = _make_ctx()
    assert await runtime._drain_steer_leftovers(ctx) == []
