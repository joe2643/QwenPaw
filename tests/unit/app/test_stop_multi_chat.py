# -*- coding: utf-8 -*-
"""/stop must consider every chat of a session, not just the newest.

A session accumulates several chats whenever get_or_create_chat runs
with a different user_id (different senders in one room). The live run
can hang off an older chat, while get_chat_id_by_session returns only
the most recently updated one — so /stop reported "Nothing to stop"
while the task was visibly still running.
"""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from qwenpaw.runtime.commands.control.stop_handler import StopCommandHandler


class _FakeChatManager:
    """Two chats for one session; the RUNNING one is the older."""

    def __init__(self):
        now = datetime.now(timezone.utc)
        self._chats = [
            SimpleNamespace(
                id="chat-old-running",
                session_id="matrix:!room",
                channel="matrix",
                user_id="u1",
                updated_at=now - timedelta(minutes=5),
            ),
            SimpleNamespace(
                id="chat-new-idle",
                session_id="matrix:!room",
                channel="matrix",
                user_id="u1",
                updated_at=now,
            ),
        ]

    async def get_chat_id_by_session(self, session_id, channel, user_id=None):
        ids = await self.get_chat_ids_by_session(session_id, channel, user_id)
        return ids[0] if ids else None

    async def get_chat_ids_by_session(self, session_id, channel, user_id=None):
        matching = [
            c
            for c in self._chats
            if c.session_id == session_id
            and (not user_id or c.user_id == user_id)
        ]
        matching.sort(key=lambda c: c.updated_at, reverse=True)
        return [c.id for c in matching]


class _FakeTracker:
    def __init__(self, running_key):
        self.running_key = running_key
        self.stop_calls = []

    async def request_stop(self, run_key):
        self.stop_calls.append(run_key)
        return run_key == self.running_key

    async def list_active_tasks(self):
        return [self.running_key]


class _FakeChannelManager:
    async def clear_queue(self, channel_id, session_id, priority):
        return 0


def _context(workspace):
    return SimpleNamespace(
        workspace=workspace,
        channel=SimpleNamespace(channel="matrix"),
        session_id="matrix:!room",
        user_id="u1",
        agent_id="content-director",
        args={},
    )


def _workspace(running_key):
    return SimpleNamespace(
        agent_id="content-director",
        chat_manager=_FakeChatManager(),
        task_tracker=_FakeTracker(running_key),
        channel_manager=_FakeChannelManager(),
    )


def test_stops_run_hanging_off_an_older_chat():
    ws = _workspace(running_key="chat-old-running")
    result = asyncio.run(StopCommandHandler().handle(_context(ws)))

    assert "Task Stopped" in result
    # Newest chat is tried first, then the older one that actually runs.
    assert ws.task_tracker.stop_calls == [
        "chat-new-idle",
        "chat-old-running",
    ]


def test_reports_not_running_when_no_chat_has_a_run():
    ws = _workspace(running_key="chat-somewhere-else")
    result = asyncio.run(StopCommandHandler().handle(_context(ws)))

    assert "Task Not Running" in result
    assert ws.task_tracker.stop_calls == [
        "chat-new-idle",
        "chat-old-running",
    ]


@pytest.mark.asyncio
async def test_other_user_cannot_stop_someone_elses_task():
    """Per-user isolation: a /stop from a user who owns no chat in the
    session must NOT cancel another user's running task."""
    ws = _workspace(running_key="chat-old-running")
    ctx = _context(ws)
    ctx.user_id = "someone-else"  # owns no chat under this user_id

    result = await StopCommandHandler().handle(ctx)

    assert "No Active Task" in result
    # The running task was left untouched.
    assert ws.task_tracker.stop_calls == []
