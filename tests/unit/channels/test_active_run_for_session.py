# -*- coding: utf-8 -*-
"""has_active_run_for_session backs the un-mentioned steer exception.

A group message without an @mention is normally cached to history and
never delivered.  That silently swallows the corrections a user types
while the agent is already working, so the mention gate consults this
helper: when a run is live for the room's session, deliver the message
as steer input instead.
"""
from types import SimpleNamespace

import pytest

from qwenpaw.app.channels.base import BaseChannel


class _Chan(BaseChannel):
    """Minimal concrete channel — only the helper under test is used."""

    channel = "matrix"

    def __init__(self, workspace):
        self._workspace = workspace


class _ChatManager:
    def __init__(self, ids):
        self._ids = ids

    async def get_chat_ids_by_session(self, session_id, channel, user_id=None):
        return list(self._ids)


class _Tracker:
    def __init__(self, live):
        self._live = live

    async def list_active_tasks(self):
        return list(self._live)


def _chan(chat_ids, live):
    return _Chan(
        SimpleNamespace(
            chat_manager=_ChatManager(chat_ids),
            task_tracker=_Tracker(live),
        ),
    )


@pytest.mark.asyncio
async def test_detects_direct_run_key():
    chan = _chan(["chat-a"], ["chat-a"])
    assert await chan.has_active_run_for_session("matrix:!room") is True


@pytest.mark.asyncio
async def test_detects_child_run_key():
    # Bounded-parallel runs register as "<chat_id>::run:<uuid>".
    chan = _chan(["chat-a"], ["chat-a::run:deadbeef"])
    assert await chan.has_active_run_for_session("matrix:!room") is True


@pytest.mark.asyncio
async def test_run_on_another_chat_of_same_session_counts():
    chan = _chan(["chat-new", "chat-old"], ["chat-old"])
    assert await chan.has_active_run_for_session("matrix:!room") is True


@pytest.mark.asyncio
async def test_no_live_run_is_false():
    chan = _chan(["chat-a"], [])
    assert await chan.has_active_run_for_session("matrix:!room") is False


@pytest.mark.asyncio
async def test_unrelated_run_key_is_false():
    chan = _chan(["chat-a"], ["some-other-chat"])
    assert await chan.has_active_run_for_session("matrix:!room") is False


@pytest.mark.asyncio
async def test_missing_workspace_is_false():
    chan = _Chan(None)
    assert await chan.has_active_run_for_session("matrix:!room") is False


@pytest.mark.asyncio
async def test_empty_session_is_false():
    chan = _chan(["chat-a"], ["chat-a"])
    assert await chan.has_active_run_for_session("") is False
