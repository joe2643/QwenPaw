# -*- coding: utf-8 -*-
"""The run's real chat id must travel with the payload.

The steer enqueue side keys on ``chat.id``; the agent-side drain used
to re-resolve that id from (session_id, channel, user_id), which can
land on a different chat of the same session. When it does, the queued
steer input is never drained and dies with the run — observed on
whatsapp as "N pending input(s) never drained before run end".
"""
from types import SimpleNamespace

from qwenpaw.app.channels.base import BaseChannel
from qwenpaw.runtime.builder import AgentBuilder


def test_stash_into_dict_payload_meta():
    payload = {"meta": {"chat_jid": "g@g.us"}}
    BaseChannel._stash_chat_id(payload, "chat-REAL")
    assert payload["meta"]["_run_chat_id"] == "chat-REAL"


def test_stash_creates_meta_when_missing():
    payload = {}
    BaseChannel._stash_chat_id(payload, "chat-REAL")
    assert payload["meta"]["_run_chat_id"] == "chat-REAL"


def test_stash_replaces_non_dict_meta():
    payload = {"meta": "not-a-dict"}
    BaseChannel._stash_chat_id(payload, "chat-REAL")
    assert payload["meta"]["_run_chat_id"] == "chat-REAL"


def test_stash_into_object_payload_channel_meta():
    payload = SimpleNamespace(channel_meta={"chat_jid": "g@g.us"})
    BaseChannel._stash_chat_id(payload, "chat-REAL")
    assert payload.channel_meta["_run_chat_id"] == "chat-REAL"


def test_stash_ignores_empty_chat_id():
    payload = {"meta": {}}
    BaseChannel._stash_chat_id(payload, "")
    assert "_run_chat_id" not in payload["meta"]


def test_stash_does_not_clobber_channel_native_chat_id():
    # Telegram stores its Bot API destination in meta['chat_id'] and
    # reads it back on the send path; the stash must NOT overwrite it,
    # or every reply goes to a nonexistent chat.
    payload = {"meta": {"chat_id": "-1001234567890"}}
    BaseChannel._stash_chat_id(payload, "internal-db-uuid")
    assert payload["meta"]["chat_id"] == "-1001234567890"
    assert payload["meta"]["_run_chat_id"] == "internal-db-uuid"


def test_builder_promotes_chat_id_into_request_context():
    request = SimpleNamespace(
        channel="whatsapp",
        user_id="u1",
        channel_meta={"chat_jid": "g@g.us", "_run_chat_id": "chat-REAL"},
        request_context=None,
    )
    ctx = SimpleNamespace(
        request=request,
        session_id="whatsapp:group:g@g.us",
        agent_id="a1",
        root_session_id="",
        root_agent_id="",
        app_services=None,
        workspace=None,
    )

    rc = AgentBuilder._build_request_context(ctx)

    # The drain reads rc["chat_id"] directly — same key the enqueue side
    # used — so no session/user_id re-resolution can drift.
    assert rc["chat_id"] == "chat-REAL"


def test_builder_leaves_chat_id_unset_without_meta():
    request = SimpleNamespace(
        channel="console",
        user_id="u1",
        channel_meta={},
        request_context=None,
    )
    ctx = SimpleNamespace(
        request=request,
        session_id="s1",
        agent_id="a1",
        root_session_id="",
        root_agent_id="",
        app_services=None,
        workspace=None,
    )

    rc = AgentBuilder._build_request_context(ctx)

    assert "chat_id" not in rc
