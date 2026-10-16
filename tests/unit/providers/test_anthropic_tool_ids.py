# -*- coding: utf-8 -*-
"""History tool ids are rewritten into the shape the Messages API accepts.

A WhatsApp group's history held tool calls Grok made through Cursor, whose
ids are ``<uuid>-<n>`` and a newline and ``fc_<id>``. After the agent
switched to claude-oauth every request failed with 400 "tool_use.id: String
should match pattern '^[a-zA-Z0-9_-]+$'" and the turn fell through to a dead
fallback (2026-10-16).
"""
import re

from qwenpaw.providers.anthropic_provider import (
    _anthropic_tool_id,
    _sanitize_history_tool_ids,
)

_OK = re.compile(r"^[a-zA-Z0-9_-]+$")
CURSOR_ID = "0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0-7\nfc_0123abcd-4567"


def _history(call_id):
    return [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "looking"},
                {"type": "tool_use", "id": call_id, "name": "date", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": call_id, "content": "x"},
            ],
        },
    ]


def test_a_cursor_call_and_its_result_get_the_same_valid_id():
    out = _sanitize_history_tool_ids(_history(CURSOR_ID))

    call_id = out[0]["content"][1]["id"]
    assert _OK.match(call_id)
    assert out[1]["content"][0]["tool_use_id"] == call_id


def test_valid_ids_and_the_input_are_left_alone():
    history = _history("toolu_01ABCdef")
    out = _sanitize_history_tool_ids(history)

    assert out == history
    assert history[0]["content"][1]["id"] == "toolu_01ABCdef"


def test_the_rewrite_is_stable_and_does_not_collide():
    assert _anthropic_tool_id(CURSOR_ID) == _anthropic_tool_id(CURSOR_ID)
    assert _anthropic_tool_id("a\nb") != _anthropic_tool_id("a.b")
    assert _OK.match(_anthropic_tool_id("x" * 200 + "\n"))
