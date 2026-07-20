# -*- coding: utf-8 -*-
"""Control commands must never be swallowed by the steer path.

In steer mode a message arriving while a run is active is appended to
that run's input.  Applied to ``/stop`` that is self-defeating: the
command becomes chat text inside the very turn it was meant to cancel,
never dispatches, and the user gets no reply at all — the observed
"/stop does nothing" symptom in matrix rooms.
"""
from types import SimpleNamespace

from qwenpaw.app.channels.base import BaseChannel
from qwenpaw.schemas import AgentRequest


def _request(text: str) -> AgentRequest:
    return AgentRequest(
        session_id="s1",
        user_id="u1",
        input=[
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            },
        ],
    )


def test_stop_is_recognised_as_control():
    assert BaseChannel._is_control_payload(_request("/stop")) is True


def test_stop_with_args_is_control():
    assert (
        BaseChannel._is_control_payload(_request("/stop session=abc")) is True
    )


def test_plain_text_is_not_control():
    assert BaseChannel._is_control_payload(_request("stop the render")) is False


def test_unknown_slash_command_is_not_control():
    # Only registered control commands bypass steer; ordinary slash
    # commands stay steerable so group chatter keeps its behaviour.
    assert BaseChannel._is_control_payload(_request("/notacommand")) is False


def test_malformed_payload_defaults_to_steerable():
    assert BaseChannel._is_control_payload(SimpleNamespace()) is False
