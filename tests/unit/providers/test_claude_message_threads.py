# -*- coding: utf-8 -*-
"""Message threads (``message-threads-2026-08-12``) on the Claude OAuth path.

A thread lets a request send only the messages added since the previous
response plus that response's ``id``; the API rebuilds the conversation
server-side.  CoPaw re-formats the whole history on every call, so the
OAuth wrapper must work out *itself* when the history it is about to send
is exactly the one it sent last time plus the reply plus new messages —
and fall back to a full ``create`` whenever it is not.

Docs: platform.claude.com/docs/en/build-with-claude/message-threads
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import anthropic
import httpx
import pytest

from agentscope.message import (
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)

from qwenpaw.providers import claude_threads
from qwenpaw.providers.anthropic_provider import ClaudeOAuthChatModel
from qwenpaw.providers.claude_auth import CLAUDE_CODE_IDENTITY

BETA = "message-threads-2026-08-12"
BASE_BETAS = "claude-code-20250219,oauth-2025-04-20"
MODEL = "claude-opus-5-5"


@pytest.fixture(autouse=True)
def _fresh_store(monkeypatch):
    monkeypatch.delenv("QWENPAW_CLAUDE_MESSAGE_THREADS", raising=False)
    claude_threads.STORE.clear()
    yield
    claude_threads.STORE.clear()


# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #


def _identity_system(extra: str = "be helpful") -> list[dict]:
    return [
        {"type": "text", "text": CLAUDE_CODE_IDENTITY},
        {"type": "text", "text": extra},
    ]


def _tools() -> list[dict]:
    return [
        {
            "name": "mcp_Bash",
            "description": "run",
            "input_schema": {"type": "object", "properties": {}},
        },
    ]


def _kwargs(messages: list[dict], **over: Any) -> dict:
    kw = {
        "model": MODEL,
        "max_tokens": 1024,
        "stream": False,
        "system": _identity_system(),
        "tools": _tools(),
        "messages": messages,
    }
    kw.update(over)
    return kw


U1 = {"role": "user", "content": [{"type": "text", "text": "list files"}]}
A1 = {
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "text", "text": "Let me look."},
        {
            "type": "tool_use",
            "id": "toolu_01",
            "name": "mcp_Bash",
            "input": {"cmd": "ls"},
        },
    ],
}
R1 = {
    "role": "user",
    "content": [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_01",
            "content": [{"type": "text", "text": "a.txt"}],
        },
    ],
}


def _response(
    msg_id: str = "msg_1",
    *,
    model: str = MODEL,
    stop_reason: str = "tool_use",
    content: list | None = None,
) -> SimpleNamespace:
    """SDK ``Message`` stand-in matching :data:`A1`."""
    if content is None:
        content = [
            SimpleNamespace(type="thinking", thinking="hmm", signature="sig"),
            SimpleNamespace(type="text", text="Let me look."),
            SimpleNamespace(
                type="tool_use",
                id="toolu_01",
                name="mcp_Bash",
                input={"cmd": "ls"},
            ),
        ]
    return SimpleNamespace(
        id=msg_id,
        model=model,
        stop_reason=stop_reason,
        content=content,
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )


def _register_turn_one() -> None:
    """Send turn 1 through the planner and record its response."""
    plan = claude_threads.plan_request(_kwargs([U1]), base_betas=BASE_BETAS)
    assert plan is not None and plan.mode == "create"
    plan.recorder().finish_message(_response())


def _count_breakpoints(kw: dict) -> int:
    n = 1 if kw.get("cache_control") else 0
    for part in ("system", "tools"):
        for block in kw.get(part) or []:
            n += "cache_control" in block
    for msg in kw.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, list):
            n += sum("cache_control" in b for b in content)
    return n


def _api_error(cls, status: int, code: str | None, message: str = "x"):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    error: dict = {"type": "invalid_request_error", "message": message}
    if code is not None:
        error["details"] = {"error_code": code}
    body = {"type": "error", "error": error}
    return cls(message, response=response, body=body)


# ------------------------------------------------------------------ #
# Planner: create vs continue                                         #
# ------------------------------------------------------------------ #


class TestPlanCreate:
    def test_first_turn_creates_a_thread_with_full_request(self):
        plan = claude_threads.plan_request(
            _kwargs([U1]),
            base_betas=BASE_BETAS,
        )
        kw = plan.kwargs
        assert plan.mode == "create"
        assert kw["extra_body"]["thread"] == {"type": "create"}
        assert kw["system"][0]["text"] == CLAUDE_CODE_IDENTITY
        assert kw["tools"][0]["name"] == "mcp_Bash"
        assert kw["messages"][-1]["content"][0]["text"] == "list files"

    def test_beta_header_keeps_base_betas_and_adds_threads(self):
        plan = claude_threads.plan_request(
            _kwargs([U1]),
            base_betas=BASE_BETAS,
        )
        betas = plan.kwargs["extra_headers"]["anthropic-beta"].split(",")
        assert betas[:2] == BASE_BETAS.split(",")
        assert BETA in betas

    def test_uses_one_hour_top_level_cache_control(self):
        plan = claude_threads.plan_request(
            _kwargs([U1]),
            base_betas=BASE_BETAS,
        )
        assert plan.kwargs["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }

    def test_create_stays_within_four_breakpoints(self):
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert _count_breakpoints(plan.kwargs) <= 4

    def test_create_keeps_existing_extra_body_fields(self):
        plan = claude_threads.plan_request(
            _kwargs([U1], extra_body={"speed": "fast"}),
            base_betas=BASE_BETAS,
        )
        assert plan.kwargs["extra_body"]["speed"] == "fast"

    def test_planner_does_not_mutate_caller_kwargs(self):
        kw = _kwargs([U1, A1, R1])
        before = json.dumps(kw, sort_keys=True)
        claude_threads.plan_request(kw, base_betas=BASE_BETAS)
        assert json.dumps(kw, sort_keys=True) == before


class TestPlanContinue:
    def test_second_turn_sends_only_new_messages(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "continue"
        kw = plan.kwargs
        assert kw["extra_body"]["thread"] == {
            "type": "continue",
            "previous_message_id": "msg_1",
        }
        assert [m["role"] for m in kw["messages"]] == ["user"]
        assert kw["messages"][0]["content"][0]["tool_use_id"] == "toolu_01"

    def test_continue_omits_system_and_tools(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert "system" not in plan.kwargs
        assert "tools" not in plan.kwargs

    def test_continue_keeps_fixed_fields_and_cache_control(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1], tool_choice={"type": "auto"}),
            base_betas=BASE_BETAS,
        )
        assert plan.kwargs["model"] == MODEL
        assert plan.kwargs["tool_choice"] == {"type": "auto"}
        assert plan.kwargs["cache_control"]["ttl"] == "1h"
        assert BETA in plan.kwargs["extra_headers"]["anthropic-beta"]

    def test_continue_stays_within_four_breakpoints(self):
        _register_turn_one()
        user2 = {
            "role": "user",
            "content": [{"type": "text", "text": f"n{i}"} for i in range(5)],
        }
        plan = claude_threads.plan_request(
            _kwargs(
                [
                    U1,
                    A1,
                    R1,
                    A1 | {"content": [{"type": "text", "text": "x"}]},
                    user2,
                ]
            ),
            base_betas=BASE_BETAS,
        )
        assert _count_breakpoints(plan.kwargs) <= 4

    def test_sizes_count_system_and_tools_that_continue_leaves_out(self):
        big_system = _identity_system("x" * 50_000)
        create = claude_threads.plan_request(
            _kwargs([U1], system=big_system),
            base_betas=BASE_BETAS,
        )
        create.recorder().finish_message(_response())
        cont = claude_threads.plan_request(
            _kwargs([U1, A1, R1], system=big_system),
            base_betas=BASE_BETAS,
        )
        assert create.sent_bytes == create.total_bytes > 50_000
        assert cont.mode == "continue"
        assert cont.total_bytes > 50_000
        assert cont.sent_bytes < 1_000

    def test_each_response_id_is_continued_only_once(self):
        _register_turn_one()
        first = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        again = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert first.mode == "continue"
        assert again.mode == "create"

    def test_continue_chain_follows_latest_response(self):
        _register_turn_one()
        plan2 = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        plan2.recorder().finish_message(
            _response(
                "msg_2",
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="Found a.txt")],
            ),
        )
        a2 = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Found a.txt"}],
        }
        u3 = {"role": "user", "content": [{"type": "text", "text": "thanks"}]}
        plan3 = claude_threads.plan_request(
            _kwargs([U1, A1, R1, a2, u3]),
            base_betas=BASE_BETAS,
        )
        assert plan3.mode == "continue"
        assert (
            plan3.kwargs["extra_body"]["thread"]["previous_message_id"]
            == "msg_2"
        )
        assert plan3.kwargs["messages"] == [u3]


class TestPlanFallsBackToCreate:
    def test_changed_earlier_history_creates_new_thread(self):
        _register_turn_one()
        edited_u1 = {
            "role": "user",
            "content": [{"type": "text", "text": "EDITED"}],
        }
        plan = claude_threads.plan_request(
            _kwargs([edited_u1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert len(plan.kwargs["messages"]) == 3

    def test_changed_system_creates_new_thread_and_names_field(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1], system=_identity_system("new rules")),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert "system" in plan.reason

    def test_changed_thinking_creates_new_thread(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1], thinking={"type": "adaptive"}),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert "thinking" in plan.reason

    def test_other_request_shape_does_not_steal_the_thread(self):
        """A side call (e.g. a summary with different thinking) on the
        same history must not consume the main conversation's state."""
        _register_turn_one()
        side = claude_threads.plan_request(
            _kwargs([U1, A1, R1], thinking={"type": "adaptive"}),
            base_betas=BASE_BETAS,
        )
        main = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert side.mode == "create"
        assert main.mode == "continue"

    def test_assistant_text_rewritten_locally_creates_new_thread(self):
        _register_turn_one()
        a1_edited = json.loads(json.dumps(A1))
        a1_edited["content"][1]["text"] = "Something else."
        plan = claude_threads.plan_request(
            _kwargs([U1, a1_edited, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"

    def test_assistant_tool_calls_differ_creates_new_thread(self):
        _register_turn_one()
        a1_extra = json.loads(json.dumps(A1))
        a1_extra["content"].append(
            {
                "type": "tool_use",
                "id": "toolu_02",
                "name": "mcp_Bash",
                "input": {},
            },
        )
        plan = claude_threads.plan_request(
            _kwargs([U1, a1_extra, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"

    def test_expired_state_creates_new_thread(self, monkeypatch):
        clock = [1000.0]
        monkeypatch.setattr(claude_threads, "_now", lambda: clock[0])
        _register_turn_one()
        clock[0] += claude_threads.LOCAL_TTL_S + 1
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"

    def test_conversation_ending_in_assistant_creates(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"


# Another provider's reply (agy/Gemini, an API-key model…) as CoPaw
# formats it for Claude: a non-``toolu_`` tool id, no thinking block.
OTHER_REPLY = {
    "role": "assistant",
    "content": [
        {"type": "text", "text": "Checking."},
        {
            "type": "tool_use",
            "id": "call_7f3a",
            "name": "mcp_Bash",
            "input": {"cmd": "pwd"},
        },
    ],
}
OTHER_RESULT = {
    "role": "user",
    "content": [
        {
            "type": "tool_result",
            "tool_use_id": "call_7f3a",
            "content": [{"type": "text", "text": "/home"}],
        },
    ],
}


class TestSwitchingModels:
    def test_first_claude_call_after_another_model_creates(self):
        plan = claude_threads.plan_request(
            _kwargs([U1, OTHER_REPLY, OTHER_RESULT]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert len(plan.kwargs["messages"]) == 3

    def test_thread_started_after_a_switch_continues_next_call(self):
        hist = [U1, OTHER_REPLY, OTHER_RESULT]
        claude_threads.plan_request(
            _kwargs(hist),
            base_betas=BASE_BETAS,
        ).recorder().finish_message(_response("msg_c1"))
        plan = claude_threads.plan_request(
            _kwargs([*hist, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "continue"
        assert plan.kwargs["messages"] == [R1]

    def test_other_model_turn_between_claude_turns_creates(self):
        """Claude → other model → Claude: the latest reply is not
        Claude's, so the old thread must not be continued."""
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1, OTHER_REPLY, OTHER_RESULT]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert len(plan.kwargs["messages"]) == 5

    def test_reply_replaced_by_other_model_creates(self):
        """Claude answered and was recorded, but CoPaw kept another
        model's answer to the same request (a fallback retry)."""
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, OTHER_REPLY, OTHER_RESULT]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert plan.reason == "reply changed locally"

    def test_switch_between_claude_models_creates(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1], model="claude-opus-4-8"),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"
        assert "model" in plan.reason


class TestRecorderSkipsUnstorableTurns:
    def _plan(self):
        return claude_threads.plan_request(
            _kwargs([U1]),
            base_betas=BASE_BETAS,
        )

    def _next_mode(self) -> str:
        return claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        ).mode

    def test_refusal_is_not_continued(self):
        self._plan().recorder().finish_message(
            _response(stop_reason="refusal")
        )
        assert self._next_mode() == "create"

    def test_fallback_model_reply_is_not_continued(self):
        self._plan().recorder().finish_message(
            _response(model="claude-opus-4-8"),
        )
        assert self._next_mode() == "create"

    def test_tool_call_cut_by_max_tokens_is_not_continued(self):
        self._plan().recorder().finish_message(
            _response(stop_reason="max_tokens"),
        )
        assert self._next_mode() == "create"


# ------------------------------------------------------------------ #
# Streaming recorder                                                  #
# ------------------------------------------------------------------ #


def _stream_events(*, msg_id: str = "msg_1", stop: bool = True) -> list:
    ev = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(id=msg_id, model=MODEL, usage=None),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking", thinking=""),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="hmm"),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="text", text=""),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="text_delta", text="Let me "),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="text_delta", text="look."),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=2,
            content_block=SimpleNamespace(
                type="tool_use",
                id="toolu_01",
                name="mcp_Bash",
                input={},
            ),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=2,
            delta=SimpleNamespace(
                type="input_json_delta", partial_json='{"cmd"'
            ),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=2,
            delta=SimpleNamespace(
                type="input_json_delta", partial_json=': "ls"}'
            ),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=5),
        ),
    ]
    if stop:
        ev.append(SimpleNamespace(type="message_stop"))
    return ev


class TestStreamRecorder:
    def test_completed_stream_enables_continue(self):
        rec = claude_threads.plan_request(
            _kwargs([U1], stream=True),
            base_betas=BASE_BETAS,
        ).recorder()
        for event in _stream_events():
            rec.observe(event)
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1], stream=True),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "continue"

    def test_stream_without_message_stop_is_not_continued(self):
        rec = claude_threads.plan_request(
            _kwargs([U1], stream=True),
            base_betas=BASE_BETAS,
        ).recorder()
        for event in _stream_events(stop=False):
            rec.observe(event)
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1], stream=True),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "create"


# ------------------------------------------------------------------ #
# Switches                                                            #
# ------------------------------------------------------------------ #


class TestSwitches:
    def test_env_switch_disables_threads(self, monkeypatch):
        monkeypatch.setenv("QWENPAW_CLAUDE_MESSAGE_THREADS", "0")
        assert (
            claude_threads.plan_request(_kwargs([U1]), base_betas=BASE_BETAS)
            is None
        )

    def test_disabled_model_gets_no_plan(self):
        claude_threads.STORE.disable(MODEL)
        assert (
            claude_threads.plan_request(_kwargs([U1]), base_betas=BASE_BETAS)
            is None
        )

    def test_error_code_is_read_from_api_error_body(self):
        exc = _api_error(anthropic.NotFoundError, 404, "thread_not_found")
        assert claude_threads.thread_error_code(exc) == "thread_not_found"
        assert claude_threads.thread_error_code(ValueError("x")) is None


# ------------------------------------------------------------------ #
# Conversations the API will not keep                                 #
# ------------------------------------------------------------------ #

A2 = {
    "role": "assistant",
    "content": [{"type": "text", "text": "Found a.txt."}],
}
U2 = {"role": "user", "content": [{"type": "text", "text": "thanks"}]}


class TestUnstorableConversations:
    """The docs: a continue that still gets ``thread_not_found`` right
    after a replay means the API might not be able to store that
    conversation (a very large one, say) — send it without a thread."""

    def _marked_turn_two(self) -> None:
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "continue"
        claude_threads.STORE.mark_unstorable(plan.request_key)

    def test_later_turns_of_a_marked_conversation_get_no_plan(self):
        self._marked_turn_two()
        assert (
            claude_threads.plan_request(
                _kwargs([U1, A1, R1, A2, U2]),
                base_betas=BASE_BETAS,
            )
            is None
        )

    def test_other_conversations_still_use_threads(self):
        self._marked_turn_two()
        other = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        plan = claude_threads.plan_request(
            _kwargs([other]),
            base_betas=BASE_BETAS,
        )
        assert plan is not None and plan.mode == "create"

    def test_rewritten_history_tries_threads_again(self):
        # A compaction can shrink the conversation below the limit.
        self._marked_turn_two()
        summary = {
            "role": "user",
            "content": [{"type": "text", "text": "summary: listed files"}],
        }
        plan = claude_threads.plan_request(
            _kwargs([summary, A2, U2]),
            base_betas=BASE_BETAS,
        )
        assert plan is not None and plan.mode == "create"

    def test_mark_expires(self, monkeypatch):
        self._marked_turn_two()
        later = claude_threads._now() + claude_threads.UNSTORABLE_TTL_S + 1
        monkeypatch.setattr(claude_threads, "_now", lambda: later)
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1, A2, U2]),
            base_betas=BASE_BETAS,
        )
        assert plan is not None

    def test_ongoing_conversation_keeps_its_mark(self, monkeypatch):
        self._marked_turn_two()
        step = claude_threads.UNSTORABLE_TTL_S * 0.75
        start = claude_threads._now()
        history = [U1, A1, R1, A2, U2]
        for n in (1, 2, 3):
            now = start + n * step
            monkeypatch.setattr(claude_threads, "_now", lambda t=now: t)
            history = history + [A2, U2]
            assert (
                claude_threads.plan_request(
                    _kwargs(history),
                    base_betas=BASE_BETAS,
                )
                is None
            )

    def test_continue_after_a_replay_is_flagged(self):
        create = claude_threads.plan_request(
            _kwargs([U1]),
            base_betas=BASE_BETAS,
        )
        create.replay("thread_not_found").recorder().finish_message(
            _response(),
        )
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "continue" and plan.after_replay

    def test_continue_after_a_plain_create_is_not_flagged(self):
        _register_turn_one()
        plan = claude_threads.plan_request(
            _kwargs([U1, A1, R1]),
            base_betas=BASE_BETAS,
        )
        assert plan.mode == "continue" and not plan.after_replay


# ------------------------------------------------------------------ #
# End to end through ClaudeOAuthChatModel._call_api                   #
# ------------------------------------------------------------------ #


class _FakeCreds:
    access_token = "fresh-token"


class _FakeAuth:
    async def ensure_fresh(self) -> _FakeCreds:
        return _FakeCreds()

    def default_headers(self) -> dict:
        return {}


def _oauth_model(create_mock: AsyncMock, stream: bool = False):
    with patch("anthropic.AsyncAnthropic") as client_cls:
        client_cls.return_value.messages.create = create_mock
        return ClaudeOAuthChatModel(
            auth=_FakeAuth(),
            identity=CLAUDE_CODE_IDENTITY,
            model_name=MODEL,
            api_key=None,
            stream=stream,
            generate_kwargs={"max_tokens": 1024},
            client_kwargs={
                "auth_token": "seed",
                "base_url": "https://api.anthropic.com",
                "default_headers": {"anthropic-beta": BASE_BETAS},
            },
        )


_AGENT_TOOLS = [
    {
        "function": {
            "name": "bash",
            "description": "run a shell command",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _history_turn_two() -> list[Msg]:
    return [
        Msg(name="system", role="system", content=[TextBlock(text="sys")]),
        Msg(name="user", role="user", content=[TextBlock(text="list files")]),
        Msg(
            name="bot",
            role="assistant",
            content=[
                ThinkingBlock(thinking="hmm", signature="sig"),
                TextBlock(text="Let me look."),
                ToolCallBlock(
                    id="toolu_01", name="bash", input='{"cmd": "ls"}'
                ),
                ToolResultBlock(
                    id="toolu_01",
                    name="bash",
                    output="a.txt",
                    state="success",
                ),
            ],
        ),
    ]


async def _turn_one(model) -> None:
    await model._call_api(MODEL, _history_turn_two()[:2], tools=_AGENT_TOOLS)


@pytest.mark.asyncio
async def test_call_api_continues_thread_on_second_turn():
    create_mock = AsyncMock(
        side_effect=[
            _response("msg_1"),
            _response("msg_2", stop_reason="end_turn"),
        ],
    )
    model = _oauth_model(create_mock)
    await _turn_one(model)
    await model._call_api(MODEL, _history_turn_two(), tools=_AGENT_TOOLS)

    first = create_mock.await_args_list[0].kwargs
    second = create_mock.await_args_list[1].kwargs
    assert first["extra_body"]["thread"] == {"type": "create"}
    assert second["extra_body"]["thread"] == {
        "type": "continue",
        "previous_message_id": "msg_1",
    }
    assert "system" not in second and "tools" not in second
    assert [m["role"] for m in second["messages"]] == ["user"]


@pytest.mark.asyncio
async def test_call_api_replays_full_conversation_when_thread_is_gone():
    create_mock = AsyncMock(
        side_effect=[
            _response("msg_1"),
            _api_error(anthropic.NotFoundError, 404, "thread_not_found"),
            _response("msg_3", stop_reason="end_turn"),
        ],
    )
    model = _oauth_model(create_mock)
    await _turn_one(model)
    await model._call_api(MODEL, _history_turn_two(), tools=_AGENT_TOOLS)

    replay = create_mock.await_args_list[2].kwargs
    assert replay["extra_body"]["thread"] == {"type": "create"}
    assert replay["system"][0]["text"] == CLAUDE_CODE_IDENTITY
    assert len(replay["messages"]) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    ["thread_already_continued", "thread_continue_in_flight"],
)
async def test_call_api_replays_on_continue_conflicts(code):
    create_mock = AsyncMock(
        side_effect=[
            _response("msg_1"),
            _api_error(anthropic.BadRequestError, 400, code),
            _response("msg_3", stop_reason="end_turn"),
        ],
    )
    model = _oauth_model(create_mock)
    await _turn_one(model)
    await model._call_api(MODEL, _history_turn_two(), tools=_AGENT_TOOLS)
    assert create_mock.await_args_list[2].kwargs["extra_body"]["thread"] == {
        "type": "create",
    }


@pytest.mark.asyncio
async def test_call_api_unsupported_request_falls_back_to_plain_and_disables():
    create_mock = AsyncMock(
        side_effect=[
            _api_error(
                anthropic.BadRequestError,
                400,
                "thread_unsupported_request",
            ),
            _response("msg_1"),
            _response("msg_2", stop_reason="end_turn"),
        ],
    )
    model = _oauth_model(create_mock)
    await _turn_one(model)
    plain = create_mock.await_args_list[1].kwargs
    assert "thread" not in (plain.get("extra_body") or {})
    assert BETA not in (plain.get("extra_headers") or {}).get(
        "anthropic-beta", ""
    )

    await model._call_api(MODEL, _history_turn_two(), tools=_AGENT_TOOLS)
    later = create_mock.await_args_list[2].kwargs
    assert "thread" not in (later.get("extra_body") or {})


@pytest.mark.asyncio
async def test_call_api_other_errors_propagate():
    create_mock = AsyncMock(
        side_effect=_api_error(anthropic.BadRequestError, 400, None, "bad"),
    )
    model = _oauth_model(create_mock)
    with pytest.raises(anthropic.BadRequestError):
        await _turn_one(model)
    assert create_mock.await_count == 1


class _FakeSdkStream:
    def __init__(self, events: list) -> None:
        self._events = events

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for event in self._events:
            yield event

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_call_api_stream_continues_after_completed_stream():
    create_mock = AsyncMock(
        side_effect=[
            _FakeSdkStream(_stream_events()),
            _FakeSdkStream(_stream_events(msg_id="msg_2")),
        ],
    )
    model = _oauth_model(create_mock, stream=True)
    gen = await model._call_api(
        MODEL, _history_turn_two()[:2], tools=_AGENT_TOOLS
    )
    async for _ in gen:
        pass
    gen = await model._call_api(MODEL, _history_turn_two(), tools=_AGENT_TOOLS)
    async for _ in gen:
        pass

    second = create_mock.await_args_list[1].kwargs
    assert second["extra_body"]["thread"] == {
        "type": "continue",
        "previous_message_id": "msg_1",
    }


@pytest.mark.asyncio
async def test_call_api_env_switch_keeps_legacy_request(monkeypatch):
    monkeypatch.setenv("QWENPAW_CLAUDE_MESSAGE_THREADS", "off")
    create_mock = AsyncMock(return_value=_response("msg_1"))
    model = _oauth_model(create_mock)
    await _turn_one(model)
    sent = create_mock.await_args.kwargs
    assert "thread" not in (sent.get("extra_body") or {})
    assert "cache_control" not in sent
    # Legacy rolling breakpoint on the last message is still placed.
    assert "cache_control" in sent["messages"][-1]["content"][-1]


# Multi-round agent loop: round i is one tool call and its result.


def _round(i: int) -> Msg:
    return Msg(
        name="bot",
        role="assistant",
        content=[
            TextBlock(text=f"Step {i}."),
            ToolCallBlock(id=f"toolu_{i:02d}", name="bash", input="{}"),
            ToolResultBlock(
                id=f"toolu_{i:02d}",
                name="bash",
                output=f"out {i}",
                state="success",
            ),
        ],
    )


def _round_reply(msg_id: str, i: int) -> SimpleNamespace:
    """The API response that :func:`_round` *i* records locally."""
    return _response(
        msg_id,
        content=[
            SimpleNamespace(type="text", text=f"Step {i}."),
            SimpleNamespace(
                type="tool_use",
                id=f"toolu_{i:02d}",
                name="mcp_Bash",
                input={},
            ),
        ],
    )


def _loop_history(rounds: int) -> list[Msg]:
    return [
        Msg(name="system", role="system", content=[TextBlock(text="sys")]),
        Msg(name="user", role="user", content=[TextBlock(text="go")]),
        *(_round(i) for i in range(1, rounds + 1)),
    ]


async def _run_turns(model, turns: int) -> None:
    for turn in range(1, turns + 1):
        await model._call_api(
            MODEL,
            _loop_history(turn - 1),
            tools=_AGENT_TOOLS,
        )


def _thread(kw: dict) -> Any:
    return (kw.get("extra_body") or {}).get("thread")


def _not_found():
    return _api_error(anthropic.NotFoundError, 404, "thread_not_found")


@pytest.mark.asyncio
async def test_call_api_sends_without_thread_when_replay_is_not_kept():
    create_mock = AsyncMock(
        side_effect=[
            _round_reply("msg_1", 1),  # turn 1: create
            _not_found(),  # turn 2: continue
            _round_reply("msg_2", 2),  # turn 2: replay
            _not_found(),  # turn 3: continue right after the replay
            _round_reply("msg_3", 3),  # turn 3: without a thread
            _round_reply("msg_4", 4),  # turn 4: without a thread
        ],
    )
    model = _oauth_model(create_mock)
    await _run_turns(model, 4)

    calls = [c.kwargs for c in create_mock.await_args_list]
    assert len(calls) == 6
    assert _thread(calls[3])["type"] == "continue"
    for plain, n_messages in ((calls[4], 5), (calls[5], 7)):
        assert _thread(plain) is None
        assert BETA not in (plain.get("extra_headers") or {}).get(
            "anthropic-beta",
            "",
        )
        assert plain["system"][0]["text"] == CLAUDE_CODE_IDENTITY
        assert len(plain["messages"]) == n_messages


@pytest.mark.asyncio
async def test_call_api_keeps_threads_when_continue_after_replay_works():
    create_mock = AsyncMock(
        side_effect=[
            _round_reply("msg_1", 1),  # turn 1: create
            _not_found(),  # turn 2: continue
            _round_reply("msg_2", 2),  # turn 2: replay
            _round_reply("msg_3", 3),  # turn 3: continue works
            _not_found(),  # turn 4: continue (thread expired, say)
            _round_reply("msg_4", 4),  # turn 4: replay, not plain
        ],
    )
    model = _oauth_model(create_mock)
    await _run_turns(model, 4)

    calls = [c.kwargs for c in create_mock.await_args_list]
    assert len(calls) == 6
    assert _thread(calls[3]) == {
        "type": "continue",
        "previous_message_id": "msg_2",
    }
    assert _thread(calls[5]) == {"type": "create"}


@pytest.mark.asyncio
async def test_call_api_other_conflict_after_replay_still_replays():
    create_mock = AsyncMock(
        side_effect=[
            _round_reply("msg_1", 1),
            _not_found(),
            _round_reply("msg_2", 2),
            _api_error(
                anthropic.BadRequestError,
                400,
                "thread_already_continued",
            ),
            _round_reply("msg_3", 3),
        ],
    )
    model = _oauth_model(create_mock)
    await _run_turns(model, 3)

    calls = [c.kwargs for c in create_mock.await_args_list]
    assert _thread(calls[4]) == {"type": "create"}
