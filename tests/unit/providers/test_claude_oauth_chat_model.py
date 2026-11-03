# -*- coding: utf-8 -*-
"""Unit tests for the Claude Code OAuth wrapper around AnthropicChatModel.

These tests cover the pure helpers — tool-name prefix transform,
identity-preamble injection, haiku kwarg stripping — plus the subclass
MRO resolution that CoPaw's ``model_factory`` depends on, and an
end-to-end ``_call_api`` round-trip against a stubbed anthropic client
(the agentscope-2.0 wire path: outbound tool-name prefix + identity
injection + bearer refresh, inbound tool-name strip).  The *live* OAuth
round-trip against Anthropic is covered by the smoke test in
``claude_auth.py``'s ``_smoke``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from agentscope.message import Msg, TextBlock, ToolCallBlock

from qwenpaw.providers.anthropic_provider import (
    ClaudeOAuthChatModel,
    MCP_TOOL_PREFIX,
    _TOOL_NAME_REVERSE_MAP,
    _add_cache_breakpoints,
    _apply_disable_thinking,
    _inject_cache_metadata,
    _inject_identity_system,
    _mark_last_cache,
    _mark_messages_cache,
    _prefix_tool_name,
    _read_cache_into_buf,
    _recover_text_tool_calls_inplace,
    _record_tool_name_mapping,
    _rewrite_history_tool_names_outbound,
    _strip_haiku_incompatible_kwargs,
    _strip_tool_use_names_inplace,
    _unprefix_tool_name_heuristic,
)
from qwenpaw.providers.claude_auth import CLAUDE_CODE_IDENTITY


# ---------------------------------------------------------------- #
# Identity preamble injection                                      #
# ---------------------------------------------------------------- #


class TestInjectIdentitySystem:
    def test_empty_system_yields_identity_only(self):
        result = _inject_identity_system(None, CLAUDE_CODE_IDENTITY)
        assert result == [{"type": "text", "text": CLAUDE_CODE_IDENTITY}]

    def test_string_system_is_prepended_not_merged(self):
        result = _inject_identity_system("be terse", CLAUDE_CODE_IDENTITY)
        # Must be two blocks — Anthropic validates byte-equality on
        # block 0 and rejects the request if the identity is
        # concatenated with the caller's system.
        assert len(result) == 2
        assert result[0] == {"type": "text", "text": CLAUDE_CODE_IDENTITY}
        assert result[1] == {"type": "text", "text": "be terse"}

    def test_list_system_is_prepended(self):
        caller = [
            {"type": "text", "text": "hello"},
            {"type": "text", "text": "world"},
        ]
        result = _inject_identity_system(caller, CLAUDE_CODE_IDENTITY)
        assert len(result) == 3
        assert result[0]["text"] == CLAUDE_CODE_IDENTITY
        assert result[1:] == caller

    def test_identity_injection_is_idempotent(self):
        once = _inject_identity_system("hello", CLAUDE_CODE_IDENTITY)
        twice = _inject_identity_system(once, CLAUDE_CODE_IDENTITY)
        # Already starts with identity — don't double it.
        assert once == twice


# ---------------------------------------------------------------- #
# Tool-name mcp_ prefix / strip transform                          #
# ---------------------------------------------------------------- #


class TestToolNamePrefix:
    @pytest.mark.parametrize(
        "original, expected_prefixed",
        [
            ("bash", "mcp_Bash"),
            ("read_file", "mcp_Read_file"),  # first char only uppercased
            ("fooBar", "mcp_FooBar"),
            ("Edit", "mcp_Edit"),  # already upper; no change to tail
            ("1tool", "mcp_1tool"),  # digit passes through
            ("", ""),  # empty stays empty
        ],
    )
    def test_prefix_rule_matches_opencode_convention(
        self,
        original: str,
        expected_prefixed: str,
    ):
        assert _prefix_tool_name(original) == expected_prefixed

    def test_heuristic_strip_is_lossless_for_lowercase_first(self):
        # The bug-compatible heuristic from opencode-claude-auth —
        # round-trips correctly ONLY for lowercase-first names.
        for name in ("bash", "read_file", "fooBar"):
            roundtrip = _unprefix_tool_name_heuristic(
                _prefix_tool_name(name),
            )
            assert roundtrip == name

    def test_heuristic_strip_is_lossy_for_pascalcase_first(self):
        # ``"Edit"`` → ``"mcp_Edit"`` heuristic-strip → ``"edit"``.
        # This is the reason we maintain a per-call reverse map.
        assert _unprefix_tool_name_heuristic("mcp_Edit") == "edit"

    def test_reverse_map_recovers_pascalcase_first(self):
        reverse: dict[str, str] = {}
        token = _TOOL_NAME_REVERSE_MAP.set(reverse)
        try:
            for orig in ("bash", "Edit", "fooBar", "list_files"):
                prefixed = _prefix_tool_name(orig)
                _record_tool_name_mapping(orig, prefixed)
            # Simulate a ChatResponse with prefixed names on the way back.
            resp = SimpleNamespace(
                content=[
                    {
                        "type": "tool_use",
                        "id": "1",
                        "name": "mcp_Bash",
                        "input": {},
                    },
                    {
                        "type": "tool_use",
                        "id": "2",
                        "name": "mcp_Edit",
                        "input": {},
                    },
                    {
                        "type": "tool_use",
                        "id": "3",
                        "name": "mcp_FooBar",
                        "input": {},
                    },
                    {"type": "text", "text": "ok"},
                ],
            )
            _strip_tool_use_names_inplace(resp, reverse)
            names = [
                b["name"] for b in resp.content if b.get("type") == "tool_use"
            ]
            # Lossless — "Edit" stays "Edit", "fooBar" recovers camelCase.
            assert names == ["bash", "Edit", "fooBar"]
        finally:
            _TOOL_NAME_REVERSE_MAP.reset(token)


class TestHistoryRewrite:
    def test_only_tool_use_blocks_are_renamed(self):
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "calling"},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "list_files",
                        "input": {"dir": "/"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "[]",
                    },
                ],
            },
        ]
        rewritten = _rewrite_history_tool_names_outbound(messages)
        # User text untouched.
        assert rewritten[0] == {"role": "user", "content": "hi"}
        # Assistant tool_use name prefixed; non-tool_use blocks left alone.
        new_assistant = rewritten[1]["content"]
        assert new_assistant[0] == {"type": "text", "text": "calling"}
        assert new_assistant[1]["name"] == "mcp_List_files"
        assert new_assistant[1]["input"] == {"dir": "/"}
        # tool_result block has no ``name`` — untouched.
        assert rewritten[2] == messages[2]

    def test_already_prefixed_names_skipped(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "mcp_Already",
                        "input": {},
                    },
                ],
            },
        ]
        rewritten = _rewrite_history_tool_names_outbound(messages)
        # Idempotent; not double-prefixed.
        assert rewritten[0]["content"][0]["name"] == "mcp_Already"

    def test_input_doesnt_get_clobbered(self):
        # Regression guard — the transform touches ``name`` only; the
        # ``input`` dict (which may contain user-typed PascalCase tool
        # names inside its values, unrelated to tool-call identifiers)
        # must pass through unchanged.
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "exec",
                        "input": {
                            "cmd": "grep -r mcp_Foo src/",
                            "env": {"PATH": "/usr/bin"},
                        },
                    },
                ],
            },
        ]
        rewritten = _rewrite_history_tool_names_outbound(messages)
        block = rewritten[0]["content"][0]
        assert block["name"] == "mcp_Exec"
        assert block["input"] == {
            "cmd": "grep -r mcp_Foo src/",
            "env": {"PATH": "/usr/bin"},
        }


# ---------------------------------------------------------------- #
# Haiku kwarg stripping                                            #
# ---------------------------------------------------------------- #


class TestStripHaikuIncompatibleKwargs:
    def test_no_op_for_non_haiku_models(self):
        kwargs = {
            "model": "claude-opus-4-7",
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "max"},
        }
        snapshot = {
            **kwargs,
            "thinking": dict(kwargs["thinking"]),
            "output_config": dict(kwargs["output_config"]),
        }
        _strip_haiku_incompatible_kwargs(kwargs)
        assert kwargs == snapshot

    def test_adaptive_thinking_dropped_on_haiku(self):
        kwargs: dict[str, Any] = {
            "model": "claude-haiku-4-5",
            "thinking": {"type": "adaptive", "display": "summarized"},
        }
        _strip_haiku_incompatible_kwargs(kwargs)
        assert "thinking" not in kwargs

    def test_effort_stripped_from_output_config_on_haiku(self):
        kwargs: dict[str, Any] = {
            "model": "claude-haiku-4-5",
            "output_config": {"effort": "high", "other": "keep"},
        }
        _strip_haiku_incompatible_kwargs(kwargs)
        # Other keys preserved; effort dropped.
        assert kwargs["output_config"] == {"other": "keep"}

    def test_output_config_dropped_when_effort_was_only_key(self):
        kwargs: dict[str, Any] = {
            "model": "claude-haiku-4-5",
            "output_config": {"effort": "high"},
        }
        _strip_haiku_incompatible_kwargs(kwargs)
        assert "output_config" not in kwargs

    def test_manual_thinking_with_budget_preserved_on_haiku(self):
        # Haiku supports manual extended thinking — only adaptive is
        # rejected.  We preserve ``type=enabled`` with budget_tokens.
        kwargs: dict[str, Any] = {
            "model": "claude-haiku-4-5",
            "thinking": {"type": "enabled", "budget_tokens": 4000},
        }
        _strip_haiku_incompatible_kwargs(kwargs)
        assert kwargs["thinking"] == {
            "type": "enabled",
            "budget_tokens": 4000,
        }

    def test_thinking_effort_stripped_on_haiku(self):
        # A hypothetical future caller might put effort inside the
        # thinking block; strip it so haiku doesn't 400.
        kwargs: dict[str, Any] = {
            "model": "claude-haiku-4-5",
            "thinking": {
                "type": "enabled",
                "budget_tokens": 1000,
                "effort": "low",
            },
        }
        _strip_haiku_incompatible_kwargs(kwargs)
        assert kwargs["thinking"] == {
            "type": "enabled",
            "budget_tokens": 1000,
        }

    def test_model_field_missing_is_no_op(self):
        # Defensive: if for some reason model isn't set, the wrapper
        # should not crash.
        kwargs = {"thinking": {"type": "adaptive"}}
        _strip_haiku_incompatible_kwargs(kwargs)
        assert kwargs == {"thinking": {"type": "adaptive"}}


# ---------------------------------------------------------------- #
# Formatter MRO resolution (bug we fixed in model_factory.py)      #
# ---------------------------------------------------------------- #


class TestFormatterMROResolution:
    def test_subclass_resolves_to_anthropic_formatter(self):
        # agentscope 2.0 dropped the class→formatter map that
        # ``_get_formatter_for_chat_model`` walked; ``model_factory`` now
        # derives the request formatter from the *instance's*
        # ``model.formatter`` (each model sets its native formatter in
        # ``__init__``) via ``_create_formatter_instance``, then wraps it
        # with file-block support.  The load-bearing property is
        # unchanged: an Anthropic-family model must resolve to an
        # Anthropic-wire formatter, never the OpenAI default, or
        # tool-calling agents under claude-oauth silently break.
        from agentscope.credential import (
            AnthropicCredential,
            OpenAICredential,
        )
        from agentscope.model import (
            AnthropicChatModel,
            OpenAIChatModel,
        )
        from agentscope.formatter import (
            AnthropicChatFormatter,
            OpenAIChatFormatter,
        )

        from qwenpaw.agents.model_factory import (
            _create_formatter_instance,
        )

        # ClaudeOAuthChatModel subclasses AnthropicChatModel and does not
        # override the formatter, so its instances inherit the Anthropic
        # formatter default — the structural guarantee behind the fix.
        assert issubclass(ClaudeOAuthChatModel, AnthropicChatModel)
        assert "formatter" not in ClaudeOAuthChatModel.__dict__

        openai_model = OpenAIChatModel(
            credential=OpenAICredential(api_key="unused"),
            model="gpt-4.1",
        )
        anthropic_model = AnthropicChatModel(
            credential=AnthropicCredential(api_key="unused"),
            model="claude-opus-4-8",
        )
        # The wrapped formatter subclasses its native base, so isinstance
        # discriminates the wire family (and NOT the other family).
        openai_fmt = _create_formatter_instance(openai_model)
        anthropic_fmt = _create_formatter_instance(anthropic_model)
        assert isinstance(openai_fmt, OpenAIChatFormatter)
        assert not isinstance(openai_fmt, AnthropicChatFormatter)
        # The load-bearing assertion — an Anthropic-family model must
        # resolve to the Anthropic wire formatter, not the OpenAI default.
        assert isinstance(anthropic_fmt, AnthropicChatFormatter)
        assert not isinstance(anthropic_fmt, OpenAIChatFormatter)


# ---------------------------------------------------------------- #
# Prompt caching                                                    #
# ---------------------------------------------------------------- #


# Tracks the runtime constant in anthropic_provider.py — kept as a literal
# (not an import of _EPHEMERAL_CACHE) so a regression that drops the TTL
# silently shows up here rather than auto-passing.
_EPHEMERAL = {"type": "ephemeral", "ttl": "1h"}


class TestMarkLastCache:
    def test_empty_list_is_noop(self):
        assert _mark_last_cache([]) == []

    def test_non_dict_last_is_noop(self):
        # Strange shape — pass through.  Anthropic's API rejects this
        # anyway; the helper just stays out of the way.
        original = [{"type": "text", "text": "a"}, "tail"]
        assert _mark_last_cache(original) is original

    def test_marks_last_block(self):
        original = [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ]
        out = _mark_last_cache(original)
        assert out is not original  # Returns a new list.
        assert out[0] is original[0]  # Earlier blocks not copied.
        assert out[1] == {
            "type": "text",
            "text": "b",
            "cache_control": _EPHEMERAL,
        }
        # Original block must not be mutated — important for callers
        # that hold shared references.
        assert "cache_control" not in original[1]

    def test_idempotent_when_already_marked(self):
        already = [
            {"type": "text", "text": "a", "cache_control": _EPHEMERAL},
        ]
        # Returns same reference — no rebuild, no double-tag.
        assert _mark_last_cache(already) is already


class TestMarkMessagesCache:
    def test_empty_passthrough(self):
        assert _mark_messages_cache([]) == []
        assert _mark_messages_cache(None) is None

    def test_string_content_is_normalized(self):
        msgs = [{"role": "user", "content": "hi"}]
        out = _mark_messages_cache(msgs)
        assert out[0]["content"] == [
            {"type": "text", "text": "hi", "cache_control": _EPHEMERAL},
        ]
        # Caller's input not mutated.
        assert msgs[0]["content"] == "hi"

    def test_marks_last_two_messages(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "2"}]},
            {"role": "user", "content": [{"type": "text", "text": "3"}]},
        ]
        out = _mark_messages_cache(msgs)
        # First message untouched (rolling 2-bp window).
        assert "cache_control" not in out[0]["content"][0]
        # Last two marked.
        assert out[1]["content"][0]["cache_control"] == _EPHEMERAL
        assert out[2]["content"][0]["cache_control"] == _EPHEMERAL

    def test_single_message_marked(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "1"}]},
        ]
        out = _mark_messages_cache(msgs)
        assert out[0]["content"][0]["cache_control"] == _EPHEMERAL


class TestAddCacheBreakpoints:
    def test_marks_tools_system_and_messages(self):
        kwargs = {
            "tools": [
                {"name": "a", "description": "x"},
                {"name": "b", "description": "y"},
            ],
            "system": [
                {"type": "text", "text": CLAUDE_CODE_IDENTITY},
                {"type": "text", "text": "be terse"},
            ],
            "messages": [
                {"role": "user", "content": "hi"},
            ],
        }
        _add_cache_breakpoints(kwargs)
        # Last tool marked; earlier untouched.
        assert "cache_control" not in kwargs["tools"][0]
        assert kwargs["tools"][1]["cache_control"] == _EPHEMERAL
        # Last system block marked; identity at idx 0 stays byte-identical
        # (Anthropic OAuth validates equality on the first block).
        assert kwargs["system"][0] == {
            "type": "text",
            "text": CLAUDE_CODE_IDENTITY,
        }
        assert kwargs["system"][1]["cache_control"] == _EPHEMERAL
        # Last message normalized + marked.
        assert kwargs["messages"][0]["content"][0]["cache_control"] == (
            _EPHEMERAL
        )

    def test_identity_only_system_is_left_alone(self):
        # Anthropic OAuth validates the identity block byte-for-byte.
        # When the caller supplies no system, _inject_identity_system
        # returns a single-block list — that block IS the identity, and
        # tagging it risks a 400.  Verify we leave it untouched and
        # eat the ~100-token cache miss.
        kwargs = {
            "system": _inject_identity_system(None, CLAUDE_CODE_IDENTITY),
            "messages": [{"role": "user", "content": "hi"}],
        }
        _add_cache_breakpoints(kwargs)
        # Identity block stays exactly as Anthropic expects it.
        assert kwargs["system"] == [
            {"type": "text", "text": CLAUDE_CODE_IDENTITY},
        ]

    def test_two_block_system_marks_only_caller_system(self):
        # Identity at idx 0 must remain byte-identical; cache lands on
        # the caller's block at idx 1.
        kwargs = {
            "system": _inject_identity_system(
                "be terse",
                CLAUDE_CODE_IDENTITY,
            ),
            "messages": [{"role": "user", "content": "hi"}],
        }
        _add_cache_breakpoints(kwargs)
        assert kwargs["system"][0] == {
            "type": "text",
            "text": CLAUDE_CODE_IDENTITY,
        }
        assert kwargs["system"][1] == {
            "type": "text",
            "text": "be terse",
            "cache_control": _EPHEMERAL,
        }

    def test_total_breakpoints_within_anthropic_limit(self):
        # Anthropic caps at 4 cache_control breakpoints per request.
        # Tools + system + 2 messages = 4.  Going over would be a 400.
        kwargs = {
            "tools": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            "system": [
                {"type": "text", "text": "x"},
                {"type": "text", "text": "y"},
            ],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "1"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "2"}]},
                {"role": "user", "content": [{"type": "text", "text": "3"}]},
            ],
        }
        _add_cache_breakpoints(kwargs)

        def _count_marks(payload):
            n = 0
            for item in payload:
                blocks = item.get("content") if isinstance(item, dict) else None
                if isinstance(blocks, list):
                    n += sum(
                        1
                        for b in blocks
                        if isinstance(b, dict)
                        and b.get("cache_control") == _EPHEMERAL
                    )
                elif item.get("cache_control") == _EPHEMERAL:
                    n += 1
            return n

        total = (
            _count_marks(kwargs["tools"])
            + _count_marks(kwargs["system"])
            + _count_marks(kwargs["messages"])
        )
        assert total == 4

    def test_idempotent(self):
        kwargs = {
            "tools": [{"name": "a"}],
            "system": [{"type": "text", "text": "x"}],
            "messages": [{"role": "user", "content": "hi"}],
        }
        _add_cache_breakpoints(kwargs)
        snapshot = {
            "tools": [dict(t) for t in kwargs["tools"]],
            "system": [dict(b) for b in kwargs["system"]],
            "messages": [
                {"role": m["role"], "content": list(m["content"])}
                for m in kwargs["messages"]
            ],
        }
        # Re-applying must not double-tag or re-shape anything.
        _add_cache_breakpoints(kwargs)
        assert kwargs["tools"] == snapshot["tools"]
        assert kwargs["system"] == snapshot["system"]
        assert kwargs["messages"] == snapshot["messages"]


class TestCacheUsageCapture:
    def test_read_cache_into_buf_pulls_both_fields(self):
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=200,
            cache_read_input_tokens=1500,
        )
        buf: dict[str, int] = {}
        _read_cache_into_buf(usage, buf)
        assert buf == {
            "cache_creation_input_tokens": 200,
            "cache_read_input_tokens": 1500,
        }

    def test_read_cache_tolerates_missing_fields(self):
        # Older anthropic SDK builds may lack the cache fields entirely.
        usage = SimpleNamespace(input_tokens=100, output_tokens=50)
        buf: dict[str, int] = {}
        _read_cache_into_buf(usage, buf)
        assert buf == {}

    def test_inject_cache_metadata_merges_into_existing(self):
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            metadata={"existing": "keep"},
        )
        resp = SimpleNamespace(usage=usage)
        _inject_cache_metadata(resp, {"cache_read_input_tokens": 1500})
        assert resp.usage.metadata == {
            "existing": "keep",
            "cache_read_input_tokens": 1500,
        }

    def test_inject_cache_metadata_creates_metadata_when_absent(self):
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            metadata=None,
        )
        resp = SimpleNamespace(usage=usage)
        _inject_cache_metadata(resp, {"cache_creation_input_tokens": 200})
        assert resp.usage.metadata == {"cache_creation_input_tokens": 200}

    def test_inject_cache_metadata_noop_on_empty_buf(self):
        # Hot path: no cache hits at all (e.g., first call on a brand-new
        # 5-min window).  Don't allocate or touch usage.
        usage = SimpleNamespace(metadata=None)
        resp = SimpleNamespace(usage=usage)
        _inject_cache_metadata(resp, {})
        assert resp.usage.metadata is None


# ---------------------------------------------------------------- #
# MCP prefix constant sanity                                       #
# ---------------------------------------------------------------- #


def test_mcp_prefix_value():
    # Anthropic's OAuth billing validator rejects lowercase-first tool
    # names when multiple tools are sent.  The convention every public
    # adapter (openclaw, opencode-claude-auth) uses is ``mcp_`` +
    # upper-first.  Don't drift from that.
    assert MCP_TOOL_PREFIX == "mcp_"


# ---------------------------------------------------------------- #
# agentscope-2.0 pydantic response blocks (not 1.x wire dicts)     #
# ---------------------------------------------------------------- #


class TestStripPydanticBlocks:
    """The live 2.0 response path carries pydantic ``ToolCallBlock``
    objects (``type == "tool_call"``, attribute access), not the 1.x
    wire dicts the other tests use.  The strip pass must handle them."""

    def test_strips_prefix_off_2_0_tool_call_block(self):
        reverse = {"mcp_Edit": "Edit"}
        resp = SimpleNamespace(
            content=[
                TextBlock(text="ok"),
                ToolCallBlock(id="1", name="mcp_Bash", input="{}"),
                ToolCallBlock(id="2", name="mcp_Edit", input="{}"),
            ],
        )
        _strip_tool_use_names_inplace(resp, reverse)
        names = [b.name for b in resp.content if b.type == "tool_call"]
        # mcp_Bash → bash (heuristic); mcp_Edit → Edit (reverse map).
        assert names == ["bash", "Edit"]

    def test_recover_short_circuits_on_native_2_0_tool_call(self):
        # A native pydantic ``tool_call`` block means the model produced
        # a structured call — recovery must not touch content (no
        # double-dispatch, no crash on attribute-access blocks).
        original = [
            TextBlock(text="<invoke>ignored</invoke>"),
            ToolCallBlock(id="1", name="bash", input="{}"),
        ]
        resp = SimpleNamespace(content=list(original))
        _recover_text_tool_calls_inplace(resp)
        assert resp.content == original


# ---------------------------------------------------------------- #
# End-to-end _call_api round-trip against a stubbed anthropic client #
# ---------------------------------------------------------------- #


class _FakeCreds:
    access_token = "fresh-token-xyz"


class _FakeAuth:
    """Minimal ``ClaudeAuth`` stand-in."""

    def __init__(self) -> None:
        self.ensure_fresh_calls = 0

    async def ensure_fresh(self) -> "_FakeCreds":
        self.ensure_fresh_calls += 1
        return _FakeCreds()

    def default_headers(self) -> dict:
        return {}


def _build_oauth_model(
    create_mock: AsyncMock,
    stream: bool,
    generate_kwargs: dict | None = None,
) -> ClaudeOAuthChatModel:
    """Construct a ``ClaudeOAuthChatModel`` whose underlying anthropic
    client is a mock, so ``_install_wrappers`` wraps ``create_mock`` and
    ``_call_api`` dispatches through it without touching the network."""
    fake_auth = _FakeAuth()
    with patch("anthropic.AsyncAnthropic") as MockClient:
        inst = MockClient.return_value
        inst.messages.create = create_mock
        model = ClaudeOAuthChatModel(
            auth=fake_auth,
            identity=CLAUDE_CODE_IDENTITY,
            model_name="claude-opus-4-8",
            api_key=None,
            stream=stream,
            generate_kwargs=generate_kwargs or {"max_tokens": 1024},
            client_kwargs={
                "auth_token": "seed",
                "base_url": "https://api.anthropic.com",
            },
        )
    model._fake_auth = fake_auth  # type: ignore[attr-defined]
    return model


def _fake_tool_use_message() -> SimpleNamespace:
    """Anthropic SDK ``Message`` shape with one *prefixed* tool_use block
    (the server echoes back whatever wire name we sent)."""
    return SimpleNamespace(
        id="msg_1",
        model="claude-opus-4-8",
        stop_reason="tool_use",
        content=[
            SimpleNamespace(
                type="tool_use",
                id="t1",
                name="mcp_Bash",
                input={"cmd": "ls"},
            ),
        ],
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )


_TOOLS = [
    {
        "function": {
            "name": "bash",
            "description": "run a shell command",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@pytest.mark.asyncio
async def test_call_api_non_stream_round_trip():
    create_mock = AsyncMock(return_value=_fake_tool_use_message())
    model = _build_oauth_model(create_mock, stream=False)

    user = Msg(name="user", content=[TextBlock(text="list files")], role="user")
    resp = await model._call_api(
        "claude-opus-4-8",
        [user],
        tools=_TOOLS,
        tool_choice=None,
    )

    # --- outbound leg ------------------------------------------------
    assert create_mock.await_count == 1
    sent = create_mock.await_args.kwargs
    # Tool schema name prefixed for the OAuth billing validator.
    assert sent["tools"][0]["name"] == "mcp_Bash"
    assert sent["max_tokens"] == 1024
    # Identity injected as the byte-exact first system block.
    assert sent["system"][0]["text"] == CLAUDE_CODE_IDENTITY
    # Fresh bearer pushed onto the live client before the call.
    assert model.client.auth_token == "fresh-token-xyz"
    assert model._fake_auth.ensure_fresh_calls == 1  # type: ignore[attr-defined]

    # --- inbound leg -------------------------------------------------
    tool_calls = [b for b in resp.content if b.type == "tool_call"]
    assert len(tool_calls) == 1
    # Prefix stripped back to the agent-facing name.
    assert tool_calls[0].name == "bash"


@pytest.mark.asyncio
async def test_call_api_forwards_constructor_generate_kwargs():
    """Constructor-level generate_kwargs (fast-mode ``extra_body``,
    ``stop_sequences`` …) must reach ``messages.create`` — 1.x forwarded
    them and the OAuth dispatch branch relies on it (fast mode ships
    ``extra_body={"speed":"fast"}``).  The Parameters-consumed control
    keys (max_tokens / thinking_enable / thinking_budget) must NOT leak
    through as raw Anthropic API kwargs.
    """
    create_mock = AsyncMock(return_value=_fake_tool_use_message())
    model = _build_oauth_model(
        create_mock,
        stream=False,
        generate_kwargs={
            "max_tokens": 2048,
            "thinking_enable": False,
            "extra_body": {"speed": "fast"},
            "stop_sequences": ["STOP"],
        },
    )

    user = Msg(name="user", content=[TextBlock(text="hi")], role="user")
    await model._call_api("claude-opus-4-8", [user], tools=_TOOLS)

    sent = create_mock.await_args.kwargs
    # Passthrough fields reached the wire (next to the message-thread
    # ``thread`` field, which shares ``extra_body``).
    assert sent["extra_body"]["speed"] == "fast"
    assert sent["stop_sequences"] == ["STOP"]
    # max_tokens came from Parameters (2048), not duplicated/overwritten.
    assert sent["max_tokens"] == 2048
    # Control keys were consumed, not forwarded as invalid API kwargs.
    assert "thinking_enable" not in sent
    assert "thinking_budget" not in sent


@pytest.mark.asyncio
async def test_call_api_translates_disable_thinking():
    """The neutral ``disable_thinking`` flag (Scroll's continuation
    summary, governance generalize) is not an Anthropic API kwarg —
    forwarding it raw is a ``TypeError`` from ``messages.create``.  It
    must become ``thinking={"type": "disabled"}`` and win over both a
    constructor-level ``thinking`` and ``thinking_enable``.
    """
    create_mock = AsyncMock(return_value=_fake_tool_use_message())
    model = _build_oauth_model(
        create_mock,
        stream=False,
        generate_kwargs={
            "max_tokens": 2048,
            "thinking_enable": True,
            "thinking_budget": 1024,
            "thinking": {"type": "adaptive"},
        },
    )

    user = Msg(name="user", content=[TextBlock(text="hi")], role="user")
    await model._call_api(
        "claude-opus-4-8",
        [user],
        disable_thinking=True,
    )

    sent = create_mock.await_args.kwargs
    assert "disable_thinking" not in sent
    assert sent["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_call_api_disable_thinking_uses_low_effort_on_opus_5_5():
    """Claude Opus 5.5 rejects ``thinking={"type": "disabled"}`` with a
    400 at every effort (live 2026-10-24: every continuation summary
    failed).  Thinking there is steered by effort only: adaptive + low,
    merged into any configured ``output_config``, and the
    ``thinking_enable`` budget (also a 400 there) must not be injected.
    """
    create_mock = AsyncMock(return_value=_fake_tool_use_message())
    model = _build_oauth_model(
        create_mock,
        stream=False,
        generate_kwargs={
            "max_tokens": 2048,
            "thinking_enable": True,
            "thinking_budget": 1024,
            "output_config": {"effort": "high", "format": {"type": "x"}},
        },
    )

    user = Msg(name="user", content=[TextBlock(text="hi")], role="user")
    await model._call_api(
        "claude-opus-5-5",
        [user],
        disable_thinking=True,
    )

    sent = create_mock.await_args.kwargs
    assert "disable_thinking" not in sent
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"] == {"effort": "low", "format": {"type": "x"}}


class TestApplyDisableThinking:
    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-1",
            "claude-mythos-5-1",
        ],
    )
    def test_effort_only_models_get_adaptive_low(self, model):
        kwargs = {"disable_thinking": True}
        _apply_disable_thinking(kwargs, model)
        assert kwargs == {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
        }

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-8",
            "claude-opus-4-5",
            "claude-sonnet-4-5",
            "claude-haiku-4-5",
        ],
    )
    def test_older_models_get_disabled(self, model):
        kwargs = {"disable_thinking": True}
        _apply_disable_thinking(kwargs, model)
        assert kwargs == {"thinking": {"type": "disabled"}}

    def test_flag_absent_or_false_is_dropped_without_change(self):
        kwargs = {"disable_thinking": False, "thinking": {"type": "adaptive"}}
        _apply_disable_thinking(kwargs, "claude-opus-5-5")
        assert kwargs == {"thinking": {"type": "adaptive"}}


@pytest.mark.asyncio
async def test_call_api_drops_false_disable_thinking():
    create_mock = AsyncMock(return_value=_fake_tool_use_message())
    model = _build_oauth_model(create_mock, stream=False)

    user = Msg(name="user", content=[TextBlock(text="hi")], role="user")
    await model._call_api(
        "claude-opus-4-8",
        [user],
        disable_thinking=False,
    )

    sent = create_mock.await_args.kwargs
    assert "disable_thinking" not in sent
    assert "thinking" not in sent


def _fake_stream_factory():
    async def _gen():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                id="msg_1",
                model="claude-opus-4-8",
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=0,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=0,
                ),
            ),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(
                type="tool_use",
                id="t1",
                name="mcp_Bash",
            ),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(
                type="input_json_delta",
                partial_json='{"cmd": "ls"}',
            ),
        )
        yield SimpleNamespace(
            type="message_delta",
            usage=SimpleNamespace(output_tokens=5),
            delta=SimpleNamespace(stop_reason="tool_use"),
        )

    return _gen()


@pytest.mark.asyncio
async def test_call_api_stream_round_trip_strips_prefix():
    create_mock = AsyncMock(return_value=_fake_stream_factory())
    model = _build_oauth_model(create_mock, stream=True)

    user = Msg(name="user", content=[TextBlock(text="list files")], role="user")
    gen = await model._call_api(
        "claude-opus-4-8",
        [user],
        tools=_TOOLS,
        tool_choice=None,
    )

    seen_names: list[str] = []
    async for chunk in gen:
        for block in chunk.content:
            if getattr(block, "type", None) == "tool_call":
                seen_names.append(block.name)

    # Outbound tool schema prefixed; bearer refreshed.
    sent = create_mock.await_args.kwargs
    assert sent["tools"][0]["name"] == "mcp_Bash"
    assert model.client.auth_token == "fresh-token-xyz"
    # Every streamed tool_call name is stripped — never leaks the prefix.
    assert seen_names, "expected at least one tool_call chunk"
    assert all(n == "bash" for n in seen_names)
