# -*- coding: utf-8 -*-
"""Tests for the v2.1 snapshot-based decision path.

The decision step now mirrors the action step's session-snapshot
pattern: a transient 2.0 ``agentscope.agent.Agent`` runs with the main
agent's ``sys_prompt`` + ``name`` and a snapshot of the chat's persisted
memory.  Persona / past exchanges arrive through memory instead of a
text-rendered prompt slot, which was emitting ``agent_name="Default"``
when ``load_agent_config`` returned the fallback.

2.0 port note: agentscope 2.0 dropped ``ReActAgent`` (and its
``memory`` / ``max_iters`` constructor kwargs).  Transient agents are
now built with ``Agent`` + ``ReActConfig(max_iters=...)`` and seeded
with the snapshot via ``agent.state.context`` after construction — so
these tests monkeypatch ``listen_responder.Agent`` and assert on
``system_prompt`` / ``react_config`` / injected ``state.context``.

These tests verify the snapshot branch directly, without going through
the bare-agent fallback that legacy callers still hit.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from qwenpaw.agents.memory.listen import listen_responder
from qwenpaw.agents.memory.listen.listen_types import ListenConfig


class _FakeSessionService:
    def __init__(self, state: dict | None = None):
        self._state = state or {}

    async def get_session_state_dict(self, session_id, user_id, channel):
        return self._state


def _make_cfg(**overrides) -> ListenConfig:
    cfg = ListenConfig(
        enabled=True,
        interval_minutes=5,
        channel_name="whatsapp",
        chat_id="12345@g.us",
        chat_meta={"chat_jid": "12345@g.us"},
        agent_id="default",
        verbosity="normal",
        session_id="whatsapp:group:12345@g.us",
        user_id="group:12345@g.us",
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


async def test_ask_with_workspace_uses_main_agent_persona(monkeypatch):
    """When ``workspace.agent`` exists, the decision sub-agent must be
    built with main_agent.name and main_agent.sys_prompt — NOT with the
    load_agent_config fallback that gave us 'Default'."""
    from agentscope.message import Msg, TextBlock
    from agentscope.state import AgentState

    main_agent = SimpleNamespace(
        name="範例",  # 範例 (BotA1) – verifying CJK passes through
        sys_prompt=(
            "You are 範例, a peer in this chat. You speak with warmth."
        ),
    )
    # Non-empty snapshot so we can assert it reaches the sub-agent's 2.0
    # ``state.context`` (the replacement for the 1.x ``memory`` kwarg).
    snap = AgentState(
        context=[
            Msg(
                name="user",
                role="user",
                content=[TextBlock(type="text", text="past question")],
            ),
        ],
    ).model_dump(mode="json")
    workspace = SimpleNamespace(
        agent=main_agent,
        runner=SimpleNamespace(
            session=_FakeSessionService({"agent": {"state": snap}}),
        ),
    )

    captured: dict[str, Any] = {}
    built: list[Any] = []

    class _CapturingAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            # 2.0 ``Agent`` seeds its conversation post-construction via
            # ``agent.state.context`` (see ``_inject_context``).
            self.state = SimpleNamespace(context=[], summary="")
            built.append(self)

        async def reply(self, msg):
            class _Resp:
                def get_text_content(self):
                    return "PASS"

            return _Resp()

    monkeypatch.setattr(
        listen_responder,
        "Agent",
        _CapturingAgent,
    )
    # Avoid real model creation.
    monkeypatch.setattr(
        listen_responder,
        "create_model_and_formatter",
        lambda agent_id: (object(), object()),
    )

    raw = await listen_responder._ask_llm_to_chime_in(
        history_text="[alice]: hi",
        config=_make_cfg(),
        workspace=workspace,
    )
    assert raw == "PASS"
    # Main agent's name and sys_prompt reached the sub-agent.
    assert captured["name"] == "範例"
    assert "範例" in captured["system_prompt"]
    # No tools on the decision agent.
    from agentscope.tool import Toolkit

    assert isinstance(captured["toolkit"], Toolkit)
    # 2.0: reasoning-loop budget rides on ReActConfig, not a bare kwarg.
    from agentscope.agent import ReActConfig

    assert isinstance(captured["react_config"], ReActConfig)
    assert captured["react_config"].max_iters == 1
    # Snapshot memory was injected onto the sub-agent's 2.0 state.context.
    injected = built[0].state.context
    assert len(injected) == 1
    assert injected[0].get_text_content() == "past question"


async def test_ask_without_workspace_uses_text_render_fallback(monkeypatch):
    """Tests that pass only history + config (no workspace kwarg) must
    still get a usable decision via the text-render fallback path.
    Critical because the legacy test fixtures hit this code path."""

    captured: dict[str, Any] = {}

    class _CapturingAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def reply(self, msg):
            # 2.0 ``Msg.content`` is a list of blocks; read the rendered
            # text via the public accessor rather than the raw list.
            captured["user_msg_content"] = msg.get_text_content()

            class _Resp:
                def get_text_content(self):
                    return "CHIME"

            return _Resp()

    monkeypatch.setattr(
        listen_responder,
        "Agent",
        _CapturingAgent,
    )
    monkeypatch.setattr(
        listen_responder,
        "create_model_and_formatter",
        lambda agent_id: (object(), object()),
    )
    # load_agent_config will be called by the fallback; stub it.
    monkeypatch.setattr(
        listen_responder,
        "load_agent_config",
        lambda agent_id: SimpleNamespace(name="StubBot", language="en"),
    )

    raw = await listen_responder._ask_llm_to_chime_in(
        history_text="[alice]: lunch?",
        config=_make_cfg(),
        prior_conversation_text="[user]: hi\n[assistant]: hi there",
    )
    assert raw == "CHIME"
    # Fallback uses ListenDecider name + generic sys_prompt.
    assert captured["name"] == "ListenDecider"
    # 2.0: the bare decision Agent takes no ``memory`` constructor kwarg
    # (the fallback path injects nothing — it's memory-less by design).
    assert "memory" not in captured
    # Persona block is synthesised into the user-turn content.
    user_content = captured.get("user_msg_content", "")
    assert "StubBot" in user_content
    assert "[user]: hi" in user_content
    assert "[+alice]: lunch?".lower() in user_content.lower() or \
        "[alice]: lunch?" in user_content


async def test_ask_with_workspace_disables_thinking_on_model(monkeypatch):
    """Decision step returns one token (CHIME/PASS); any provider-side
    reasoning is wasted latency.  ``_disable_thinking_on_model`` must
    drill through the wrapper chain and add the disable-thinking knobs
    to the inner model's ``generate_kwargs``."""

    # Simulate the project's wrapper chain:
    #   RetryChatModel._inner -> TokenRecordingModelWrapper._model
    #     -> OpenAIChatModelCompat (has generate_kwargs)
    class _InnerModel:
        def __init__(self):
            self.generate_kwargs: dict = {}
            self.reasoning_effort = "high"

    class _TokenWrapper:
        def __init__(self, inner):
            self._model = inner

    class _RetryWrapper:
        def __init__(self, inner):
            self._inner = inner

    inner = _InnerModel()
    wrapper = _RetryWrapper(_TokenWrapper(inner))

    listen_responder._disable_thinking_on_model(wrapper)

    assert "extra_body" in inner.generate_kwargs
    extra = inner.generate_kwargs["extra_body"]
    assert extra["thinking"] == {"type": "disabled"}
    assert extra["enable_thinking"] is False
    # Reasoning effort cleared for OpenAI-style reasoning models.
    assert inner.reasoning_effort is None


async def test_ask_with_workspace_but_no_main_agent_falls_back_gracefully(
    monkeypatch,
):
    """When ``workspace.agent`` is None (e.g. workspace under construction),
    the snapshot path uses a minimal persona-only sys_prompt so the
    sub-agent still has identity context."""

    workspace = SimpleNamespace(
        agent=None,
        runner=SimpleNamespace(session=_FakeSessionService()),
    )

    captured: dict[str, Any] = {}

    class _CapturingAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.state = SimpleNamespace(context=[], summary="")

        async def reply(self, msg):
            class _Resp:
                def get_text_content(self):
                    return "PASS"

            return _Resp()

    monkeypatch.setattr(
        listen_responder,
        "Agent",
        _CapturingAgent,
    )
    monkeypatch.setattr(
        listen_responder,
        "create_model_and_formatter",
        lambda agent_id: (object(), object()),
    )

    raw = await listen_responder._ask_llm_to_chime_in(
        history_text="[alice]: hi",
        config=_make_cfg(),
        workspace=workspace,
    )
    assert raw == "PASS"
    assert captured["name"] == "Assistant"
    # Falls back to a minimal sys_prompt rather than empty string.
    assert "peer in a group chat" in captured["system_prompt"].lower()


pytestmark = pytest.mark.asyncio
