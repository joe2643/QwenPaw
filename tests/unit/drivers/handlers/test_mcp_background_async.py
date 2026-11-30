# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for native background async MCP tool execution + task_wake."""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from typing import Any

import pytest

from qwenpaw.agents.tools.agent_management import format_background_status_text
from qwenpaw.app import agent_context, multi_agent_manager
from qwenpaw.app.routers import console as console_router
from qwenpaw.drivers.capabilities import DriverInvocation, format_capability_id
from qwenpaw.drivers.constants import (
    CAPABILITY_KIND_TOOL,
    DRIVER_OPERATION_INVOKE,
    PROTOCOL_MCP,
)
from qwenpaw.drivers.contracts import DriverCard
from qwenpaw.drivers.policy_types import DriverPolicy
from qwenpaw.drivers.credentials.providers import NoneProvider
from qwenpaw.drivers.handlers.mcp import (
    MCPDriverHandler,
    _mcp_tool_to_capability,
)


def _ask_gemini_tool() -> SimpleNamespace:
    return SimpleNamespace(
        name="ask_gemini",
        description="Ask Gemini",
        inputSchema={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "session_id": {"type": "string"},
                "async": {
                    "type": "boolean",
                    "default": True,
                    "x-qwenpaw-background": True,
                    "x-qwenpaw-timeout": 99999,
                    "x-qwenpaw-session-prefix": "gem_",
                },
                "notify": {"type": "boolean", "default": True},
            },
            "required": ["question"],
        },
    )


class _FakeMCPClient:
    def __init__(
        self,
        tools: list[Any],
        *,
        gate: asyncio.Event | None = None,
        is_error: bool = False,
        reply_text: str | None = None,
    ) -> None:
        self._tools = tools
        self._gate = gate
        self._is_error = is_error
        self._reply_text = reply_text
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[Any]:
        return list(self._tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, dict(arguments)))
        if self._gate is not None:
            await self._gate.wait()
        sid = (
            arguments.get("session_id")
            or arguments.get("_allocated_session_id")
            or "gem_fallback"
        )
        text = self._reply_text or f"[session_id: {sid}]\n\nCarbon High answer"
        return SimpleNamespace(
            content=[SimpleNamespace(text=text)],
            isError=self._is_error,
        )


def _make_handler(client: _FakeMCPClient, driver_name: str = "ask_gemini") -> MCPDriverHandler:
    card = DriverCard(
        name=driver_name,
        protocol="mcp",
        endpoint={"transport": "stdio", "command": "true"},
        config={},
        policy=DriverPolicy(default_effect="allow"),
    )
    handler = MCPDriverHandler(card, NoneProvider())
    handler._client = client
    return handler


def test_background_schema_strips_vendor_extensions() -> None:
    cap = _mcp_tool_to_capability("ask_gemini", _ask_gemini_tool())
    async_prop = cap.input_schema["properties"]["async"]
    assert "x-qwenpaw-background" not in async_prop
    assert "x-qwenpaw-timeout" not in async_prop
    assert "x-qwenpaw-session-prefix" not in async_prop
    assert async_prop["type"] == "boolean"
    assert async_prop["default"] is True
    assert cap.metadata["background_spec"] == {
        "default_async": True,
        "timeout": 99999,
        "session_prefix": "gem_",
    }


@pytest.mark.asyncio
async def test_default_async_submits_immediately_and_wakes_on_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()
    client = _FakeMCPClient([_ask_gemini_tool()], gate=gate)
    handler = _make_handler(client)

    wakes: list[tuple[Any, Any, str]] = []
    fake_manager = object()
    monkeypatch.setattr(
        multi_agent_manager,
        "get_registered_multi_agent_manager",
        lambda: fake_manager,
    )
    monkeypatch.setattr(
        console_router,
        "schedule_wake",
        lambda mgr, target, text: wakes.append((mgr, target, text)),
    )

    tok_a = agent_context._current_agent_id.set("default")
    tok_s = agent_context._current_session_id.set("whatsapp:dm:123")
    tok_u = agent_context._current_user_id.set("123")
    tok_c = agent_context._current_channel.set("whatsapp")
    tok_m = agent_context._current_channel_meta.set({"chat_jid": "123@s.whatsapp.net"})
    try:
        cap_id = format_capability_id(
            PROTOCOL_MCP,
            "ask_gemini",
            CAPABILITY_KIND_TOOL,
            DRIVER_OPERATION_INVOKE,
            "ask_gemini",
        )
        res = await handler.invoke_capability(
            DriverInvocation(
                capability_id=cap_id,
                payload={"question": "Review architecture"},
                request_context={"user_id": "123", "session_id": "whatsapp:dm:123"},
            ),
        )
    finally:
        agent_context._current_agent_id.reset(tok_a)
        agent_context._current_session_id.reset(tok_s)
        agent_context._current_user_id.reset(tok_u)
        agent_context._current_channel.reset(tok_c)
        agent_context._current_channel_meta.reset(tok_m)

    assert res.ok is True
    text = str(res.value)
    task_match = re.search(r"\[TASK_ID:\s*(task-[a-f0-9]+)\]", text)
    sess_match = re.search(r"\[SESSION:\s*(gem_[a-f0-9]+)\]", text)
    assert task_match is not None
    assert sess_match is not None
    assert "[TIMEOUT: 99999s]" in text
    assert "Do NOT wait or poll" in text

    task_id = task_match.group(1)
    allocated_sid = sess_match.group(1)

    # Task is running before gate opens.
    running_state = await console_router.get_console_chat_task(task_id)
    assert running_state["status"] == "running"
    assert wakes == []

    # Release MCP tool call and wait for background task completion.
    gate.set()
    for _ in range(50):
        done_state = await console_router.get_console_chat_task(task_id)
        if done_state["status"] == "finished":
            break
        await asyncio.sleep(0.01)

    done_state = await console_router.get_console_chat_task(task_id)
    assert done_state["status"] == "finished"
    formatted = format_background_status_text(task_id, done_state)
    assert f"[session_id: {allocated_sid}]" in formatted
    assert "Carbon High answer" in formatted

    assert len(client.calls) == 1
    called_name, called_args = client.calls[0]
    assert called_name == "ask_gemini"
    assert called_args["_allocated_session_id"] == allocated_sid
    assert "async" not in called_args
    assert "notify" not in called_args

    assert len(wakes) == 1
    mgr, target, notice = wakes[0]
    assert mgr is fake_manager
    assert target.agent_id == "default"
    assert target.session_id == "whatsapp:dm:123"
    assert target.channel == "whatsapp"
    assert f"<worker-output>\n[session_id: {allocated_sid}]" in notice
    assert "Carbon High answer" in notice


@pytest.mark.asyncio
async def test_explicit_async_false_runs_synchronously() -> None:
    client = _FakeMCPClient([_ask_gemini_tool()])
    handler = _make_handler(client)
    cap_id = format_capability_id(
        PROTOCOL_MCP,
        "ask_gemini",
        CAPABILITY_KIND_TOOL,
        DRIVER_OPERATION_INVOKE,
        "ask_gemini",
    )
    res = await handler.invoke_capability(
        DriverInvocation(
            capability_id=cap_id,
            payload={
                "question": "Quick sync check",
                "session_id": "[SESSION: gem_existing123]",
                "async": False,
            },
            request_context={},
        ),
    )
    assert res.ok is True
    assert getattr(res.value, "isError", True) is False
    assert "Carbon High answer" in res.value.content[0].text
    assert client.calls[0][1] == {
        "question": "Quick sync check",
        "session_id": "[SESSION: gem_existing123]",
    }


@pytest.mark.asyncio
async def test_regular_mcp_tool_preserves_async_argument() -> None:
    normal_tool = SimpleNamespace(
        name="run_job",
        description="Regular MCP tool",
        inputSchema={
            "type": "object",
            "properties": {"async": {"type": "boolean"}},
        },
    )
    client = _FakeMCPClient([normal_tool])
    handler = _make_handler(client, driver_name="other_mcp")
    cap_id = format_capability_id(
        PROTOCOL_MCP,
        "other_mcp",
        CAPABILITY_KIND_TOOL,
        DRIVER_OPERATION_INVOKE,
        "run_job",
    )
    res = await handler.invoke_capability(
        DriverInvocation(
            capability_id=cap_id,
            payload={"async": True, "notify": False},
            request_context={},
        ),
    )
    assert res.ok is True
    assert client.calls[0][1] == {"async": True, "notify": False}


@pytest.mark.asyncio
async def test_async_mcp_error_wakes_with_failed_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeMCPClient(
        [_ask_gemini_tool()],
        is_error=True,
        reply_text="ask_gemini failed: quota exhausted",
    )
    handler = _make_handler(client)
    wakes: list[tuple[Any, Any, str]] = []
    fake_manager = object()
    monkeypatch.setattr(
        multi_agent_manager,
        "get_registered_multi_agent_manager",
        lambda: fake_manager,
    )
    monkeypatch.setattr(
        console_router,
        "schedule_wake",
        lambda mgr, target, text: wakes.append((mgr, target, text)),
    )

    tok_a = agent_context._current_agent_id.set("default")
    tok_s = agent_context._current_session_id.set("console:1")
    tok_c = agent_context._current_channel.set("console")
    try:
        cap_id = format_capability_id(
            PROTOCOL_MCP,
            "ask_gemini",
            CAPABILITY_KIND_TOOL,
            DRIVER_OPERATION_INVOKE,
            "ask_gemini",
        )
        res = await handler.invoke_capability(
            DriverInvocation(
                capability_id=cap_id,
                payload={"question": "Test error"},
                request_context={},
            ),
        )
    finally:
        agent_context._current_agent_id.reset(tok_a)
        agent_context._current_session_id.reset(tok_s)
        agent_context._current_channel.reset(tok_c)

    assert res.ok is True
    task_match = re.search(r"\[TASK_ID:\s*(task-[a-f0-9]+)\]", str(res.value))
    assert task_match is not None
    task_id = task_match.group(1)

    for _ in range(50):
        done_state = await console_router.get_console_chat_task(task_id)
        if done_state["status"] == "finished":
            break
        await asyncio.sleep(0.01)

    assert len(wakes) == 1
    assert "status: failed" in wakes[0][2]
    assert "quota exhausted" in wakes[0][2]

