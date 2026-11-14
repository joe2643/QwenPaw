# -*- coding: utf-8 -*-
"""Tests for QwenPaw's own tools offered to a third-party backend."""

# pylint: disable=protected-access

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agentscope.message import TextBlock
from agentscope.tool import ToolChunk
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from qwenpaw.agents.tools import agent_management
from qwenpaw.app import agent_context
from qwenpaw.app.routers import harnesses as harnesses_router
from qwenpaw.harnesses import advisor, host_tools, host_tools_bridge
from qwenpaw.harnesses.host_tools import HostToolContext

_ALL = frozenset({"main", "worker", "advisor"})


def _agent(
    agent_id: str = "main",
    *,
    tools: tuple[str, ...] = (),
    advisor_mode: Any = None,
) -> Any:
    """An agent config with only what the host tools read."""
    return SimpleNamespace(
        id=agent_id,
        tools=SimpleNamespace(
            builtin_tools={
                name: SimpleNamespace(enabled=True) for name in tools
            },
        ),
        advisor_mode=advisor_mode
        or SimpleNamespace(
            enabled=False,
            on_demand_enabled=True,
            advisor_model=None,
            max_consults=32,
            recent_messages=20,
            advisor_thinking="off",
        ),
    )


def _advisor_mode(**changes: Any) -> Any:
    values = {
        "enabled": True,
        "on_demand_enabled": True,
        "advisor_model": None,
        "max_consults": 32,
        "recent_messages": 20,
        "advisor_thinking": "off",
    }
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.fixture(autouse=True)
def _clean_registry():
    host_tools._contexts.clear()
    host_tools._consults.clear()
    yield
    host_tools._contexts.clear()
    host_tools._consults.clear()


def _serve(monkeypatch, agent_config: Any, agent_ids=_ALL) -> None:
    async def load_agent(_agent_id: str):
        return agent_config, agent_ids

    monkeypatch.setattr(host_tools, "load_agent", load_agent)


# ---------------------------------------------------------------------
# Who may use what
# ---------------------------------------------------------------------


def test_a_session_is_known_only_by_its_token() -> None:
    context = HostToolContext(agent_id="main", session_id="chat-1")

    token = host_tools.register(context)
    other = host_tools.register(context)

    assert token != other and len(token) > 30
    assert host_tools.context_for(token) == context
    assert host_tools.context_for("") is None
    assert host_tools.context_for("made-up") is None

    host_tools.update(token, task="Fix the build", channel="whatsapp")
    updated = host_tools.context_for(token)
    assert (updated.task, updated.channel) == ("Fix the build", "whatsapp")
    assert updated.session_id == "chat-1"

    host_tools.unregister(token)
    assert host_tools.context_for(token) is None
    assert host_tools.context_for(other) == context


def test_agent_tools_follow_the_agents_own_tool_switches() -> None:
    config = _agent(tools=("list_agents", "check_agent_task"))

    assert host_tools.enabled_tools(config, frozenset({"main"})) == [
        "list_agents",
        "check_agent_task",
    ]
    assert [spec["name"] for spec in host_tools.tool_specs(config)] == [
        "list_agents",
        "check_agent_task",
    ]
    assert host_tools.enabled_tools(_agent(), _ALL) == []


@pytest.mark.parametrize(
    ("config", "agent_ids", "route"),
    [
        # The advisor agent is the default: asking it is a chat with
        # another agent, so that has to be allowed.
        (_agent(tools=("chat_with_agent",)), _ALL, ("agent", "advisor")),
        (_agent(), _ALL, None),
        (_agent(tools=("chat_with_agent",)), frozenset({"main"}), None),
        # Nobody is their own advisor.
        (_agent("advisor", tools=("chat_with_agent",)), _ALL, None),
        # Advisor Mode on: the advisor agent, without the chat switch.
        (
            _agent(advisor_mode=_advisor_mode()),
            _ALL,
            ("agent", "advisor"),
        ),
        # A model named for the job wins over the advisor agent.
        (
            _agent(advisor_mode=_advisor_mode(advisor_model="slot")),
            _ALL,
            ("model", "slot"),
        ),
        # Advisor Mode on and no advisor agent: the agent's own model.
        (
            _agent(advisor_mode=_advisor_mode()),
            frozenset({"main"}),
            ("model", None),
        ),
        (
            _agent(advisor_mode=_advisor_mode(on_demand_enabled=False)),
            frozenset({"main"}),
            None,
        ),
    ],
)
def test_who_answers_a_consultation(config, agent_ids, route) -> None:
    assert advisor.advisor_route(config, agent_ids) == route
    offered = host_tools.CONSULT_ADVISOR in host_tools.enabled_tools(
        config,
        agent_ids,
    )
    assert offered is (route is not None)


def test_bridge_address_is_one_that_can_be_connected_to(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_management,
        "resolve_agent_api_base_url",
        lambda: "http://0.0.0.0:8088",
    )

    assert host_tools.bridge_url() == (
        "http://127.0.0.1:8088/api/harnesses/host-tools"
    )


# ---------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------


async def test_a_tool_runs_as_the_conversation_that_called_it(
    monkeypatch,
) -> None:
    seen: dict[str, Any] = {}

    async def chat_with_agent(**kwargs: Any) -> ToolChunk:
        seen["arguments"] = kwargs
        seen["caller"] = {
            "agent": agent_context.get_current_agent_id(),
            "session": agent_context.get_current_session_id(),
            "root": agent_context.get_current_root_session_id(),
            "user": agent_context.get_current_user_id(),
            "channel": agent_context.get_current_channel(),
            "meta": agent_context.get_current_channel_meta(),
        }
        return ToolChunk(content=[TextBlock(type="text", text="hello back")])

    monkeypatch.setattr(agent_management, "chat_with_agent", chat_with_agent)
    _serve(monkeypatch, _agent(tools=("chat_with_agent",)))
    context = HostToolContext(
        agent_id="main",
        session_id="whatsapp:group:1@g.us",
        user_id="+100",
        channel="whatsapp",
        channel_meta={"chat_jid": "1@g.us", "is_group": True},
    )

    text = await host_tools.call_tool(
        None,
        context,
        "chat_with_agent",
        {"to_agent": "worker", "text": "hi"},
    )

    assert text == "hello back"
    assert seen["arguments"] == {"to_agent": "worker", "text": "hi"}
    assert seen["caller"] == {
        "agent": "main",
        "session": "whatsapp:group:1@g.us",
        "root": "whatsapp:group:1@g.us",
        "user": "+100",
        "channel": "whatsapp",
        "meta": {"chat_jid": "1@g.us", "is_group": True},
    }


async def test_a_tool_the_agent_has_switched_off_is_refused(
    monkeypatch,
) -> None:
    _serve(monkeypatch, _agent(tools=("list_agents",)))
    context = HostToolContext(agent_id="main", session_id="chat-1")

    with pytest.raises(PermissionError, match="chat_with_agent"):
        await host_tools.call_tool(
            None,
            context,
            "chat_with_agent",
            {"to_agent": "worker", "text": "hi"},
        )
    with pytest.raises(PermissionError, match="execute_shell_command"):
        await host_tools.call_tool(
            None,
            context,
            "execute_shell_command",
            {"command": "id"},
        )


async def test_arguments_the_tool_does_not_take_are_refused(
    monkeypatch,
) -> None:
    _serve(monkeypatch, _agent(tools=("list_agents", "chat_with_agent")))
    context = HostToolContext(agent_id="main", session_id="chat-1")

    # ``base_url`` would point the tool at another server.
    with pytest.raises(ValueError, match="base_url"):
        await host_tools.call_tool(
            None,
            context,
            "list_agents",
            {"base_url": "http://elsewhere"},
        )
    with pytest.raises(ValueError):
        await host_tools.call_tool(None, context, "chat_with_agent", {})


# ---------------------------------------------------------------------
# The advisor
# ---------------------------------------------------------------------


def _capture_chat(monkeypatch, reply: str = "Take route B.") -> list[dict]:
    calls: list[dict] = []

    async def chat_with_agent(**kwargs: Any) -> ToolChunk:
        calls.append(
            {**kwargs, "caller": agent_context.get_current_agent_id()},
        )
        return ToolChunk(
            content=[
                TextBlock(
                    type="text",
                    text=f"[SESSION: {kwargs['session_id']}]\n\n{reply}",
                ),
            ],
        )

    monkeypatch.setattr(agent_management, "chat_with_agent", chat_with_agent)
    return calls


async def test_a_consultation_goes_to_the_advisor_agent(monkeypatch) -> None:
    calls = _capture_chat(monkeypatch)
    _serve(monkeypatch, _agent(tools=("chat_with_agent",)))
    context = HostToolContext(
        agent_id="main",
        session_id="chat-1",
        task="Migrate the database",
    )

    first = await host_tools.call_tool(
        None,
        context,
        host_tools.CONSULT_ADVISOR,
        {"question": "Route A or route B?"},
    )
    await host_tools.call_tool(
        None,
        context,
        host_tools.CONSULT_ADVISOR,
        {"question": "And after that?"},
    )

    assert first == "Take route B.\n\n(31 consultations left)"
    assert [call["to_agent"] for call in calls] == ["advisor", "advisor"]
    assert calls[0]["caller"] == "main"
    assert calls[0]["text"].startswith(
        "[Agent main requesting] Route A or route B?",
    )
    assert "Migrate the database" in calls[0]["text"]
    # One conversation with the advisor per conversation of the agent, so
    # the second question has the first answer behind it.
    assert calls[0]["session_id"] == calls[1]["session_id"]
    assert calls[0]["session_id"].startswith("main:to:advisor:")
    other = HostToolContext(agent_id="main", session_id="chat-2")
    await host_tools.call_tool(
        None,
        other,
        host_tools.CONSULT_ADVISOR,
        {"question": "Unrelated?"},
    )
    assert calls[2]["session_id"] != calls[0]["session_id"]


async def test_consultations_are_capped_per_conversation(monkeypatch) -> None:
    calls = _capture_chat(monkeypatch)
    _serve(
        monkeypatch,
        _agent(advisor_mode=_advisor_mode(max_consults=1)),
    )
    context = HostToolContext(agent_id="main", session_id="chat-1")
    arguments = {"question": "Which way?"}

    first = await host_tools.call_tool(
        None,
        context,
        host_tools.CONSULT_ADVISOR,
        arguments,
    )
    second = await host_tools.call_tool(
        None,
        context,
        host_tools.CONSULT_ADVISOR,
        arguments,
    )

    assert first.endswith("(0 consultations left)")
    assert "as often as this conversation allows" in second
    assert len(calls) == 1
    # An empty question asks nothing and costs nothing.
    empty = await host_tools.call_tool(
        None,
        HostToolContext(agent_id="main", session_id="chat-9"),
        host_tools.CONSULT_ADVISOR,
        {"question": "  "},
    )
    assert "concrete question" in empty
    assert ("main", "chat-9") not in host_tools._consults


async def test_a_named_advisor_model_answers_instead_of_the_agent(
    monkeypatch,
) -> None:
    asked: dict[str, Any] = {}

    class FakeAdvisorClient:
        def __init__(self, **kwargs: Any) -> None:
            asked["client"] = kwargs

        async def ask(self, messages: list[dict[str, str]]) -> str:
            asked["messages"] = messages
            return "Stop and re-plan."

    monkeypatch.setattr(
        "qwenpaw.modes.advisor.models.AdvisorClient",
        FakeAdvisorClient,
    )
    calls = _capture_chat(monkeypatch)
    config = _agent(
        advisor_mode=_advisor_mode(
            advisor_model="fable-slot",
            advisor_thinking="high",
        ),
    )
    _serve(monkeypatch, config)
    context = HostToolContext(
        agent_id="main",
        session_id="chat-1",
        task="Ship the release",
    )

    text = await host_tools.call_tool(
        None,
        context,
        host_tools.CONSULT_ADVISOR,
        {"question": "Is the plan sound?"},
    )

    assert text == "Stop and re-plan.\n\n(31 consultations left)"
    assert calls == []
    assert asked["client"]["model_slot"] == "fable-slot"
    assert asked["client"]["thinking"] == "high"
    system, request = asked["messages"]
    assert system["role"] == "system"
    assert "Is the plan sound?" in request["content"]
    assert "Ship the release" in request["content"]


async def test_an_advisor_that_cannot_be_reached_says_so(monkeypatch) -> None:
    async def chat_with_agent(**_kwargs: Any) -> ToolChunk:
        raise RuntimeError("advisor agent is down")

    monkeypatch.setattr(agent_management, "chat_with_agent", chat_with_agent)
    _serve(monkeypatch, _agent(tools=("chat_with_agent",)))

    text = await host_tools.call_tool(
        None,
        HostToolContext(agent_id="main", session_id="chat-1"),
        host_tools.CONSULT_ADVISOR,
        {"question": "Which way?"},
    )

    assert "could not be reached" in text


# ---------------------------------------------------------------------
# The endpoints
# ---------------------------------------------------------------------


def _request(token: str) -> Any:
    return SimpleNamespace(
        headers={host_tools.TOKEN_HEADER: token},
        app=SimpleNamespace(
            state=SimpleNamespace(multi_agent_manager="the-manager"),
        ),
    )


async def test_endpoints_refuse_a_token_they_do_not_know() -> None:
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as listed:
        await harnesses_router.get_host_tools(_request("made-up"))
    with pytest.raises(HTTPException) as called:
        await harnesses_router.post_host_tool_call(
            harnesses_router.HostToolCall(name="list_agents"),
            _request(""),
        )

    assert listed.value.status_code == called.value.status_code == 401


async def test_endpoints_list_and_run_the_sessions_tools(monkeypatch) -> None:
    async def list_agents(**_kwargs: Any) -> ToolChunk:
        return ToolChunk(content=[TextBlock(type="text", text='{"a": 1}')])

    monkeypatch.setattr(agent_management, "list_agents", list_agents)
    _serve(monkeypatch, _agent(tools=("list_agents",)))
    token = host_tools.register(
        HostToolContext(agent_id="main", session_id="chat-1"),
    )

    listed = await harnesses_router.get_host_tools(_request(token))
    ran = await harnesses_router.post_host_tool_call(
        harnesses_router.HostToolCall(name="list_agents"),
        _request(token),
    )
    refused = await harnesses_router.post_host_tool_call(
        harnesses_router.HostToolCall(
            name="chat_with_agent",
            arguments={"to_agent": "worker", "text": "hi"},
        ),
        _request(token),
    )

    assert [tool["name"] for tool in listed["tools"]] == ["list_agents"]
    assert ran == {"text": '{"a": 1}', "is_error": False}
    # A refusal is an answer the model reads, not a protocol error.
    assert refused["is_error"] is True
    assert "not enabled" in refused["text"]


# ---------------------------------------------------------------------
# The bridge process
# ---------------------------------------------------------------------


class _HostToolsHandler(BaseHTTPRequestHandler):
    """What the QwenPaw server answers, for the bridge to forward."""

    seen: list[dict[str, Any]] = []

    def _send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        self.seen.append(
            {
                "path": self.path,
                "token": self.headers.get("X-QwenPaw-Host-Tools-Token"),
            },
        )
        self._send(
            {
                "tools": [
                    host_tools._SPECS["list_agents"],
                    host_tools._SPECS[host_tools.CONSULT_ADVISOR],
                ],
            },
        )

    def do_POST(self) -> None:  # pylint: disable=invalid-name
        length = int(self.headers.get("Content-Length") or 0)
        call = json.loads(self.rfile.read(length))
        self.seen.append(
            {
                "path": self.path,
                "token": self.headers.get("X-QwenPaw-Host-Tools-Token"),
                "call": call,
            },
        )
        if call["name"] == "list_agents":
            self._send({"text": "nobody home", "is_error": True})
        else:
            self._send({"text": "Ask the user first.", "is_error": False})

    def log_message(self, *_args: Any) -> None:
        """Keep the test output quiet."""


async def test_bridge_process_forwards_tools_over_mcp() -> None:
    # The real script, started the way the backend starts it: by path, in
    # isolated mode, knowing only the address and its token.
    _HostToolsHandler.seen = []
    server = HTTPServer(("127.0.0.1", 0), _HostToolsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/host-tools"
    script = Path(host_tools_bridge.__file__).resolve()
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-B", str(script)],
        env={
            host_tools_bridge.URL_ENV: url,
            host_tools_bridge.TOKEN_ENV: "session-token",
        },
    )
    try:
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                answer = await session.call_tool(
                    host_tools.CONSULT_ADVISOR,
                    {"question": "Which way?"},
                )
                failed = await session.call_tool("list_agents", {})
    finally:
        server.shutdown()
        server.server_close()

    assert [tool.name for tool in listed.tools] == [
        "list_agents",
        host_tools.CONSULT_ADVISOR,
    ]
    assert listed.tools[1].inputSchema["required"] == ["question"]
    assert answer.isError is False
    assert answer.content[0].text == "Ask the user first."
    assert failed.isError is True
    assert "nobody home" in failed.content[0].text
    seen = _HostToolsHandler.seen
    assert {entry["token"] for entry in seen} == {"session-token"}
    assert seen[-2]["path"] == "/host-tools/call"
    assert seen[-2]["call"] == {
        "name": host_tools.CONSULT_ADVISOR,
        "arguments": {"question": "Which way?"},
    }
