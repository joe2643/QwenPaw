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


def test_submit_tool_offers_the_backend_command() -> None:
    """An agent on a third-party backend hands work on with the same
    options as a QwenPaw one, a swarm included."""
    properties = host_tools._SPECS["submit_to_agent"]["inputSchema"][
        "properties"
    ]
    assert properties["command"]["type"] == "string"
    assert "swarm" in properties["command"]["description"]


# ---------------------------------------------------------------------
# Host-bridged background-async MCP drivers
# ---------------------------------------------------------------------


async def test_host_bridged_mcp_runs_background_async_and_wakes(
    monkeypatch,
) -> None:
    """A background-async MCP driver bridged via host_tools returns a task id
    immediately and wakes the calling conversation when it finishes."""
    import asyncio
    import re

    from qwenpaw.app import multi_agent_manager
    from qwenpaw.app.routers import console as console_router
    from qwenpaw.drivers.contracts import DriverCard
    from qwenpaw.drivers.credentials.providers import NoneProvider
    from qwenpaw.drivers.handlers.mcp import MCPDriverHandler
    from qwenpaw.drivers.policy_types import DriverPolicy

    gate = asyncio.Event()
    calls: list[tuple[str, dict[str, Any]]] = []

    ask_gemini_tool = SimpleNamespace(
        name="ask_gemini",
        description="Ask Gemini",
        inputSchema={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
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

    class _FakeClient:
        async def list_tools(self) -> list[Any]:
            return [ask_gemini_tool]

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            calls.append((name, dict(arguments)))
            await gate.wait()
            sid = arguments.get("_allocated_session_id") or "gem_sync"
            return SimpleNamespace(
                content=[SimpleNamespace(text=f"[session_id: {sid}]\n\nDone")],
                isError=False,
            )

    card = DriverCard(
        name="ask_gemini",
        protocol="mcp",
        endpoint={"transport": "stdio", "command": "true"},
        config={},
        policy=DriverPolicy(default_effect="allow"),
    )
    handler = MCPDriverHandler(card, NoneProvider())
    handler._client = _FakeClient()

    class _FakeDriverManager:
        async def list_driver_capabilities(
            self,
            name: str,
            *,
            kind: str | None = None,
            request_context: dict[str, str] | None = None,
        ) -> list[Any]:
            del kind
            assert name == "ask_gemini"
            return await handler.list_capabilities(
                request_context=request_context,
            )

        async def invoke_capability(self, invocation: Any) -> Any:
            return await handler.invoke_capability(invocation)

    class _FakeManager:
        async def get_agent(self, agent_id: str) -> Any:
            assert agent_id == "default"
            return SimpleNamespace(driver_manager=_FakeDriverManager())

    fake_manager = _FakeManager()
    wakes: list[tuple[Any, Any, str]] = []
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

    token = host_tools.register(
        HostToolContext(
            agent_id="default",
            session_id="whatsapp:group:123@g.us",
            user_id="+85200000001",
            channel="whatsapp",
            channel_meta={"chat_jid": "123@g.us", "is_group": True},
        ),
    )
    req = SimpleNamespace(
        headers={host_tools.TOKEN_HEADER: token},
        app=SimpleNamespace(state=SimpleNamespace(multi_agent_manager=fake_manager)),
    )

    listed = await harnesses_router.get_host_mcp_tools("ask_gemini", req)
    assert [tool["name"] for tool in listed["tools"]] == ["ask_gemini"]
    async_schema = listed["tools"][0]["inputSchema"]["properties"]["async"]
    assert "x-qwenpaw-background" not in async_schema

    res = await harnesses_router.post_host_mcp_tool_call(
        "ask_gemini",
        harnesses_router.HostToolCall(
            name="ask_gemini",
            arguments={"question": "Audit E0023"},
        ),
        req,
    )
    assert res["is_error"] is False
    task_match = re.search(r"\[TASK_ID:\s*(task-[a-f0-9]+)\]", res["text"])
    sess_match = re.search(r"\[SESSION:\s*(gem_[a-f0-9]+)\]", res["text"])
    assert task_match is not None
    assert sess_match is not None
    assert wakes == []

    gate.set()
    task_id = task_match.group(1)
    for _ in range(50):
        state = await console_router.get_console_chat_task(task_id)
        if state["status"] == "finished":
            break
        await asyncio.sleep(0.01)

    assert len(wakes) == 1
    mgr, target, notice = wakes[0]
    assert mgr is fake_manager
    assert target.agent_id == "default"
    assert target.session_id == "whatsapp:group:123@g.us"
    assert target.channel == "whatsapp"
    assert target.user_id == "+85200000001"
    assert target.channel_meta == {"chat_jid": "123@g.us", "is_group": True}
    assert f"[session_id: {sess_match.group(1)}]" in notice
    assert "Done" in notice


async def test_bridge_process_supports_custom_server_name() -> None:
    """Host-bridged MCP servers reuse host_tools_bridge under their own name."""
    _HostToolsHandler.seen = []
    server = HTTPServer(("127.0.0.1", 0), _HostToolsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/host-tools/mcp/ask_gemini"
    script = Path(host_tools_bridge.__file__).resolve()
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-B", str(script)],
        env={
            host_tools_bridge.URL_ENV: url,
            host_tools_bridge.TOKEN_ENV: "mcp-token",
            host_tools_bridge.SERVER_NAME_ENV: "ask_gemini",
        },
    )
    try:
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                listed = await session.list_tools()
    finally:
        server.shutdown()
        server.server_close()

    assert init.serverInfo.name == "ask_gemini"
    assert len(listed.tools) == 2
    assert _HostToolsHandler.seen[0]["path"] == "/host-tools/mcp/ask_gemini"
    assert _HostToolsHandler.seen[0]["token"] == "mcp-token"


# ---------------------------------------------------------------------
# Outbound media delivery (send_file_to_user) for third-party harnesses
# ---------------------------------------------------------------------


def test_send_file_to_user_follows_builtin_switch_and_spec() -> None:
    assert "send_file_to_user" in host_tools.TOOL_NAMES

    disabled = _agent(tools=("list_agents",))
    assert "send_file_to_user" not in host_tools.enabled_tools(disabled, _ALL)

    enabled = _agent(tools=("send_file_to_user",))
    assert "send_file_to_user" in host_tools.enabled_tools(enabled, _ALL)
    specs = {s["name"]: s for s in host_tools.tool_specs(enabled, _ALL)}
    assert "send_file_to_user" in specs
    assert specs["send_file_to_user"]["inputSchema"]["required"] == [
        "file_path",
    ]


async def test_send_file_to_user_dispatches_video_and_other_media_to_channel(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from qwenpaw.agents.tools import send_file as send_file_mod
    from qwenpaw.schemas import ContentType

    _serve(monkeypatch, _agent("default", tools=("send_file_to_user",)))

    # Stage straight into tmp_path so tests never touch real workspace media.
    async def fake_stage(src: str) -> Path:
        staged = tmp_path / "staged" / Path(src).name
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(Path(src).read_bytes())
        return staged

    monkeypatch.setattr(send_file_mod, "stage_outbound_file", fake_stage)

    sent: list[tuple[str, list[Any], dict[str, Any]]] = []

    class FakeChannel:
        def to_handle_from_target(
            self,
            *,
            user_id: str,
            session_id: str,
        ) -> str:
            return f"handle:{user_id}:{session_id}"

        async def send_content_parts(
            self,
            to_handle: str,
            parts: list[Any],
            meta: dict[str, Any],
        ) -> None:
            sent.append((to_handle, list(parts), dict(meta)))

    class FakeChannelManager:
        async def get_channel(self, name: str):
            return FakeChannel() if name == "whatsapp" else None

    class FakeManager:
        async def get_agent(self, agent_id: str):
            assert agent_id == "default"
            return SimpleNamespace(channel_manager=FakeChannelManager())

    ctx = HostToolContext(
        agent_id="default",
        session_id="whatsapp:group:sample@g.us",
        user_id="+85200000000",
        channel="whatsapp",
        channel_meta={"chat_jid": "sample@g.us", "is_group": True},
    )

    samples = [
        ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", ContentType.VIDEO, "video_url"),
        ("pic.png", b"\x89PNG\r\n\x1a\n", ContentType.IMAGE, "image_url"),
        ("voice.mp3", b"ID3\x03\x00", ContentType.AUDIO, "data"),
        ("report.pdf", b"%PDF-1.4\n", ContentType.FILE, "file_url"),
    ]
    for fname, payload, expected_type, attr_name in samples:
        src = tmp_path / fname
        src.write_bytes(payload)
        res = await host_tools.call_tool(
            FakeManager(),
            ctx,
            "send_file_to_user",
            {"file_path": str(src)},
        )
        assert "Sent" in res and fname in res

    assert len(sent) == 4
    for idx, (fname, _payload, expected_type, attr_name) in enumerate(samples):
        to_handle, parts, meta = sent[idx]
        assert to_handle == "handle:+85200000000:whatsapp:group:sample@g.us"
        assert meta["chat_jid"] == "sample@g.us"
        assert meta["session_id"] == "whatsapp:group:sample@g.us"
        assert len(parts) == 1
        assert parts[0].type == expected_type
        url_val = getattr(parts[0], attr_name)
        assert isinstance(url_val, str) and url_val.startswith("file://")
        assert url_val.endswith(fname)


async def test_send_file_to_user_fails_closed_on_missing_file_or_channel(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from qwenpaw.agents.tools import send_file as send_file_mod

    _serve(monkeypatch, _agent("default", tools=("send_file_to_user",)))

    async def fake_stage(src: str) -> Path:
        return Path(src)

    monkeypatch.setattr(send_file_mod, "stage_outbound_file", fake_stage)

    class EmptyChannelManager:
        async def get_channel(self, _name: str):
            return None

    class FakeManager:
        async def get_agent(self, _agent_id: str):
            return SimpleNamespace(channel_manager=EmptyChannelManager())

    ctx = HostToolContext(
        agent_id="default",
        session_id="sess-1",
        user_id="u1",
        channel="whatsapp",
    )

    with pytest.raises(ValueError, match="does not exist"):
        await host_tools.call_tool(
            FakeManager(),
            ctx,
            "send_file_to_user",
            {"file_path": str(tmp_path / "missing.mp4")},
        )

    existing = tmp_path / "real.mp4"
    existing.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    with pytest.raises(ValueError, match="not available"):
        await host_tools.call_tool(
            FakeManager(),
            ctx,
            "send_file_to_user",
            {"file_path": str(existing)},
        )

