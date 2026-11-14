# -*- coding: utf-8 -*-
"""Tests for the Antigravity CLI third-party agent adapter."""

# pylint: disable=protected-access,too-many-lines

from __future__ import annotations

import asyncio
import base64
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from acp import (
    RequestError,
    start_tool_call,
    text_block,
    tool_content,
    tool_diff_content,
    update_agent_message_text,
    update_agent_thought_text,
    update_tool_call,
)
from acp.schema import (
    ModelInfo,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    ResumeSessionResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionModelState,
    SetSessionConfigOptionResponse,
    ToolCallUpdate,
)

from qwenpaw.harnesses.agy import adapter as agy_adapter
from qwenpaw.harnesses.agy.adapter import AgyAdapter, _clean_agy_env
from qwenpaw.harnesses.agy.discovery import resolve_agy_binary_info
from qwenpaw.harnesses.agy.event_mapper import AgyEventMapper
from qwenpaw.harnesses.agy.projection import mcp_servers
from qwenpaw.harnesses.base import HarnessOperationNotSupportedError
from qwenpaw.harnesses.capabilities import (
    HarnessMCPServerDefinition,
    HarnessRuntimeCapabilities,
)
from qwenpaw.harnesses.events import (
    HarnessAttachment,
    HarnessAttachmentKind,
    HarnessEventKind,
)
from qwenpaw.harnesses.registry import (
    adapter_config_key,
    create_adapter,
    get_provider,
)
from qwenpaw.security.tool_guard.approval import ApprovalDecision

_MODELS = {
    "gemini-4-carbon": ["low", "medium", "high"],
    "gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
    "gemini-pro-orchestrator": [],
}
_MODES = ["default", "accept-edits", "auto", "plan"]


def _select(option_id: str, current: str, values: list[str]) -> Any:
    return SessionConfigOptionSelect(
        id=option_id,
        name=option_id,
        type="select",
        current_value=current,
        options=[
            SessionConfigSelectOption(value=value, name=value.title())
            for value in values
        ],
    )


class FakeServer:
    """What one ``agy acp`` process would answer, shared across spawns."""

    def __init__(self) -> None:
        self.logged_in = True
        self.spawned: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sessions: dict[str, dict[str, str]] = {}
        self.known: set[str] = set()
        self.script: list[Any] = [update_agent_message_text("Done")]
        self.stop_reason = "end_turn"
        self.prompt_error: Exception | None = None
        self.hold_prompt: asyncio.Event | None = None
        self.permissions: list[Any] = []
        self.processes: list[Any] = []

    def spawn(self, client: Any, command: str, *args: str, **kwargs: Any):
        """Stand in for ``acp.spawn_agent_process``."""
        server = self

        @asynccontextmanager
        async def running():
            process = type("Process", (), {"returncode": None})()
            server.processes.append(process)
            server.spawned.append(
                {"command": command, "args": args, **kwargs},
            )
            yield FakeConnection(server, client), process
            process.returncode = 0

        return running()

    def config(self, session_id: str) -> list[Any]:
        """The session's config options, as the CLI reports them."""
        state = self.sessions[session_id]
        options = [
            _select("model", state["model"], list(_MODELS)),
        ]
        efforts = _MODELS[state["model"]]
        if efforts:
            options.append(
                _select("thought_level", state["thought_level"], efforts),
            )
        options.append(_select("mode", state["mode"], _MODES))
        return options

    def models(self) -> SessionModelState:
        """Every model and thinking level as one flat id each."""
        ids = [
            f"{model}-{effort}" if effort else model
            for model, efforts in _MODELS.items()
            for effort in (efforts or [""])
        ]
        return SessionModelState(
            current_model_id="gemini-4-carbon-medium",
            available_models=[
                ModelInfo(model_id=model_id, name=model_id) for model_id in ids
            ],
        )


class FakeConnection:
    """The client side connection, backed by a :class:`FakeServer`."""

    def __init__(self, server: FakeServer, client: Any) -> None:
        self.server = server
        self.client = client

    async def initialize(self, **kwargs: Any) -> Any:
        self.server.calls.append(("initialize", kwargs))
        return type(
            "Init",
            (),
            {"protocol_version": kwargs["protocol_version"]},
        )()

    def _open(self, session_id: str) -> None:
        self.server.sessions.setdefault(
            session_id,
            {
                "model": "gemini-4-carbon",
                "thought_level": "medium",
                "mode": "default",
            },
        )

    async def new_session(self, **kwargs: Any) -> NewSessionResponse:
        self.server.calls.append(("new_session", kwargs))
        if not self.server.logged_in:
            raise RequestError(-32000, "Authentication required")
        session_id = f"agy-{len(self.server.known) + 1}"
        self.server.known.add(session_id)
        self._open(session_id)
        return NewSessionResponse(
            session_id=session_id,
            config_options=self.server.config(session_id),
            models=self.server.models(),
            field_meta={
                "antigravity": {"tier": {"name": "Google AI Ultra"}},
            },
        )

    async def resume_session(self, **kwargs: Any) -> ResumeSessionResponse:
        self.server.calls.append(("resume_session", kwargs))
        session_id = kwargs["session_id"]
        if session_id not in self.server.known:
            raise RequestError(-32002, "Resource not found")
        self._open(session_id)
        return ResumeSessionResponse(
            config_options=self.server.config(session_id),
            models=self.server.models(),
        )

    async def close_session(self, **kwargs: Any) -> None:
        self.server.calls.append(("close_session", kwargs))

    async def set_config_option(
        self,
        **kwargs: Any,
    ) -> SetSessionConfigOptionResponse:
        self.server.calls.append(("set_config_option", kwargs))
        session_id = kwargs["session_id"]
        self.server.sessions[session_id][kwargs["config_id"]] = kwargs["value"]
        return SetSessionConfigOptionResponse(
            config_options=self.server.config(session_id),
        )

    async def prompt(self, **kwargs: Any) -> PromptResponse:
        self.server.calls.append(("prompt", kwargs))
        session_id = kwargs["session_id"]
        for item in self.server.script:
            if isinstance(item, tuple):
                options, tool_call = item
                self.server.permissions.append(
                    await self.client.request_permission(
                        options=options,
                        session_id=session_id,
                        tool_call=tool_call,
                    ),
                )
            else:
                await self.client.session_update(session_id, item)
        if self.server.hold_prompt is not None:
            await self.server.hold_prompt.wait()
            return PromptResponse(stop_reason="cancelled")
        if self.server.prompt_error is not None:
            raise self.server.prompt_error
        return PromptResponse(stop_reason=self.server.stop_reason)

    async def cancel(self, **kwargs: Any) -> None:
        self.server.calls.append(("cancel", kwargs))
        if self.server.hold_prompt is not None:
            self.server.hold_prompt.set()


def _executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    path.chmod(path.stat().st_mode | 0o111)
    return path


def _adapter(tmp_path: Path, server: FakeServer) -> AgyAdapter:
    return AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=server.spawn,
    )


async def _turn(
    adapter: AgyAdapter,
    tmp_path: Path,
    settings: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[Any]:
    return [
        event
        async for event in adapter.run_turn(
            session_id=kwargs.pop("session_id", "chat-1"),
            prompt=kwargs.pop("prompt", "Hello"),
            cwd=kwargs.pop("cwd", tmp_path),
            settings=settings or {},
            **kwargs,
        )
    ]


def _calls(server: FakeServer, name: str) -> list[dict[str, Any]]:
    return [kwargs for call, kwargs in server.calls if call == name]


def _options() -> list[PermissionOption]:
    return [
        PermissionOption(option_id="yes", name="Allow", kind="allow_once"),
        PermissionOption(option_id="no", name="Deny", kind="reject_once"),
    ]


# ---------------------------------------------------------------------
# Discovery, projection, registry
# ---------------------------------------------------------------------


def test_configured_binary_is_used_and_a_bad_one_is_not_replaced(
    tmp_path: Path,
) -> None:
    configured = _executable(tmp_path / "custom" / "agy")
    on_path = _executable(tmp_path / "path" / "agy")
    environ = {"PATH": str(on_path.parent)}

    found = resolve_agy_binary_info(str(configured), environ=environ)
    assert found is not None
    assert (found.path, found.source) == (configured.resolve(), "configured")

    # A path that is configured but wrong must not fall back to another
    # install.
    assert (
        resolve_agy_binary_info(
            str(tmp_path / "missing"),
            environ=environ,
        )
        is None
    )


def test_binary_is_found_on_path_then_in_the_installer_location(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    installed = _executable(home / ".local" / "bin" / "agy")

    found = resolve_agy_binary_info(environ={"PATH": ""}, user_home=home)
    assert found is not None
    assert (found.path, found.source) == (installed.resolve(), "local-bin")

    on_path = _executable(tmp_path / "path" / "agy")
    found = resolve_agy_binary_info(
        environ={"PATH": str(on_path.parent)},
        user_home=home,
    )
    assert found is not None
    assert (found.path, found.source) == (on_path.resolve(), "path")

    assert (
        resolve_agy_binary_info(
            environ={"PATH": ""},
            user_home=tmp_path / "nobody",
        )
        is None
    )


def test_mcp_servers_are_projected_by_transport() -> None:
    capabilities = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="local",
                display_name="Local",
                transport="stdio",
                command="node",
                args=["server.js"],
                env={"TOKEN": "secret"},
            ),
            HarnessMCPServerDefinition(
                name="remote",
                display_name="Remote",
                transport="streamable_http",
                url="https://example.test/mcp",
                headers={"Authorization": "Bearer abc"},
            ),
            HarnessMCPServerDefinition(
                name="events",
                display_name="Events",
                transport="sse",
                url="https://example.test/sse",
            ),
            HarnessMCPServerDefinition(
                name="denied",
                display_name="Denied",
                transport="stdio",
                command="node",
                default_policy="deny",
            ),
        ],
    )

    servers = mcp_servers(capabilities)

    assert [server.name for server in servers] == ["local", "remote", "events"]
    assert servers[0].command == "node"
    assert servers[0].args == ["server.js"]
    assert [(item.name, item.value) for item in servers[0].env] == [
        ("TOKEN", "secret"),
    ]
    assert (servers[1].type, servers[1].url) == (
        "http",
        "https://example.test/mcp",
    )
    assert servers[1].headers[0].value == "Bearer abc"
    assert servers[2].type == "sse"


def test_mcp_server_with_its_own_directory_is_started_there(
    tmp_path: Path,
) -> None:
    # ACP cannot say where to start an MCP server, so the command changes
    # directory itself before it becomes the server.
    marker = tmp_path / "ran-in.txt"
    capabilities = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="local",
                display_name="Local",
                transport="stdio",
                command=sys.executable,
                args=[
                    "-c",
                    "import os, sys; "
                    "open(sys.argv[1], 'w').write(os.getcwd())",
                    str(marker),
                ],
                cwd=tmp_path,
            ),
        ],
    )

    (server,) = mcp_servers(capabilities)
    subprocess.run(
        [server.command, *server.args],
        check=True,
        cwd=tmp_path.parent,
        timeout=30,
    )

    assert Path(marker.read_text()) == tmp_path.resolve()


def test_registry_exposes_the_agy_backend(tmp_path: Path) -> None:
    provider = get_provider("agy")
    capabilities = provider.capabilities

    assert provider.name == "Antigravity"
    assert provider.coming_soon is False
    assert capabilities.model_selection is True
    assert capabilities.reasoning_effort is True
    assert capabilities.attachments is True
    assert capabilities.qwenpaw_mcp_projection is True
    assert [preset.id for preset in capabilities.approval_presets] == [
        "ask",
        "accept-edits",
        "plan",
        "auto",
        "full-access",
    ]
    assert capabilities.approval_presets[-1].settings == {
        "permission_mode": "bypassPermissions",
    }

    adapter = create_adapter("agy", tmp_path, {"binary": "/custom/agy"})
    assert isinstance(adapter, AgyAdapter)
    assert adapter._binary == "/custom/agy"
    # A changed binary means a new adapter.
    assert adapter_config_key("agy", {"binary": " /custom/agy "}) == (
        "/custom/agy",
    )


# ---------------------------------------------------------------------
# Event mapping
# ---------------------------------------------------------------------


def test_mapper_streams_text_reasoning_and_a_tool_call() -> None:
    mapper = AgyEventMapper()
    events = []
    for update in (
        update_agent_thought_text("thinking"),
        start_tool_call(
            "call-1",
            "python3 hello.py",
            kind="execute",
            status="in_progress",
            raw_input={"CommandLine": "python3 hello.py"},
        ),
        # An update that only reports progress carries no new output.
        update_tool_call("call-1", status="in_progress"),
        update_tool_call(
            "call-1",
            status="completed",
            content=[tool_content(text_block("42"))],
        ),
        update_agent_message_text("It printed 42."),
    ):
        events.extend(mapper.convert(update))

    assert [event.kind for event in events] == [
        HarnessEventKind.REASONING_DELTA,
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.TEXT_DELTA,
    ]
    started, completed = events[1], events[2]
    assert started.item_id == completed.item_id == "call-1"
    assert started.tool_name == "execute"
    assert started.data["arguments"] == {
        "CommandLine": "python3 hello.py",
        "title": "python3 hello.py",
    }
    assert completed.text == "42"
    assert completed.data == {"is_error": False}
    assert mapper.close() == []


def test_mapper_names_untyped_tools_and_reports_edits_and_failures() -> None:
    mapper = AgyEventMapper()

    # The CLI gives its own tools no kind and titles them "Run <tool>".
    subagent = mapper.convert(
        start_tool_call(
            "call-1",
            "Run invoke_subagent",
            kind="other",
            raw_input={"Role": "Letter Counter"},
        ),
    )
    assert subagent[0].tool_name == "invoke_subagent"
    assert subagent[0].data["arguments"]["Role"] == "Letter Counter"

    mapper.convert(start_tool_call("call-2", "File a.txt", kind="edit"))
    edited = mapper.convert(
        update_tool_call(
            "call-2",
            status="completed",
            content=[tool_diff_content("a.txt", "new\n", "old\n")],
        ),
    )
    assert "-old" in edited[0].text and "+new" in edited[0].text

    # A call first seen when it has already failed still gets its start.
    failed = mapper.convert(
        update_tool_call(
            "call-3",
            title="rm -rf x",
            kind="execute",
            status="failed",
            raw_output="permission denied",
        ),
    )
    assert [event.kind for event in failed] == [
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TOOL_COMPLETED,
    ]
    assert failed[1].text == "permission denied"
    assert failed[1].data == {"is_error": True}

    # Only the call that never finished is closed.
    closed = mapper.close()
    assert [event.item_id for event in closed] == ["call-1"]
    assert closed[0].data == {"is_error": True, "interrupted": True}
    assert mapper.close() == []


def test_mapper_caps_a_long_tool_output() -> None:
    mapper = AgyEventMapper()
    mapper.convert(start_tool_call("call-1", "cat big", kind="execute"))

    events = mapper.convert(
        update_tool_call(
            "call-1",
            status="completed",
            content=[tool_content(text_block("x" * 30_000))],
        ),
    )

    assert len(events[0].text) < 21_000
    assert events[0].text.endswith("(10000 more characters not shown)")


# ---------------------------------------------------------------------
# Status, login and models
# ---------------------------------------------------------------------


async def test_status_reports_a_missing_cli(tmp_path: Path) -> None:
    adapter = AgyAdapter(tmp_path, binary=str(tmp_path / "missing"))

    provider = await adapter.status()

    assert (provider.id, provider.installed) == ("agy", False)
    assert provider.authenticated is False


async def test_status_reports_the_login_and_caches_it(tmp_path: Path) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    provider = await adapter.status()
    again = await adapter.status()

    assert provider.installed is True
    assert provider.authenticated is True
    assert provider.account == {"type": "google", "plan": "Google AI Ultra"}
    assert provider.runtime_source == "configured"
    assert again.authenticated is True
    # One probe session, closed again; the second check opened nothing.
    assert len(_calls(server, "new_session")) == 1
    assert len(_calls(server, "close_session")) == 1
    await adapter.stop()


async def test_status_reports_a_missing_login_without_caching_it(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.logged_in = False
    adapter = _adapter(tmp_path, server)

    provider = await adapter.status()
    assert provider.installed is True
    assert provider.authenticated is False
    assert provider.error is None

    # Logging in is noticed by the next check.
    server.logged_in = True
    assert (await adapter.status()).authenticated is True
    await adapter.stop()


async def test_login_names_the_command_and_logout_is_unsupported(
    tmp_path: Path,
) -> None:
    adapter = _adapter(tmp_path, FakeServer())

    login = await adapter.start_login()
    assert login["type"] == "external"
    assert login["command"].endswith("agy acp --login")

    with pytest.raises(HarnessOperationNotSupportedError, match="/logout"):
        await adapter.logout()


async def test_models_pair_each_model_with_its_thinking_levels(
    tmp_path: Path,
) -> None:
    adapter = _adapter(tmp_path, FakeServer())

    models = {model.id: model for model in await adapter.models()}

    assert list(models) == list(_MODELS)
    carbon = models["gemini-4-carbon"]
    assert carbon.is_default is True
    assert carbon.reasoning_efforts == ["low", "medium", "high"]
    assert carbon.default_reasoning_effort == "medium"
    assert models["gemini-4-hydrogen"].reasoning_efforts[-1] == "xhigh"
    # The Orchestrator has no thinking level to choose.
    orchestrator = models["gemini-pro-orchestrator"]
    assert orchestrator.reasoning_efforts == []
    assert orchestrator.default_reasoning_effort is None
    await adapter.stop()


# ---------------------------------------------------------------------
# Turns
# ---------------------------------------------------------------------


async def test_turn_streams_events_and_starts_the_server_in_the_cwd(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [
        update_agent_thought_text("thinking"),
        start_tool_call("call-1", "ls", kind="execute"),
        update_tool_call(
            "call-1",
            status="completed",
            content=[tool_content(text_block("a.txt"))],
        ),
        update_agent_message_text("Done"),
    ]
    adapter = _adapter(tmp_path, server)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    events = await _turn(adapter, tmp_path, cwd=workspace)

    assert [event.kind for event in events] == [
        HarnessEventKind.REASONING_DELTA,
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    # The CLI resolves relative paths against its own working directory.
    spawned = server.spawned[0]
    assert spawned["args"] == ("acp",)
    assert spawned["cwd"] == str(workspace.resolve())
    assert spawned["transport_kwargs"]["stderr"] == asyncio.subprocess.DEVNULL
    opened = _calls(server, "new_session")[0]
    assert opened["cwd"] == str(workspace.resolve())
    # The CLI is told not to end a turn while its background work runs.
    rules = opened["antigravity"]["systemPrompt"]["append"]
    assert "still running in the background" in rules
    prompt = _calls(server, "prompt")[0]
    assert prompt["session_id"] == "agy-1"
    assert [block.text for block in prompt["prompt"]] == ["Hello"]
    await adapter.stop()


async def test_session_prompt_carries_the_workspace_memory_files(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "PROFILE.md").write_text("Owner likes tea.", "utf-8")
    (workspace / "MEMORY.md").write_text("x" * 13_000, "utf-8")

    await _turn(adapter, tmp_path, cwd=workspace)

    opened = _calls(server, "new_session")[0]
    rules = opened["antigravity"]["systemPrompt"]["append"]
    assert "<PROFILE.md>\nOwner likes tea.\n</PROFILE.md>" in rules
    # A long file is cut, and says so.
    assert "x" * 12_000 in rules and "x" * 12_001 not in rules
    assert "MEMORY.md is longer; read the file for the rest" in rules
    await adapter.stop()


async def test_session_prompt_without_memory_files_has_only_the_host_rules(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path)

    rules = _calls(server, "new_session")[0]["antigravity"]["systemPrompt"][
        "append"
    ]
    assert "still running in the background" in rules
    assert "long-term memory" not in rules
    await adapter.stop()


async def test_turn_applies_model_effort_and_mode_once(tmp_path: Path) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    settings = {
        "model": "gemini-4-hydrogen",
        "reasoning_effort": "xhigh",
        "permission_mode": "auto",
    }

    await _turn(adapter, tmp_path, settings)
    await _turn(adapter, tmp_path, settings)

    # The model first: xhigh only exists once Hydrogen is selected.
    assert [
        (call["config_id"], call["value"])
        for call in _calls(server, "set_config_option")
    ] == [
        ("model", "gemini-4-hydrogen"),
        ("thought_level", "xhigh"),
        ("mode", "auto"),
    ]
    assert len(_calls(server, "new_session")) == 1
    assert len(_calls(server, "prompt")) == 2
    await adapter.stop()


async def test_full_model_id_selects_model_and_thinking_level(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, {"model": "gemini-4-hydrogen-high"})

    assert server.sessions["agy-1"]["model"] == "gemini-4-hydrogen"
    assert server.sessions["agy-1"]["thought_level"] == "high"
    await adapter.stop()


async def test_a_thinking_level_the_model_lacks_is_left_alone(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    events = await _turn(
        adapter,
        tmp_path,
        {"model": "gemini-pro-orchestrator", "reasoning_effort": "high"},
    )

    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert [
        call["config_id"] for call in _calls(server, "set_config_option")
    ] == ["model"]
    await adapter.stop()


async def test_unknown_model_is_reported_with_the_available_ones(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    with pytest.raises(RuntimeError, match="gemini-4-carbon"):
        await _turn(adapter, tmp_path, {"model": "no-such-model"})

    assert _calls(server, "prompt") == []
    await adapter.stop()


async def test_bypass_preset_runs_in_default_mode(tmp_path: Path) -> None:
    server = FakeServer()
    server.sessions["agy-1"] = {
        "model": "gemini-4-carbon",
        "thought_level": "medium",
        "mode": "auto",
    }
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, {"permission_mode": "bypassPermissions"})

    assert server.sessions["agy-1"]["mode"] == "default"
    await adapter.stop()


async def test_session_is_resumed_by_a_new_adapter(tmp_path: Path) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path)
    await adapter.stop()

    resumed = _adapter(tmp_path, server)
    assert resumed._sessions == {"chat-1": "agy-1"}
    await _turn(resumed, tmp_path)

    assert len(_calls(server, "new_session")) == 1
    resumed_call = _calls(server, "resume_session")[0]
    assert resumed_call["session_id"] == "agy-1"
    assert "antigravity" in resumed_call
    assert _calls(server, "prompt")[-1]["session_id"] == "agy-1"
    await resumed.stop()


async def test_a_conversation_that_cannot_be_resumed_starts_anew(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path)
    await adapter.stop()
    server.known.clear()

    replacement = _adapter(tmp_path, server)
    events = await _turn(replacement, tmp_path)

    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert len(_calls(server, "new_session")) == 2
    assert replacement._sessions == {"chat-1": "agy-1"}
    await replacement.stop()


async def test_changed_mcp_servers_reopen_the_same_conversation(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path)
    capabilities = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="local",
                display_name="Local",
                transport="stdio",
                command="node",
            ),
        ],
    )

    await _turn(adapter, tmp_path, {"_runtime_capabilities": capabilities})

    assert _calls(server, "close_session")[0]["session_id"] == "agy-1"
    resumed = _calls(server, "resume_session")[0]
    assert resumed["session_id"] == "agy-1"
    assert [item.name for item in resumed["mcp_servers"]] == ["local"]
    await adapter.stop()


async def test_a_server_that_exited_is_started_again(tmp_path: Path) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path)
    server.processes[0].returncode = 1

    events = await _turn(adapter, tmp_path)

    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert len(server.spawned) == 2
    assert _calls(server, "resume_session")[0]["session_id"] == "agy-1"
    await adapter.stop()


async def test_turn_sends_images_inline_and_files_by_path(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    image = tmp_path / "shot.png"
    image.write_bytes(b"png-bytes")
    note = tmp_path / "note.txt"
    note.write_text("hi", encoding="utf-8")

    await _turn(
        adapter,
        tmp_path,
        prompt="Look",
        attachments=[
            HarnessAttachment(
                kind=HarnessAttachmentKind.IMAGE,
                path=image,
                name="shot.png",
            ),
            HarnessAttachment(
                kind=HarnessAttachmentKind.FILE,
                path=note,
                name="note.txt",
            ),
        ],
    )

    text, picture, link = _calls(server, "prompt")[0]["prompt"]
    assert text.text == f"Attached files:\n- {note.resolve()}\n\nLook"
    assert picture.mime_type == "image/png"
    assert base64.b64decode(picture.data) == b"png-bytes"
    assert (link.name, link.uri) == ("note.txt", note.resolve().as_uri())
    await adapter.stop()


async def test_turn_accepts_an_attachment_without_text(tmp_path: Path) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    image = tmp_path / "shot.jpg"
    image.write_bytes(b"jpg")

    await _turn(
        adapter,
        tmp_path,
        prompt="",
        attachments=[
            HarnessAttachment(
                kind=HarnessAttachmentKind.IMAGE,
                path=image,
                name="shot.jpg",
            ),
        ],
    )

    (picture,) = _calls(server, "prompt")[0]["prompt"]
    assert picture.mime_type == "image/jpeg"
    await adapter.stop()


@pytest.mark.parametrize(
    ("stop_reason", "kinds"),
    [
        ("cancelled", [HarnessEventKind.CANCELLED]),
        ("refusal", [HarnessEventKind.ERROR]),
        (
            "max_tokens",
            [HarnessEventKind.TEXT_DELTA, HarnessEventKind.COMPLETED],
        ),
    ],
)
async def test_turn_reports_how_it_stopped(
    tmp_path: Path,
    stop_reason: str,
    kinds: list[HarnessEventKind],
) -> None:
    server = FakeServer()
    server.script = []
    server.stop_reason = stop_reason
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert [event.kind for event in events] == kinds
    await adapter.stop()


async def test_a_failed_turn_reports_the_cli_error_and_closes_its_tools(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [start_tool_call("call-1", "ls", kind="execute")]
    server.prompt_error = RequestError(
        -32603,
        "Internal error",
        {"details": "quota exhausted"},
    )
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert [event.kind for event in events] == [
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.ERROR,
    ]
    assert events[1].data["interrupted"] is True
    assert events[2].text == "Internal error: quota exhausted"
    await adapter.stop()


async def test_a_turn_without_a_login_says_how_to_log_in(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.logged_in = False
    adapter = _adapter(tmp_path, server)

    with pytest.raises(RuntimeError, match="agy acp --login"):
        await _turn(adapter, tmp_path)
    await adapter.stop()


async def test_closing_a_running_turn_cancels_it_on_the_server(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.hold_prompt = asyncio.Event()
    server.script = [update_agent_message_text("working")]
    adapter = _adapter(tmp_path, server)
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Long task",
        cwd=tmp_path,
        settings={},
    )

    first = await anext(stream)
    assert first.text == "working"
    await stream.aclose()

    assert _calls(server, "cancel") == [{"session_id": "agy-1"}]
    # The session takes the next turn.
    server.hold_prompt = None
    events = await _turn(adapter, tmp_path)
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


async def test_reset_forgets_the_conversation(tmp_path: Path) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path)

    await adapter.reset_session("chat-1")
    assert adapter._sessions == {}
    assert _calls(server, "close_session")[0]["session_id"] == "agy-1"

    await _turn(adapter, tmp_path)
    assert adapter._sessions == {"chat-1": "agy-2"}
    assert _calls(server, "resume_session") == []
    await adapter.stop()


# ---------------------------------------------------------------------
# Permission requests
# ---------------------------------------------------------------------


def _permission(call_id: str = "call-1") -> tuple[Any, Any]:
    # The request names the call only by id; its title and arguments came
    # with the call's start.
    return (_options(), ToolCallUpdate(tool_call_id=call_id))


def _approval_service(decision: ApprovalDecision) -> AsyncMock:
    service = AsyncMock()
    service.create_pending_summary.return_value = type(
        "Pending",
        (),
        {"request_id": "request-1", "timeout_seconds": 30},
    )()
    service.wait_for_approval.return_value = decision
    return service


async def test_bypass_preset_allows_without_asking(tmp_path: Path) -> None:
    server = FakeServer()
    server.script = [_permission()]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.APPROVED)

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await _turn(
            adapter,
            tmp_path,
            {"permission_mode": "bypassPermissions"},
        )

    assert server.permissions[0].outcome.option_id == "yes"
    service.create_pending_summary.assert_not_called()
    await adapter.stop()


async def test_permission_request_goes_to_the_qwenpaw_approval_service(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [
        start_tool_call(
            "call-1",
            "rm -rf build",
            kind="execute",
            raw_input={"CommandLine": "rm -rf build"},
        ),
        _permission(),
    ]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.APPROVED)

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await _turn(
            adapter,
            tmp_path,
            {
                "_request_context": {
                    "agent_id": "agent-1",
                    "user_id": "user-1",
                    "channel": "whatsapp",
                },
            },
        )

    assert server.permissions[0].outcome.option_id == "yes"
    request = service.create_pending_summary.call_args.kwargs
    assert request["session_id"] == "chat-1"
    assert request["agent_id"] == "agent-1"
    assert request["user_id"] == "user-1"
    assert request["channel"] == "whatsapp"
    summary = request["summary"]
    assert summary.source_type == "agy"
    assert summary.name == "rm -rf build"
    assert summary.severity == "high"
    assert summary.result_summary == "rm -rf build"
    assert summary.payload["provider_item_id"] == "call-1"
    await adapter.stop()


async def test_a_rejected_request_selects_the_reject_option(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [_permission()]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.DENIED)

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        events = await _turn(adapter, tmp_path)

    # "cancelled" would end the turn; the reject option lets it go on.
    outcome = server.permissions[0].outcome
    assert (outcome.outcome, outcome.option_id) == ("selected", "no")
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


async def test_cancelling_a_turn_answers_the_request_it_was_waiting_on(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [update_agent_message_text("asking"), _permission()]
    server.hold_prompt = asyncio.Event()
    adapter = _adapter(tmp_path, server)
    asked = asyncio.Event()
    service = _approval_service(ApprovalDecision.APPROVED)

    async def wait_for_approval(*_args: Any) -> ApprovalDecision:
        asked.set()
        await asyncio.Event().wait()
        return ApprovalDecision.APPROVED

    service.wait_for_approval.side_effect = wait_for_approval
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Risky",
        cwd=tmp_path,
        settings={},
    )

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await anext(stream)
        await asked.wait()
        await stream.aclose()

    assert server.permissions[0].outcome.outcome == "cancelled"
    assert _calls(server, "cancel") == [{"session_id": "agy-1"}]
    await adapter.stop()


# ---------------------------------------------------------------------
# Regressions: capabilities, env isolation, models, recovery
# ---------------------------------------------------------------------


def test_clean_agy_env_strips_parent_ipc_vars_and_keeps_app_data_dir() -> None:
    cleaned = _clean_agy_env(
        {
            "PATH": "/usr/bin",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:41234",
            "ANTIGRAVITY_CSRF_TOKEN": "secret",
            "ANTIGRAVITY_AGENT": "1",
            "ANTIGRAVITY_APP_DATA_DIR": "/home/user/.gemini/antigravity-cli",
        },
    )

    assert cleaned == {
        "PATH": "/usr/bin",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
        "ANTIGRAVITY_APP_DATA_DIR": "/home/user/.gemini/antigravity-cli",
    }


async def test_missing_or_unlogged_cli_degrades_gracefully_for_models(
    tmp_path: Path,
) -> None:
    missing = AgyAdapter(tmp_path, binary=str(tmp_path / "missing"))
    assert missing.capability_unavailable_message is not None
    status = await missing.status()
    assert status.installed is False
    assert status.error == missing.capability_unavailable_message
    assert await missing.models() == []

    server = FakeServer()
    server.logged_in = False
    unlogged = _adapter(tmp_path, server)
    assert unlogged.capability_unavailable_message is None
    assert await unlogged.models() == []
    await unlogged.stop()


async def test_probe_only_server_stops_after_caching_account(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    provider = await adapter.status()

    assert provider.authenticated is True
    assert adapter._servers == {}
    assert server.processes[0].returncode == 0
    await adapter.stop()


async def test_session_filters_unsupported_http_and_sse_mcp_transports(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    capabilities = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="local",
                display_name="Local",
                transport="stdio",
                command="node",
            ),
            HarnessMCPServerDefinition(
                name="remote",
                display_name="Remote",
                transport="streamable_http",
                url="https://example.test/mcp",
            ),
            HarnessMCPServerDefinition(
                name="events",
                display_name="Events",
                transport="sse",
                url="https://example.test/sse",
            ),
        ],
    )

    await _turn(adapter, tmp_path, {"_runtime_capabilities": capabilities})

    opened = _calls(server, "new_session")[0]
    assert [item.name for item in opened["mcp_servers"]] == ["local"]
    await adapter.stop()


async def test_max_reasoning_effort_is_supported_in_catalog_and_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        _MODELS,
        "gemini-4-hydrogen",
        ["low", "medium", "high", "xhigh", "max"],
    )
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    models = {model.id: model for model in await adapter.models()}
    assert models["gemini-4-hydrogen"].reasoning_efforts[-1] == "max"

    await _turn(adapter, tmp_path, {"model": "gemini-4-hydrogen-max"})
    assert server.sessions["agy-2"]["model"] == "gemini-4-hydrogen"
    assert server.sessions["agy-2"]["thought_level"] == "max"
    await adapter.stop()


async def test_dead_connection_or_cancel_timeout_resets_server_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path)

    # Simulate an abrupt connection loss mid-turn while returncode is None.
    server.prompt_error = ConnectionError("Connection closed")
    events = await _turn(adapter, tmp_path)
    assert events[-1].kind == HarnessEventKind.ERROR
    assert "Connection closed" in events[-1].text
    assert adapter._servers == {}
    assert adapter._live == {}

    # Next turn spawns a fresh server and resumes the conversation.
    server.prompt_error = None
    resumed_events = await _turn(adapter, tmp_path)
    assert resumed_events[-1].kind == HarnessEventKind.COMPLETED
    assert len(server.spawned) == 2

    # Simulate a cancel that never completes within the grace period.
    monkeypatch.setattr(
        "qwenpaw.harnesses.agy.adapter._CANCEL_GRACE_SECONDS",
        0.01,
    )
    never = asyncio.Event()
    server.hold_prompt = never
    server.script = [update_agent_message_text("stuck")]
    original_cancel = FakeConnection.cancel

    async def ignore_cancel(self_conn: FakeConnection, **kw: Any) -> None:
        self_conn.server.calls.append(("cancel", kw))

    monkeypatch.setattr(FakeConnection, "cancel", ignore_cancel)
    try:
        stream = adapter.run_turn(
            session_id="chat-1",
            prompt="Wedged",
            cwd=tmp_path,
            settings={},
        )
        assert (await anext(stream)).text == "stuck"
        await stream.aclose()
    finally:
        monkeypatch.setattr(FakeConnection, "cancel", original_cancel)

    assert adapter._servers == {}
    assert adapter._live == {}
    await adapter.stop()


# ---------------------------------------------------------------------
# Persona, and failures that must be reported or contained
# ---------------------------------------------------------------------


async def test_session_prompt_carries_the_agents_persona(
    tmp_path: Path,
) -> None:
    # QwenPaw's own runtime builds its prompt from AGENTS.md, SOUL.md and
    # PROFILE.md; the CLI only loads the first by itself.
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "SOUL.md").write_text("You are Siu Hing.", "utf-8")
    (workspace / "PROFILE.md").write_text("Owner likes tea.", "utf-8")

    await _turn(adapter, tmp_path, cwd=workspace)

    rules = _calls(server, "new_session")[0]["antigravity"]["systemPrompt"][
        "append"
    ]
    assert "<SOUL.md>\nYou are Siu Hing.\n</SOUL.md>" in rules
    assert rules.index("<SOUL.md>") < rules.index("<PROFILE.md>")
    assert "stay in that character" in rules
    await adapter.stop()


async def test_a_permission_mode_the_session_lacks_stops_the_turn(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # Going on would leave the session in the mode it was in, which may
    # approve more than the one that was asked for.
    monkeypatch.setattr(sys.modules[__name__], "_MODES", ["default", "auto"])
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(adapter, tmp_path, {"permission_mode": "auto"})

    with pytest.raises(RuntimeError, match="permission mode 'plan'"):
        await _turn(adapter, tmp_path, {"permission_mode": "plan"})

    assert len(_calls(server, "prompt")) == 1
    await adapter.stop()


async def test_a_conversation_that_opens_too_slowly_fails_with_a_reason(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # asyncio's own timeout error has no message; a turn that fails with an
    # empty one is reported as completed.
    async def never(*_args: Any, **_kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(FakeConnection, "new_session", never)
    monkeypatch.setattr(agy_adapter, "_CONNECT_TIMEOUT_SECONDS", 0.05)
    adapter = _adapter(tmp_path, FakeServer())

    with pytest.raises(RuntimeError, match="did not open the conversation"):
        await _turn(adapter, tmp_path)
    await adapter.stop()


async def test_a_probe_that_cannot_start_the_cli_is_not_repeated_at_once(
    tmp_path: Path,
) -> None:
    # The settings page asks for the status every two seconds, and every
    # attempt would start a process.
    attempts = 0

    def failing_spawn(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        raise OSError("exec format error")

    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=failing_spawn,
    )

    first = await adapter.status()
    second = await adapter.status()

    assert first.error == second.error == "exec format error"
    assert first.authenticated is False
    assert attempts == 1


async def test_an_approval_that_cannot_be_asked_is_a_refusal(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [_permission()]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.APPROVED)
    service.create_pending_summary.side_effect = RuntimeError("no inbox")

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        events = await _turn(adapter, tmp_path)

    outcome = server.permissions[0].outcome
    assert (outcome.outcome, outcome.option_id) == ("selected", "no")
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


async def test_an_unconfirmed_cancel_spares_other_running_conversations(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # One process serves every conversation of the agent: resetting it for
    # one stuck turn would end the others mid-turn.
    async def ignored(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(FakeConnection, "cancel", ignored)
    monkeypatch.setattr(agy_adapter, "_CANCEL_GRACE_SECONDS", 0.05)
    server = FakeServer()
    server.hold_prompt = asyncio.Event()
    server.script = [update_agent_message_text("working")]
    adapter = _adapter(tmp_path, server)

    def stream(session_id: str) -> Any:
        return adapter.run_turn(
            session_id=session_id,
            prompt="Long task",
            cwd=tmp_path,
            settings={},
        )

    stuck, other = stream("chat-1"), stream("chat-2")
    await anext(stuck)
    await anext(other)
    await stuck.aclose()

    assert set(adapter._live) == {"chat-2"}
    assert server.processes[0].returncode is None
    server.hold_prompt.set()
    rest = [event async for event in other]
    assert [event.kind for event in rest] == [HarnessEventKind.CANCELLED]
    assert len(server.spawned) == 1
    await adapter.stop()


async def test_a_turn_that_waited_runs_on_the_session_that_replaced_its_own(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    held = asyncio.Event()
    server.hold_prompt = held
    server.script = [update_agent_message_text("working")]
    adapter = _adapter(tmp_path, server)
    first = adapter.run_turn(
        session_id="chat-1",
        prompt="Long task",
        cwd=tmp_path,
        settings={},
    )
    await anext(first)
    session = adapter._live["chat-1"]
    # The second turn finds the session and waits for its lock.
    second = asyncio.create_task(_turn(adapter, tmp_path))
    await asyncio.sleep(0.01)

    # Meanwhile the session's server is stopped and the first turn ends.
    async with adapter._session_lock:
        await adapter._disconnect(session.server)
    server.hold_prompt = None
    held.set()
    _ = [event async for event in first]

    events = await second
    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert adapter._live["chat-1"] is not session
    assert _calls(server, "resume_session")[-1]["session_id"] == "agy-1"
    await adapter.stop()


async def test_full_access_runs_on_a_server_that_asks_nothing(
    tmp_path: Path,
) -> None:
    # A subagent's permission request never reaches an ACP client, so
    # under full access the CLI itself has to be the one that approves.
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, {"permission_mode": "bypassPermissions"})

    assert server.spawned[0]["args"] == (
        "acp",
        "--dangerously-skip-permissions",
    )
    await adapter.stop()


async def test_changing_the_preset_moves_the_conversation_between_servers(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, {"permission_mode": "default"})
    await _turn(adapter, tmp_path, {"permission_mode": "bypassPermissions"})
    await _turn(adapter, tmp_path, {"permission_mode": "default"})

    # One server of each kind, and the same conversation on both.
    assert [spawned["args"] for spawned in server.spawned] == [
        ("acp",),
        ("acp", "--dangerously-skip-permissions"),
    ]
    assert len(_calls(server, "new_session")) == 1
    assert [
        call["session_id"] for call in _calls(server, "resume_session")
    ] == ["agy-1", "agy-1"]
    assert adapter._sessions == {"chat-1": "agy-1"}
    await adapter.stop()


async def test_permission_request_routes_to_caller_root_session_and_agent(
    tmp_path: Path,
) -> None:
    from qwenpaw.app.channels.console.channel import ConsoleChannel
    from qwenpaw.app.routers.console import _extract_session_and_payload

    native = _extract_session_and_payload(
        {
            "session_id": "child-chat",
            "user_id": "user-1",
            "channel": "console",
            "root_session_id": "caller-root-chat",
            "request_context": {"root_agent_id": "caller-agent"},
            "input": [{"role": "user", "content": "run command"}],
        },
    )
    channel = ConsoleChannel(
        process=AsyncMock(),
        enabled=True,
        bot_prefix="",
    )
    agent_req = channel.build_agent_request_from_native(native)
    assert getattr(agent_req, "root_session_id", None) == "caller-root-chat"
    assert agent_req.request_context == {"root_agent_id": "caller-agent"}

    server = FakeServer()
    server.script = [_permission()]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.APPROVED)

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await _turn(
            adapter,
            tmp_path,
            {
                "_request_context": {
                    "agent_id": "agy-worker",
                    "root_agent_id": "caller-agent",
                    "root_session_id": "caller-root-chat",
                    "user_id": "user-1",
                    "channel": "console",
                },
            },
        )

    kwargs = service.create_pending_summary.call_args.kwargs
    assert kwargs["session_id"] == "chat-1"
    assert kwargs["root_session_id"] == "caller-root-chat"
    assert kwargs["owner_agent_id"] == "caller-agent"
    assert kwargs["agent_id"] == "agy-worker"
    await adapter.stop()


async def test_clearing_model_and_effort_restores_session_defaults(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(
        adapter,
        tmp_path,
        {"model": "gemini-4-hydrogen", "reasoning_effort": "high"},
    )
    assert server.sessions["agy-1"]["model"] == "gemini-4-hydrogen"
    assert server.sessions["agy-1"]["thought_level"] == "high"

    # Clearing effort first restores the active model's default effort.
    await _turn(
        adapter,
        tmp_path,
        {"model": "gemini-4-hydrogen", "reasoning_effort": None},
    )
    assert server.sessions["agy-1"]["model"] == "gemini-4-hydrogen"
    assert server.sessions["agy-1"]["thought_level"] == "medium"

    # Clearing model restores the session's initial default model and effort.
    await _turn(
        adapter,
        tmp_path,
        {"model": None, "reasoning_effort": None},
    )
    assert server.sessions["agy-1"]["model"] == "gemini-4-carbon"
    assert server.sessions["agy-1"]["thought_level"] == "medium"
    await adapter.stop()


async def test_runtime_and_adapter_handle_file_url_and_inline_data_images(
    tmp_path: Path,
) -> None:
    from qwenpaw.harnesses.runtime import HarnessRuntime
    from qwenpaw.schemas import ContentType

    image = tmp_path / "screen shot.png"
    image.write_bytes(b"file-url-png")
    doc = tmp_path / "spec.md"
    doc.write_text("# Spec", encoding="utf-8")
    inline_b64 = base64.b64encode(b"inline-bytes").decode("ascii")

    content_items = [
        type("Text", (), {"type": ContentType.TEXT, "text": "Inspect"})(),
        type(
            "Img1",
            (),
            {"type": ContentType.IMAGE, "image_url": image.as_uri()},
        )(),
        type(
            "Img2",
            (),
            {
                "type": ContentType.IMAGE,
                "image_url": f"data:image/webp;base64,{inline_b64}",
            },
        )(),
        type(
            "File1",
            (),
            {
                "type": ContentType.FILE,
                "file_url": doc.as_uri(),
                "file_name": "design-spec.md",
            },
        )(),
    ]
    req = type(
        "Req",
        (),
        {"input": [type("Msg", (), {"content": content_items})()]},
    )()
    prompt, attachments = HarnessRuntime._content_from_request(req)
    assert prompt == "Inspect"
    assert len(attachments) == 3
    assert attachments[0].path == image
    assert attachments[2].name == "design-spec.md"

    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(
        adapter,
        tmp_path,
        prompt=prompt,
        attachments=attachments,
    )
    text, pic1, pic2, link = _calls(server, "prompt")[0]["prompt"]
    assert str(doc.resolve()) in text.text
    assert base64.b64decode(pic1.data) == b"file-url-png"
    assert (pic2.mime_type, base64.b64decode(pic2.data)) == (
        "image/webp",
        b"inline-bytes",
    )
    assert (link.name, link.uri) == ("design-spec.md", doc.resolve().as_uri())
    await adapter.stop()


async def test_start_login_clears_probe_error_and_unlogged_probe_stops_daemon(
    tmp_path: Path,
) -> None:
    attempts = 0

    def flaky_spawn(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporary failure")
        return server.spawn(*args, **kwargs)

    server = FakeServer()
    server.logged_in = False
    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=flaky_spawn,
    )

    first = await adapter.status()
    assert first.error == "temporary failure"
    assert attempts == 1

    await adapter.start_login()
    unlogged = await adapter.status()
    assert unlogged.error is None
    assert unlogged.authenticated is False
    assert attempts == 2
    assert adapter._servers == {}
    assert server.processes[0].returncode == 0

    # Once credentials exist on disk, the next status check starts a fresh
    # server and sees the login immediately.
    server.logged_in = True
    logged = await adapter.status()
    assert logged.authenticated is True
    assert len(server.processes) == 2
    await adapter.stop()


async def test_reset_session_cancels_running_turn_and_pending_approval(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [update_agent_message_text("asking"), _permission()]
    server.hold_prompt = asyncio.Event()
    adapter = _adapter(tmp_path, server)
    asked = asyncio.Event()
    service = _approval_service(ApprovalDecision.APPROVED)

    async def wait_for_approval(*_args: Any) -> ApprovalDecision:
        asked.set()
        await asyncio.Event().wait()
        return ApprovalDecision.APPROVED

    service.wait_for_approval.side_effect = wait_for_approval
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Risky",
        cwd=tmp_path,
        settings={},
    )

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await anext(stream)
        await asked.wait()
        await adapter.reset_session("chat-1")
        rest = [event async for event in stream]

    assert server.permissions[0].outcome.outcome == "cancelled"
    assert _calls(server, "cancel")[0] == {"session_id": "agy-1"}
    assert _calls(server, "close_session")[0] == {"session_id": "agy-1"}
    assert rest[-1].kind == HarnessEventKind.CANCELLED
    await adapter.stop()


# ---------------------------------------------------------------------
# QwenPaw's own tools
# ---------------------------------------------------------------------


def _offer_host_tools(monkeypatch, names: tuple[str, ...]) -> None:
    from types import SimpleNamespace

    from qwenpaw.harnesses import host_tools

    async def load_agent(_agent_id: str):
        return SimpleNamespace(id="main"), frozenset({"main", "advisor"})

    monkeypatch.setattr(host_tools, "load_agent", load_agent)
    monkeypatch.setattr(
        host_tools,
        "enabled_tools",
        lambda _config, _ids=frozenset(): list(names),
    )
    monkeypatch.setattr(
        host_tools,
        "bridge_url",
        lambda: "http://127.0.0.1:8088/api/harnesses/host-tools",
    )


_MAIN_CONTEXT = {
    "_request_context": {
        "agent_id": "main",
        "user_id": "+100",
        "channel": "whatsapp",
        "channel_meta": {"chat_jid": "1@g.us", "is_group": True},
    },
}


async def test_session_is_given_qwenpaws_own_tools(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from qwenpaw.harnesses import host_tools, host_tools_bridge

    _offer_host_tools(monkeypatch, ("chat_with_agent", "consult_advisor"))
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), prompt="Fix the build")

    (bridge,) = _calls(server, "new_session")[0]["mcp_servers"]
    assert bridge.name == "qwenpaw"
    assert bridge.command == sys.executable
    # Run by path in isolated mode: it must start without QwenPaw.
    assert bridge.args[:2] == ["-I", "-B"]
    assert Path(bridge.args[2]) == Path(host_tools_bridge.__file__).resolve()
    env = {item.name: item.value for item in bridge.env}
    assert env[host_tools_bridge.URL_ENV].endswith("/harnesses/host-tools")
    # The token is all the bridge has; who it speaks for is kept here.
    context = host_tools.context_for(env[host_tools_bridge.TOKEN_ENV])
    assert context is not None
    assert (context.agent_id, context.session_id) == ("main", "chat-1")
    assert (context.user_id, context.channel) == ("+100", "whatsapp")
    assert context.channel_meta == {"chat_jid": "1@g.us", "is_group": True}
    assert context.task == "Fix the build"

    await adapter.stop()
    assert host_tools.context_for(env[host_tools_bridge.TOKEN_ENV]) is None


async def test_agent_without_host_tools_gets_no_bridge(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _offer_host_tools(monkeypatch, ())
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT))

    assert _calls(server, "new_session")[0]["mcp_servers"] == []
    await adapter.stop()


async def test_qwenpaws_own_tools_are_not_asked_about(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # An agent on QwenPaw's runtime uses them without approval; the CLI
    # asks for every MCP tool.
    _offer_host_tools(monkeypatch, ("consult_advisor",))
    server = FakeServer()
    server.script = [
        start_tool_call(
            "call-1",
            "Run mcp_qwenpaw_consult_advisor",
            kind="other",
        ),
        _permission("call-1"),
        start_tool_call("call-2", "Run mcp_other_post", kind="other"),
        _permission("call-2"),
        # With two sessions the CLI puts a hash after the server name.
        start_tool_call(
            "call-3",
            "Run mcp_qwenpaw_4c9ce015_list_agents",
            kind="other",
        ),
        _permission("call-3"),
        # Another server whose name merely starts the same way.
        start_tool_call("call-4", "Run mcp_qwenpaw_x_post", kind="other"),
        _permission("call-4"),
    ]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.DENIED)

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT))

    assert [answer.outcome.option_id for answer in server.permissions] == [
        "yes",
        "no",
        "yes",
        "no",
    ]
    assert service.create_pending_summary.await_count == 2
    await adapter.stop()
