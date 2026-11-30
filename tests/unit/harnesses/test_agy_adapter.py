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
    update_user_message_text,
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
from qwenpaw.harnesses.steer import SteerInbox, SteerMessage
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
        # One script per prompt, used before ``script``.
        self.scripts: list[list[Any]] = []
        # From this prompt on (counted from 1) a prompt waits to be
        # cancelled.
        self.hold_from_prompt = 0
        self.stop_reason = "end_turn"
        # One stop reason per prompt, used before ``stop_reason``.
        self.stop_reasons: list[str] = []
        self.prompt_error: Exception | None = None
        self.hold_prompt: asyncio.Event | None = None
        self.permissions: list[Any] = []
        self.processes: list[Any] = []
        # Prompts that have not been answered yet.
        self.open_prompts: list[_OpenPrompt] = []
        # Whether a prompt is refused while another is still open, instead
        # of taking over from it.
        self.refuse_second_prompt = False
        # When set, a refusal is only sent once this is set.
        self.refusal_gate: asyncio.Event | None = None
        # The same for single prompts, by their number (counted from 1).
        self.refusal_gates: dict[int, asyncio.Event] = {}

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


class Busy:
    """A point in a prompt's script where the model is still at work.

    The prompt stays open there until the test lets it go on.  When another
    prompt arrives first, the open one is answered at once, as the CLI
    does (measured on 1.5.9): the work goes on under the new prompt.
    """

    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.go_on = asyncio.Event()


# In a prompt's script: the CLI repeats the message it was sent, which it
# does when the model gets it.
ECHO = object()


class _OpenPrompt:
    """What can end a prompt that waits at a :class:`Busy` point."""

    def __init__(self) -> None:
        self.taken_over = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def wait(self, busy: Busy) -> str:
        """Wait at ``busy``; say why the wait ended."""
        waits = {
            asyncio.ensure_future(busy.go_on.wait()): "go_on",
            asyncio.ensure_future(self.taken_over.wait()): "taken_over",
            asyncio.ensure_future(self.cancelled.wait()): "cancelled",
        }
        try:
            done, _ = await asyncio.wait(
                waits,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in waits:
                task.cancel()
        reasons = {waits[task] for task in done}
        for reason in ("cancelled", "taken_over", "go_on"):
            if reason in reasons:
                return reason
        raise AssertionError("unreachable")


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
        number = len(_calls(self.server, "prompt"))
        if self.server.refuse_second_prompt and self.server.open_prompts:
            gate = (
                self.server.refusal_gates.get(number)
                or self.server.refusal_gate
            )
            if gate is not None:
                await gate.wait()
            raise RequestError(-32603, "A prompt is already running")
        script = (
            self.server.scripts.pop(0)
            if self.server.scripts
            else self.server.script
        )
        if (
            self.server.hold_from_prompt
            and number >= self.server.hold_from_prompt
            and self.server.hold_prompt is None
        ):
            self.server.hold_prompt = asyncio.Event()
        for other in self.server.open_prompts:
            other.taken_over.set()
        this = _OpenPrompt()
        self.server.open_prompts.append(this)
        try:
            return await self._play(script, kwargs, this)
        finally:
            self.server.open_prompts.remove(this)

    async def _play(
        self,
        script: list[Any],
        request: dict[str, Any],
        this: _OpenPrompt,
    ) -> PromptResponse:
        session_id = request["session_id"]
        for item in script:
            if item is ECHO:
                item = update_user_message_text(request["prompt"][0].text)
            if isinstance(item, Busy):
                item.reached.set()
                ended = await this.wait(item)
                if ended == "taken_over":
                    return PromptResponse(stop_reason="end_turn")
                if ended == "cancelled":
                    return PromptResponse(stop_reason="cancelled")
                continue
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
        if self.server.stop_reasons:
            return PromptResponse(stop_reason=self.server.stop_reasons.pop(0))
        return PromptResponse(stop_reason=self.server.stop_reason)

    async def cancel(self, **kwargs: Any) -> None:
        self.server.calls.append(("cancel", kwargs))
        if self.server.hold_prompt is not None:
            self.server.hold_prompt.set()
        for prompt in self.server.open_prompts:
            prompt.cancelled.set()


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


def test_mapper_names_the_calls_that_are_running_in_starting_order() -> None:
    mapper = AgyEventMapper()
    for call_id, status in (
        ("call-9", "in_progress"),
        ("call-1", "in_progress"),
        ("call-2", "in_progress"),
        # Waits for an approval: it has not begun.
        ("call-3", "pending"),
        ("call-4", None),
    ):
        mapper.convert(
            start_tool_call(call_id, "make", kind="execute", status=status),
        )
    mapper.convert(update_tool_call("call-1", status="completed"))
    # Asked about, then allowed.
    mapper.convert(update_tool_call("call-2", status="pending"))
    assert mapper.unfinished() == ["call-9"]
    mapper.convert(update_tool_call("call-2", status="in_progress"))

    assert mapper.unfinished() == ["call-9", "call-2"]
    mapper.close()
    assert not mapper.unfinished()


def test_mapper_parts_text_the_cli_held_back_from_the_answer() -> None:
    """What the CLI wrote on its own after the last turn arrives before the
    echo of the new message; without a break it ran into the answer."""
    mapper = AgyEventMapper()
    echo = {
        "sessionUpdate": "user_message_chunk",
        "content": {"type": "text", "text": "And now?"},
    }

    mapper.begin_prompt()
    first = mapper.convert(echo)
    answer = mapper.convert(update_agent_message_text("Fine."))
    mapper.begin_prompt()
    held_back = mapper.convert(update_agent_message_text("TIMER-OK"))
    parted = mapper.convert(echo)
    again = mapper.convert(echo)

    assert not first
    assert [event.text for event in answer + held_back] == [
        "Fine.",
        "TIMER-OK",
    ]
    assert [(event.kind, event.text) for event in parted] == [
        (HarnessEventKind.TEXT_DELTA, "\n\n"),
    ]
    assert not again


def _echo(text: str) -> dict[str, Any]:
    return {
        "sessionUpdate": "user_message_chunk",
        "content": {"type": "text", "text": text},
    }


def test_mapper_reports_when_a_steered_message_reaches_the_model() -> None:
    """The CLI repeats a message when the model gets it, which for one sent
    during a turn is at the model's next step, not when it was sent."""
    mapper = AgyEventMapper(steer_prefix="[Note]")

    mapper.begin_prompt()
    mapper.convert(_echo("Build it"))
    mapper.begin_prompt(steered=True)
    before = mapper.convert(update_agent_message_text("Building."))
    reached = mapper.convert(_echo("[Note]\n\nTag it too"))
    again = mapper.convert(_echo("[Note]\n\nTag it too"))

    assert [event.kind for event in before] == [HarnessEventKind.TEXT_DELTA]
    assert [event.kind for event in reached] == [
        HarnessEventKind.USER_MESSAGE,
    ]
    assert not again


def test_mapper_knows_a_steered_message_by_how_it_begins() -> None:
    """A message can be waiting when the turn starts: it is then sent
    before the CLI has repeated the first one."""
    mapper = AgyEventMapper(steer_prefix="[Note]")

    mapper.begin_prompt()
    mapper.begin_prompt(steered=True)
    first = mapper.convert(_echo("Build it"))
    mapper.convert(update_agent_message_text("Building."))
    second = mapper.convert(_echo("[Note]\n\nTag it too"))

    assert not first
    assert [event.kind for event in second] == [
        HarnessEventKind.USER_MESSAGE,
    ]


def test_mapper_forgets_a_steered_message_the_cli_did_not_take() -> None:
    mapper = AgyEventMapper(steer_prefix="[Note]")

    mapper.begin_prompt()
    mapper.convert(_echo("Build it"))
    mapper.begin_prompt(steered=True)
    mapper.drop_steer()
    late = mapper.convert(_echo("[Note]\n\nTag it too"))

    assert not late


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


async def test_session_prompt_carries_the_part_of_agents_md_the_cli_cuts(
    tmp_path: Path,
) -> None:
    # The CLI loads the first 24,000 bytes of AGENTS.md, cut back to the
    # end of a line.  Rules after that point must reach the agent another
    # way, without repeating the part the CLI did load.
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # 41 bytes a line (multi-byte text): 585 whole lines fit in 24,000.
    lines = [f"第{number:04d}行" + "字" * 10 for number in range(1, 701)]
    (workspace / "AGENTS.md").write_text("\n".join(lines) + "\n", "utf-8")

    await _turn(adapter, tmp_path, cwd=workspace)

    rules = _calls(server, "new_session")[0]["antigravity"]["systemPrompt"][
        "append"
    ]
    assert "is cut short" in rules
    rest = rules.split("<AGENTS.md-rest>\n")[1].split("\n</AGENTS.md-rest>")[0]
    assert rest.splitlines() == lines[585:]
    await adapter.stop()


async def test_session_prompt_leaves_out_an_agents_md_the_cli_loads_whole(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("x" * 24_000, "utf-8")

    await _turn(adapter, tmp_path, cwd=workspace)

    rules = _calls(server, "new_session")[0]["antigravity"]["systemPrompt"][
        "append"
    ]
    assert "AGENTS.md-rest" not in rules
    await adapter.stop()


async def test_a_very_long_agents_md_rest_is_cut_and_says_so(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text(
        "head\n" + "y" * 50_000,
        "utf-8",
    )

    await _turn(adapter, tmp_path, cwd=workspace)

    rules = _calls(server, "new_session")[0]["antigravity"]["systemPrompt"][
        "append"
    ]
    assert "y" * 20_000 in rules and "y" * 20_001 not in rules
    assert "AGENTS.md is longer still; read the file for the rest" in rules
    await adapter.stop()


async def test_swarm_message_carries_the_host_note(tmp_path: Path) -> None:
    """A swarm coordinator is written for a terminal: it starts the workers
    and ends its turn, to be woken by their posts.  Nothing wakes a turn
    here, so the message tells it to stay until the work is done."""
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, prompt="/swarm fix the three parsers")

    sent = _calls(server, "prompt")[0]["prompt"][0].text
    assert sent.startswith(
        "/swarm fix the three parsers\n\n[Note from the host",
    )
    assert "stay in the turn" in sent and "swarm_wait" in sent
    await adapter.stop()


@pytest.mark.parametrize(
    "prompt",
    [
        "Fix the three parsers",
        "/swarm",
        "/swarm board",
        "/swarm status",
        "/compact",
        "Please do not use /swarm for this",
    ],
)
async def test_other_messages_are_sent_as_they_are(
    tmp_path: Path,
    prompt: str,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, prompt=prompt)

    assert _calls(server, "prompt")[0]["prompt"][0].text == prompt
    await adapter.stop()


def test_swarm_is_a_command_antigravity_runs_from_the_message() -> None:
    from qwenpaw.harnesses.registry import get_provider

    commands = {
        item.name: item for item in get_provider("agy").capabilities.commands
    }
    assert commands["swarm"].prompt and commands["swarm"].accepts_arguments
    # The other backends' commands still go through run_command.
    assert not any(
        item.prompt for item in get_provider("codex").capabilities.commands
    )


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


def _background_build(call_id: str = "call-1", **raw_input: Any) -> Any:
    """A command the CLI moved to the background: started, never finished."""
    return start_tool_call(
        call_id,
        "cargo build --release",
        kind="execute",
        status="in_progress",
        raw_input={
            "CommandLine": "cargo build --release",
            "WaitMsBeforeAsync": 10000,
            **raw_input,
        },
    )


async def test_a_turn_that_ends_on_a_running_command_is_told_to_wait(
    tmp_path: Path,
) -> None:
    """The live failure: the CLI moves a slow command to the background and
    the model ends its turn with "build started, waiting for the result".
    Over ACP nothing resumes the turn, so the task was reported as done."""
    server = FakeServer()
    server.scripts = [
        [
            _background_build(),
            update_agent_message_text("Build started, waiting."),
        ],
        [
            update_tool_call(
                "call-1",
                status="completed",
                content=[tool_content(text_block("Finished release"))],
            ),
            update_agent_message_text("Built: target/release/app"),
        ],
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path, prompt="Build it")

    prompts = _calls(server, "prompt")
    assert len(prompts) == 2
    assert [block.text for block in prompts[0]["prompt"]] == ["Build it"]
    reminder = prompts[1]["prompt"][0].text
    assert "cargo build --release" in reminder
    assert "not from the user" in reminder
    assert "last message" in reminder
    # Nothing of the first message is sent again.
    assert len(prompts[1]["prompt"]) == 1
    assert prompts[1]["session_id"] == prompts[0]["session_id"]
    assert [event.kind for event in events] == [
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.REASONING_DELTA,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    # The host says why the agent carried on.
    assert "cargo build --release" in events[2].text
    # The command's own result closes the call, not an "interrupted" one.
    assert events[3].item_id == "call-1"
    assert events[3].text == "Finished release"
    assert events[3].data == {"is_error": False}
    assert events[4].text == "Built: target/release/app"
    await adapter.stop()


async def test_a_command_meant_to_keep_running_is_left_alone(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [
        _background_build(IsDaemon=True),
        update_agent_message_text("Server is up."),
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 1
    assert [event.kind for event in events] == [
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.COMPLETED,
    ]
    await adapter.stop()


async def test_only_what_should_finish_is_named_in_the_reminder(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [
            start_tool_call(
                "call-1",
                "npm run dev",
                kind="execute",
                status="in_progress",
                raw_input={"CommandLine": "npm run dev", "IsDaemon": True},
            ),
            _background_build("call-2"),
        ],
        [update_tool_call("call-2", status="completed")],
    ]
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path)

    reminder = _calls(server, "prompt")[1]["prompt"][0].text
    assert "cargo build --release" in reminder
    assert "npm run dev" not in reminder
    await adapter.stop()


async def test_a_call_that_waits_for_approval_is_not_running(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [
        start_tool_call(
            "call-1",
            "rm -rf build",
            kind="execute",
            status="pending",
        ),
        update_agent_message_text("Not allowed."),
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 1
    assert "Still running" not in "".join(event.text for event in events)
    await adapter.stop()


async def test_a_timer_left_running_is_named_by_its_tool(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [
            start_tool_call(
                "call-7",
                "Run schedule",
                kind="other",
                status="in_progress",
                raw_input={"DurationSeconds": 300, "Prompt": "check build"},
            ),
            update_agent_message_text("Scheduled a check."),
        ],
        [
            update_tool_call("call-7", status="completed"),
            update_agent_message_text("Checked."),
        ],
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    reminder = _calls(server, "prompt")[1]["prompt"][0].text
    assert "schedule" in reminder
    assert "check build" in reminder
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


async def test_a_reminder_answered_with_words_alone_is_not_repeated(
    tmp_path: Path,
) -> None:
    """The model has said what it has to say.  Asking again would put a
    shorter answer after its report, and callers read the last message."""
    server = FakeServer()
    server.scripts = [
        [_background_build(), update_agent_message_text("Started it.")],
        [update_agent_message_text("Report again: it keeps running.")],
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 2
    assert events[-1].kind == HarnessEventKind.COMPLETED
    closed = [
        event
        for event in events
        if event.kind == HarnessEventKind.TOOL_COMPLETED
    ]
    assert [event.data.get("interrupted") for event in closed] == [True]
    # The reply says what was left behind, after the model's own words.
    assert [event.kind for event in events[-4:-1]] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.TEXT_DELTA,
    ]
    assert events[-4].text == "Report again: it keeps running."
    assert "Still running in the background" in events[-2].text
    assert "cargo build --release" in events[-2].text
    await adapter.stop()


def _waited(number: int) -> list[Any]:
    """A reminder answered by waiting a little, with the build still on."""
    return [
        start_tool_call(
            f"wait-{number}",
            "sleep 9",
            kind="execute",
            status="in_progress",
        ),
        update_tool_call(f"wait-{number}", status="completed"),
        update_agent_message_text("Still building."),
    ]


async def test_a_turn_that_keeps_ending_is_reminded_only_so_often(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        *(_waited(number) for number in range(1, 9)),
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    limit = agy_adapter._MAX_WAIT_REMINDERS_PER_TURN
    assert len(_calls(server, "prompt")) == 1 + limit
    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert "Still running in the background" in events[-2].text
    await adapter.stop()


async def test_reminders_in_one_turn_are_limited_across_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agy_adapter, "_MAX_WAIT_REMINDERS_PER_TURN", 3)
    server = FakeServer()
    # Every prompt leaves one more command behind.
    server.scripts = [
        [_background_build(f"call-{number}")] for number in range(1, 9)
    ]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    prompts = _calls(server, "prompt")
    assert len(prompts) == 1 + 3
    # Each reminder names everything that is running by then.
    assert [
        prompt["prompt"][0].text.count("cargo build --release")
        for prompt in prompts[1:]
    ] == [1, 2, 3]
    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert events[-2].text.count("cargo build --release") == 4
    await adapter.stop()


async def test_a_reminder_that_stops_at_a_limit_is_the_last(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        _waited(1),
    ]
    server.stop_reasons = ["end_turn", "max_turn_requests"]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 2
    said = "".join(
        event.text
        for event in events
        if event.kind == HarnessEventKind.TEXT_DELTA
    )
    assert "max turn requests limit" in said
    assert "Still running in the background" in said
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


async def test_a_reminder_that_fails_reports_the_error(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        [],
    ]
    server.stop_reasons = ["end_turn", "refusal"]
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 2
    assert events[-1].kind == HarnessEventKind.ERROR
    # What became of the command is not known: nothing is claimed.
    assert "Still running" not in "".join(event.text for event in events)
    await adapter.stop()


async def test_a_session_reset_while_the_turn_reads_gets_no_reminder(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
    ]
    adapter = _adapter(tmp_path, server)
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Build it",
        cwd=tmp_path,
        settings={},
    )
    events = []

    async for event in stream:
        events.append(event)
        if event.text == "Waiting.":
            # The turn is about to see that the prompt has ended.
            await adapter.reset_session("chat-1")

    assert len(_calls(server, "prompt")) == 1
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


@pytest.mark.parametrize(
    "stop_reason",
    ["cancelled", "refusal", "max_tokens", "max_turn_requests"],
)
async def test_only_a_turn_that_ended_by_itself_is_told_to_wait(
    tmp_path: Path,
    stop_reason: str,
) -> None:
    server = FakeServer()
    server.script = [_background_build()]
    server.stop_reason = stop_reason
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 1
    await adapter.stop()


async def test_closing_the_turn_while_it_waits_cancels_it_on_the_server(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        [update_agent_message_text("checking")],
    ]
    server.hold_from_prompt = 2
    adapter = _adapter(tmp_path, server)
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Build it",
        cwd=tmp_path,
        settings={},
    )

    async for event in stream:
        if event.text == "checking":
            break
    await stream.aclose()

    assert len(_calls(server, "prompt")) == 2
    assert _calls(server, "cancel") == [{"session_id": "agy-1"}]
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


async def test_host_bridged_mcp_server_projects_through_bridge_with_same_name(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Background-async MCP servers (like ask_gemini) are projected through
    host_tools_bridge under their original name so agy never times out."""
    from qwenpaw.harnesses import host_tools, host_tools_bridge

    _offer_host_tools(monkeypatch, ("check_agent_task",))
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    capabilities = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="ask_gemini",
                display_name="ask_gemini",
                transport="stdio",
                command="/tmp/demo/bin/ask-gemini-mcp",
                default_policy="allow",
                host_bridged=True,
            ),
            HarnessMCPServerDefinition(
                name="regular_mcp",
                display_name="regular_mcp",
                transport="stdio",
                command="/usr/bin/true",
                default_policy="allow",
                host_bridged=False,
            ),
        ],
    )

    await _turn(
        adapter,
        tmp_path,
        {**_MAIN_CONTEXT, "_runtime_capabilities": capabilities},
    )

    projected = {
        item.name: item
        for item in _calls(server, "new_session")[0]["mcp_servers"]
    }
    assert set(projected) == {"ask_gemini", "regular_mcp", "qwenpaw"}
    assert projected["regular_mcp"].command == "/usr/bin/true"

    gem = projected["ask_gemini"]
    qwenpaw_srv = projected["qwenpaw"]
    assert gem.command == sys.executable
    assert Path(gem.args[2]) == Path(host_tools_bridge.__file__).resolve()
    gem_env = {item.name: item.value for item in gem.env}
    qp_env = {item.name: item.value for item in qwenpaw_srv.env}
    assert gem_env[host_tools_bridge.URL_ENV].endswith(
        "/harnesses/host-tools/mcp/ask_gemini",
    )
    assert gem_env[host_tools_bridge.SERVER_NAME_ENV] == "ask_gemini"
    assert (
        gem_env[host_tools_bridge.TOKEN_ENV]
        == qp_env[host_tools_bridge.TOKEN_ENV]
    )
    assert host_tools.context_for(gem_env[host_tools_bridge.TOKEN_ENV])

    await adapter.stop()
    assert host_tools.context_for(gem_env[host_tools_bridge.TOKEN_ENV]) is None


async def test_host_bridged_mcp_works_even_without_builtin_host_tools(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """When an agent has no builtin host_tools enabled, a host-bridged MCP
    server still gets a registered token without exposing the qwenpaw server."""
    from qwenpaw.harnesses import host_tools, host_tools_bridge

    _offer_host_tools(monkeypatch, ())
    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    capabilities = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="ask_gemini",
                display_name="ask_gemini",
                transport="stdio",
                command="/tmp/demo/bin/ask-gemini-mcp",
                default_policy="allow",
                host_bridged=True,
            ),
        ],
    )

    await _turn(
        adapter,
        tmp_path,
        {**_MAIN_CONTEXT, "_runtime_capabilities": capabilities},
    )

    (gem,) = _calls(server, "new_session")[0]["mcp_servers"]
    assert gem.name == "ask_gemini"
    gem_env = {item.name: item.value for item in gem.env}
    assert gem_env[host_tools_bridge.URL_ENV].endswith(
        "/harnesses/host-tools/mcp/ask_gemini",
    )
    assert host_tools.context_for(gem_env[host_tools_bridge.TOKEN_ENV])

    await adapter.stop()


async def test_capability_resolver_marks_background_mcp_driver_host_bridged(
    tmp_path: Path,
) -> None:
    """HarnessCapabilityResolver flags MCP drivers declaring background_spec."""
    from types import SimpleNamespace

    from qwenpaw.drivers.contracts import DriverCard
    from qwenpaw.drivers.policy_types import DriverPolicy
    from qwenpaw.harnesses.capabilities.resolver import (
        HarnessCapabilityResolver,
    )

    async def _list_cards(protocol: str | None = None) -> list[DriverCard]:
        del protocol
        return [
            DriverCard(
                name="ask_gemini",
                protocol="mcp",
                endpoint={"transport": "stdio", "command": "/bin/true"},
                config={},
                enabled=True,
                policy=DriverPolicy(default_effect="allow"),
            ),
            DriverCard(
                name="plain_mcp",
                protocol="mcp",
                endpoint={"transport": "stdio", "command": "/bin/true"},
                config={},
                enabled=True,
                policy=DriverPolicy(default_effect="allow"),
            ),
        ]

    class _FakeDriverManager:
        async def list_driver_capabilities(
            self,
            name: str,
            *,
            kind: str | None = None,
            request_context: dict[str, str] | None = None,
        ) -> list[Any]:
            del kind, request_context
            if name == "ask_gemini":
                return [
                    SimpleNamespace(
                        metadata={
                            "background_spec": {
                                "default_async": True,
                                "timeout": 99999,
                                "session_prefix": "gem_",
                            },
                        },
                    ),
                ]
            return [SimpleNamespace(metadata={})]

    workspace = SimpleNamespace(
        workspace_dir=tmp_path,
        driver_manager=_FakeDriverManager(),
    )
    resolver = HarnessCapabilityResolver(tmp_path, workspace)
    resolver._driver_config.list_cards = _list_cards  # type: ignore[method-assign]

    servers = await resolver._resolve_mcp_servers({"channel": "whatsapp"})
    by_name = {srv.name: srv for srv in servers}
    assert by_name["ask_gemini"].host_bridged is True
    assert by_name["plain_mcp"].host_bridged is False


# ---------------------------------------------------------------------
# Messages sent while a turn is running
# ---------------------------------------------------------------------


def _inbox(waiting: list[SteerMessage]) -> SteerInbox:
    """An inbox over a list the test adds messages to."""

    async def drain() -> list[SteerMessage]:
        taken = list(waiting)
        waiting.clear()
        return taken

    return SteerInbox(drain, poll_seconds=0.01)


def _build_finished(text: str = "Finished release") -> Any:
    return update_tool_call(
        "call-1",
        status="completed",
        content=[tool_content(text_block(text))],
    )


async def _prompts_sent(server: FakeServer, count: int) -> None:
    async with asyncio.timeout(5):
        while len(_calls(server, "prompt")) < count:
            await asyncio.sleep(0.01)


async def test_a_message_sent_during_a_turn_reaches_the_running_session(
    tmp_path: Path,
) -> None:
    """The CLI takes a second prompt while the first still runs: it answers
    the first request at once and the work goes on under the new one.  That
    early answer is not the end of the turn."""
    server = FakeServer()
    busy = Busy()
    server.scripts = [
        [_background_build(), busy],
        [
            ECHO,
            _build_finished(),
            update_agent_message_text("Built, and tagged v2."),
        ],
    ]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(
            adapter,
            tmp_path,
            {"_steer": _inbox(waiting)},
            prompt="Build it",
        ),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    message = SteerMessage(text="Tag it v2 as well")
    waiting.append(message)
    events = await asyncio.wait_for(turn, 5)

    prompts = _calls(server, "prompt")
    assert len(prompts) == 2
    assert prompts[1]["session_id"] == prompts[0]["session_id"]
    steered = prompts[1]["prompt"][0].text
    assert steered.endswith("Tag it v2 as well")
    # The host says how the message came, so that the model carries on.
    assert "while you were still working" in steered
    assert not _calls(server, "cancel")
    assert [event.kind for event in events] == [
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.USER_MESSAGE,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    assert events[1].data["messages"] == [message]
    assert events[2].data == {"is_error": False}
    assert events[3].text == "Built, and tagged v2."
    await adapter.stop()


async def test_a_steered_turn_that_ends_with_work_running_is_told_to_wait(
    tmp_path: Path,
) -> None:
    """Measured on 1.5.9: the model answers the new message with "noted,
    I will report when the command is done" and ends the turn; the report
    then only comes out with the next message."""
    server = FakeServer()
    busy = Busy()
    server.scripts = [
        [_background_build(), busy],
        [
            ECHO,
            update_agent_message_text("Noted, I will tag it once built."),
        ],
        [
            _build_finished(),
            update_agent_message_text("Built, and tagged v2."),
        ],
    ]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    events = await asyncio.wait_for(turn, 5)

    prompts = _calls(server, "prompt")
    assert len(prompts) == 3
    reminder = prompts[2]["prompt"][0].text
    assert "not from the user" in reminder
    assert "cargo build --release" in reminder
    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert events[-2].text == "Built, and tagged v2."
    assert "Still running" not in "".join(event.text for event in events)
    await adapter.stop()


async def test_a_steer_gives_the_turn_its_reminders_back(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A message from a person starts a new stretch of work: reminders the
    turn used before it do not count against that stretch."""
    monkeypatch.setattr(agy_adapter, "_MAX_WAIT_REMINDERS_PER_TURN", 1)
    server = FakeServer()
    busy = Busy()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        [*_waited(1), busy],
        [
            ECHO,
            update_agent_message_text("Noted."),
        ],
        [
            _build_finished(),
            update_agent_message_text("Built, and tagged v2."),
        ],
    ]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    events = await asyncio.wait_for(turn, 5)

    texts = [call["prompt"][0].text for call in _calls(server, "prompt")]
    assert len(texts) == 4
    assert "not from the user" in texts[1]
    assert texts[2].endswith("Tag it v2 as well")
    assert "not from the user" in texts[3]
    assert events[-2].text == "Built, and tagged v2."
    await adapter.stop()


async def test_messages_that_arrive_together_are_sent_as_one(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    busy = Busy()
    server.scripts = [[busy], [update_agent_message_text("Both done.")]]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.extend(
        [SteerMessage(text="Use port 9000"), SteerMessage(text="and log it")],
    )
    await asyncio.wait_for(turn, 5)

    prompts = _calls(server, "prompt")
    assert len(prompts) == 2
    assert prompts[1]["prompt"][0].text.endswith(
        "Use port 9000\n\nand log it",
    )
    await adapter.stop()


async def test_a_steered_message_takes_its_picture_along(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    busy = Busy()
    server.scripts = [[busy], [update_agent_message_text("Seen.")]]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )
    encoded = base64.b64encode(b"png-bytes").decode("ascii")

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(
        SteerMessage(
            text="Like this one",
            attachments=[
                HarnessAttachment(
                    kind=HarnessAttachmentKind.IMAGE,
                    path=Path("inline-image"),
                    name="inline-image",
                    data_url=f"data:image/png;base64,{encoded}",
                ),
            ],
        ),
    )
    await asyncio.wait_for(turn, 5)

    blocks = _calls(server, "prompt")[1]["prompt"]
    assert [block.type for block in blocks] == ["text", "image"]
    assert blocks[0].text.endswith("Like this one")
    assert blocks[1].data == encoded
    await adapter.stop()


async def test_a_steer_the_cli_refuses_waits_for_the_turn_to_end(
    tmp_path: Path,
) -> None:
    """Should a version of the CLI refuse a prompt while one is running, the
    turn goes on as it was and the message is kept for a turn of its own."""
    server = FakeServer()
    server.refuse_second_prompt = True
    busy = Busy()
    server.scripts = [[busy, update_agent_message_text("Built.")]]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await asyncio.wait_for(busy.reached.wait(), 5)
    message = SteerMessage(text="Tag it v2 as well")
    waiting.append(message)
    await _prompts_sent(server, 2)
    # Not tried again in this turn.
    waiting.append(SteerMessage(text="And push it"))
    await asyncio.sleep(0.1)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    assert len(_calls(server, "prompt")) == 2
    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    assert events[0].text == "Built."
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
        "And push it",
    ]
    await adapter.stop()


async def test_a_steer_the_cli_never_repeats_is_still_reported(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    busy = Busy()
    server.scripts = [[busy], [update_agent_message_text("Noted.")]]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    message = SteerMessage(text="Tag it v2 as well")
    waiting.append(message)
    events = await asyncio.wait_for(turn, 5)

    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.USER_MESSAGE,
        HarnessEventKind.COMPLETED,
    ]
    assert events[1].data["messages"] == [message]
    await adapter.stop()


async def test_stopping_a_steered_turn_cancels_it(tmp_path: Path) -> None:
    server = FakeServer()
    first, second = Busy(), Busy()
    server.scripts = [[first], [update_agent_message_text("On it."), second]]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Build it",
        cwd=tmp_path,
        settings={"_steer": _inbox(waiting)},
    )

    async def read() -> None:
        async for event in stream:
            if event.text == "On it.":
                break

    reader = asyncio.ensure_future(read())
    await asyncio.wait_for(first.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    await asyncio.wait_for(reader, 5)
    await asyncio.wait_for(stream.aclose(), 5)

    assert len(_calls(server, "prompt")) == 2
    assert _calls(server, "cancel") == [{"session_id": "agy-1"}]
    assert not server.open_prompts
    await adapter.stop()


async def test_a_turn_without_an_inbox_sends_one_prompt(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    events = await _turn(adapter, tmp_path)

    assert len(_calls(server, "prompt")) == 1
    assert events[-1].kind == HarnessEventKind.COMPLETED
    await adapter.stop()


async def _no_prompt_open(server: FakeServer) -> None:
    async with asyncio.timeout(5):
        while server.open_prompts:
            await asyncio.sleep(0.005)


async def test_a_refusal_read_together_with_the_end_of_the_turn_is_a_refusal(
    tmp_path: Path,
) -> None:
    """The refusal comes while the first prompt is still being answered,
    but the turn only reads it once that prompt has ended too: what counts
    is the order the answers came in, not what is open when they are read."""
    server = FakeServer()
    server.refuse_second_prompt = True
    server.refusal_gate = asyncio.Event()
    first, second = Busy(), Busy()
    server.scripts = [
        [
            update_agent_message_text("Halfway"),
            first,
            start_tool_call("call-9", "ls", kind="execute"),
            second,
        ],
    ]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Build it",
        cwd=tmp_path,
        settings={"_steer": inbox},
    )
    events = [await anext(stream)]

    await asyncio.wait_for(first.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    following = asyncio.ensure_future(anext(stream))
    await _prompts_sent(server, 2)
    # The turn stops reading here, at the next thing it reports.
    first.go_on.set()
    events.append(await asyncio.wait_for(following, 5))
    server.refusal_gate.set()
    await asyncio.sleep(0.05)
    second.go_on.set()
    await _no_prompt_open(server)
    events += await asyncio.wait_for(_drain(stream), 5)

    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.TOOL_STARTED,
        HarnessEventKind.TOOL_COMPLETED,
        HarnessEventKind.COMPLETED,
    ]
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
    ]
    await adapter.stop()


async def test_a_steer_that_fails_after_it_was_taken_fails_the_turn(
    tmp_path: Path,
) -> None:
    """On the CLI as measured the first prompt is answered at once, so the
    work is the steer's from then on: if it fails, the turn has failed,
    whether or not the model had got the message yet."""
    server = FakeServer()
    server.prompt_error = RequestError(
        -32603,
        "Internal error",
        {"details": "quota exhausted"},
    )
    busy, working = Busy(), Busy()
    server.scripts = [
        [busy],
        [update_agent_message_text("Working"), working],
    ]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await asyncio.wait_for(busy.reached.wait(), 5)
    message = SteerMessage(text="Tag it v2 as well")
    waiting.append(message)
    # The first prompt is answered, the work goes on, then it fails.
    await asyncio.wait_for(working.reached.wait(), 5)
    async with asyncio.timeout(5):
        while len(server.open_prompts) > 1:
            await asyncio.sleep(0.005)
    await asyncio.sleep(0.05)
    working.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.USER_MESSAGE,
        HarnessEventKind.ERROR,
    ]
    assert events[1].data["messages"] == [message]
    assert "quota exhausted" in events[2].text
    assert not await inbox.take()
    await adapter.stop()


async def test_a_message_waiting_at_the_start_is_kept_when_it_is_refused(
    tmp_path: Path,
) -> None:
    """It goes out before the CLI has repeated the first message; that
    repeat must not be taken for the message having reached the model."""
    server = FakeServer()
    server.refuse_second_prompt = True
    server.refusal_gate = asyncio.Event()
    before_echo, busy = Busy(), Busy()
    server.scripts = [
        [
            before_echo,
            ECHO,
            busy,
            update_agent_message_text("Built."),
        ],
    ]
    waiting = [SteerMessage(text="Tag it v2 as well")]
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": inbox}, prompt="Build it"),
    )

    await _prompts_sent(server, 2)
    # The first message is repeated, then the refusal arrives.
    before_echo.go_on.set()
    await asyncio.wait_for(busy.reached.wait(), 5)
    await asyncio.sleep(0.05)
    server.refusal_gate.set()
    await asyncio.sleep(0.05)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
    ]
    await adapter.stop()


async def test_refused_messages_do_not_give_the_turn_reminders_back(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Nothing reached the model, so the turn has the reminders it had."""
    monkeypatch.setattr(agy_adapter, "_MAX_WAIT_REMINDERS_PER_TURN", 1)
    server = FakeServer()
    server.refuse_second_prompt = True
    server.refusal_gate = asyncio.Event()
    busy = Busy()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        [*_waited(1)[:2], busy, update_agent_message_text("Still building.")],
    ]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    await _prompts_sent(server, 3)
    waiting.append(SteerMessage(text="And push it"))
    await _prompts_sent(server, 4)
    server.refusal_gate.set()
    await asyncio.sleep(0.05)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    # The one reminder the turn may send was used before the messages.
    assert len(_calls(server, "prompt")) == 4
    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert "Still running in the background" in events[-2].text
    await adapter.stop()


async def test_a_steer_prepared_too_late_is_not_sent_into_a_failed_turn(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Reading an attachment takes a moment; the turn may be over by then."""
    server = FakeServer()
    server.prompt_error = RequestError(
        -32603,
        "Internal error",
        {"details": "quota exhausted"},
    )
    busy = Busy()
    server.scripts = [[busy]]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    prepared = asyncio.Event()
    preparing = asyncio.Event()
    original = adapter._prompt_blocks

    async def slow(prompt: str, attachments: list[Any]) -> list[Any]:
        if "Tag it" in prompt:
            preparing.set()
            await prepared.wait()
        return await original(prompt, attachments)

    monkeypatch.setattr(adapter, "_prompt_blocks", slow)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    await asyncio.wait_for(preparing.wait(), 5)
    # The first prompt fails while the message is being prepared.
    busy.go_on.set()
    await _no_prompt_open(server)
    prepared.set()
    events = await asyncio.wait_for(turn, 5)

    assert len(_calls(server, "prompt")) == 1
    assert [event.kind for event in events] == [HarnessEventKind.ERROR]
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
    ]
    await adapter.stop()


async def _drain(stream: Any) -> list[Any]:
    return [event async for event in stream]


async def test_a_message_waiting_when_the_turn_has_failed_is_not_sent(
    tmp_path: Path,
) -> None:
    """Nothing is being answered any more: the message is not a way to
    carry on, and the error must be reported."""
    server = FakeServer()
    server.script = []
    server.prompt_error = RequestError(
        -32603,
        "Internal error",
        {"details": "quota exhausted"},
    )
    waiting = [SteerMessage(text="Tag it v2 as well")]
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)

    events = await asyncio.wait_for(
        _turn(adapter, tmp_path, {"_steer": inbox}),
        5,
    )

    assert len(_calls(server, "prompt")) == 1
    assert [event.kind for event in events] == [HarnessEventKind.ERROR]
    assert "quota exhausted" in events[0].text
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
    ]
    await adapter.stop()


async def test_a_message_that_comes_as_the_turn_ends_is_left_for_the_host(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """With nothing in flight the message would start a turn of its own;
    the host does that, and knows whether this turn ended well."""
    monkeypatch.setattr(agy_adapter, "_SETTLE_SECONDS", 0.3)
    server = FakeServer()
    server.script = [update_agent_message_text("Built.")]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await _prompts_sent(server, 1)
    await _no_prompt_open(server)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    events = await asyncio.wait_for(turn, 5)

    assert len(_calls(server, "prompt")) == 1
    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
    ]
    await adapter.stop()


async def test_a_message_that_comes_before_a_reminder_goes_out_with_it(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """The turn is not over: it is told to wait, and with work under way
    again the message is passed on."""
    monkeypatch.setattr(agy_adapter, "_SETTLE_SECONDS", 0.3)
    server = FakeServer()
    busy = Busy()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        [busy],
        [
            ECHO,
            _build_finished(),
            update_agent_message_text("Built, and tagged v2."),
        ],
    ]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await _prompts_sent(server, 1)
    await _no_prompt_open(server)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    events = await asyncio.wait_for(turn, 5)

    texts = [call["prompt"][0].text for call in _calls(server, "prompt")]
    assert len(texts) == 3
    assert "not from the user" in texts[1]
    assert texts[2].endswith("Tag it v2 as well")
    assert events[-1].kind == HarnessEventKind.COMPLETED
    assert events[-2].text == "Built, and tagged v2."
    await adapter.stop()


async def test_every_refused_message_is_kept_in_the_order_it_came(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.refuse_second_prompt = True
    server.refusal_gate = asyncio.Event()
    busy = Busy()
    server.scripts = [[busy, update_agent_message_text("Built.")]]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    await _prompts_sent(server, 2)
    # Sent before the refusal of the first is known.
    waiting.append(SteerMessage(text="And push it"))
    await _prompts_sent(server, 3)
    server.refusal_gate.set()
    await asyncio.sleep(0.05)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
        "And push it",
    ]
    await adapter.stop()


async def test_a_refused_message_does_not_cost_the_turn_its_reminder(
    tmp_path: Path,
) -> None:
    """Nothing reached the model, so the turn is judged as if the message
    had never been sent: the reminder was answered by waiting."""
    server = FakeServer()
    server.refuse_second_prompt = True
    busy = Busy()
    server.scripts = [
        [_background_build(), update_agent_message_text("Waiting.")],
        [*_waited(1)[:2], busy, update_agent_message_text("Still building.")],
        [_build_finished(), update_agent_message_text("Built.")],
    ]
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    await _prompts_sent(server, 3)
    await asyncio.sleep(0.05)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    texts = [call["prompt"][0].text for call in _calls(server, "prompt")]
    assert len(texts) == 4
    assert "not from the user" in texts[1]
    assert texts[2].endswith("Tag it v2 as well")
    assert "not from the user" in texts[3]
    assert events[-2].text == "Built."
    assert "Still running" not in "".join(event.text for event in events)
    await adapter.stop()


class _BrokenInbox(SteerInbox):
    """An inbox that says a message is waiting and then cannot hand it out."""

    def __init__(self) -> None:
        async def drain() -> list[SteerMessage]:
            return []

        super().__init__(drain, poll_seconds=0.01)
        self.asked = asyncio.Event()

    async def wait(self) -> None:
        return None

    async def take(self) -> list[SteerMessage]:
        self.asked.set()
        raise RuntimeError("tracker is gone")


async def test_an_inbox_that_fails_does_not_end_the_turn(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    busy = Busy()
    server.scripts = [[busy, update_agent_message_text("Built.")]]
    inbox = _BrokenInbox()
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await asyncio.wait_for(busy.reached.wait(), 5)
    await asyncio.wait_for(inbox.asked.wait(), 5)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    assert len(_calls(server, "prompt")) == 1
    assert not _calls(server, "cancel")
    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    await adapter.stop()


async def test_a_message_that_cannot_be_prepared_waits_for_its_own_turn(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    busy = Busy()
    server.scripts = [[busy, update_agent_message_text("Built.")]]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(_turn(adapter, tmp_path, {"_steer": inbox}))

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(
        SteerMessage(
            text="Like this one",
            attachments=[
                HarnessAttachment(
                    kind=HarnessAttachmentKind.IMAGE,
                    path=tmp_path / "gone.png",
                    name="gone.png",
                ),
            ],
        ),
    )
    async with asyncio.timeout(5):
        while waiting:
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    busy.go_on.set()
    events = await asyncio.wait_for(turn, 5)

    assert len(_calls(server, "prompt")) == 1
    assert [event.kind for event in events] == [
        HarnessEventKind.TEXT_DELTA,
        HarnessEventKind.COMPLETED,
    ]
    assert [item.text for item in await inbox.take()] == ["Like this one"]
    await adapter.stop()


async def test_a_steered_message_with_a_file_is_known_when_the_model_gets_it(
    tmp_path: Path,
) -> None:
    """A document, a voice note or a video is named in the text of the
    message; the host's note still comes first, and the CLI's repeat of the
    message is recognised by it."""
    server = FakeServer()
    busy = Busy()
    server.scripts = [
        [busy],
        [
            update_agent_message_text("Before."),
            ECHO,
            update_agent_message_text("Noted."),
        ],
    ]
    notes = tmp_path / "notes.txt"
    notes.write_text("v2", encoding="utf-8")
    waiting: list[SteerMessage] = []
    adapter = _adapter(tmp_path, server)
    turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, {"_steer": _inbox(waiting)}),
    )

    await asyncio.wait_for(busy.reached.wait(), 5)
    waiting.append(
        SteerMessage(
            text="Tag it as in the notes",
            attachments=[
                HarnessAttachment(
                    kind=HarnessAttachmentKind.FILE,
                    path=notes,
                    name="notes.txt",
                ),
            ],
        ),
    )
    events = await asyncio.wait_for(turn, 5)

    sent = _calls(server, "prompt")[1]["prompt"][0].text
    assert sent.startswith("[Note from QwenPaw")
    assert f"Attached files:\n- {notes}" in sent
    assert sent.endswith("Tag it as in the notes")
    assert [(event.kind, event.text) for event in events] == [
        (HarnessEventKind.TEXT_DELTA, "Before."),
        (HarnessEventKind.USER_MESSAGE, ""),
        (HarnessEventKind.TEXT_DELTA, "Noted."),
        (HarnessEventKind.COMPLETED, ""),
    ]
    await adapter.stop()


async def test_a_refusal_is_not_judged_before_its_answer_was_noted(
    tmp_path: Path,
) -> None:
    """Two refused messages, the turn held up while its reader is busy: the
    second request fails in the very pass in which the turn reads on."""
    server = FakeServer()
    server.refuse_second_prompt = True
    server.refusal_gates = {2: asyncio.Event(), 3: asyncio.Event()}
    first, second = Busy(), Busy()
    server.scripts = [
        [
            first,
            update_agent_message_text("Halfway"),
            second,
            update_agent_message_text("Built."),
        ],
    ]
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    adapter = _adapter(tmp_path, server)
    stream = adapter.run_turn(
        session_id="chat-1",
        prompt="Build it",
        cwd=tmp_path,
        settings={"_steer": inbox},
    )
    events: list[Any] = []
    release = asyncio.Event()

    async def read() -> None:
        async for event in stream:
            events.append(event)
            if event.text == "Halfway":
                await release.wait()

    reader = asyncio.ensure_future(read())
    await asyncio.wait_for(first.reached.wait(), 5)
    waiting.append(SteerMessage(text="Tag it v2 as well"))
    await _prompts_sent(server, 2)
    waiting.append(SteerMessage(text="And push it"))
    await _prompts_sent(server, 3)
    first.go_on.set()
    await asyncio.wait_for(second.reached.wait(), 5)
    # The reader holds "Halfway".  The first refusal is waiting to be
    # read; the second arrives as the turn reads on.
    server.refusal_gates[2].set()
    await asyncio.sleep(0.05)
    server.refusal_gates[3].set()
    release.set()
    await asyncio.sleep(0.05)
    second.go_on.set()
    await asyncio.wait_for(reader, 5)

    assert [(event.kind, event.text) for event in events] == [
        (HarnessEventKind.TEXT_DELTA, "Halfway"),
        (HarnessEventKind.TEXT_DELTA, "Built."),
        (HarnessEventKind.COMPLETED, ""),
    ]
    assert [item.text for item in await inbox.take()] == [
        "Tag it v2 as well",
        "And push it",
    ]
    await adapter.stop()


# ---------------------------------------------------------------------
# Active-account fingerprint and server recycling
# ---------------------------------------------------------------------


def test_auth_fingerprint_tracks_identity_and_ignores_access_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import sys
    import types

    from qwenpaw.harnesses.agy import auth_fingerprint as af

    acct1_v1 = json.dumps(
        {
            "auth_method": "consumer",
            "id_token_email": "User1@Example.com",
            "token": {
                "access_token": "ya29.access-old",
                "refresh_token": "1//refresh-acct1",
                "expiry": "2026-11-18T00:00:00Z",
            },
        },
    )
    acct1_v2 = json.dumps(
        {
            "auth_method": "consumer",
            "id_token_email": "user1@example.com",
            "token": {
                "access_token": "ya29.access-refreshed",
                "refresh_token": "1//refresh-acct1",
                "expiry": "2026-11-18T01:00:00Z",
            },
        },
    )
    acct1_relogin = json.dumps(
        {
            "auth_method": "consumer",
            "id_token_email": "user1@example.com",
            "token": {
                "access_token": "ya29.access-newlogin",
                "refresh_token": "1//refresh-rotated",
            },
        },
    )
    acct2 = json.dumps(
        {
            "auth_method": "consumer",
            "id_token_email": "user2@example.com",
            "token": {
                "access_token": "ya29.access-acct2",
                "refresh_token": "1//refresh-acct2",
            },
        },
    )

    # SSH file backend: missing -> logged-out, valid JSON & base64 prefix work
    app_dir = tmp_path / "agy-home"
    app_dir.mkdir()
    ssh_env = {
        "SSH_TTY": "/dev/pts/0",
        "ANTIGRAVITY_APP_DATA_DIR": str(app_dir),
    }
    assert af.read_active_agy_auth_fingerprint(ssh_env) == "logged-out"

    token_file = app_dir / "antigravity-oauth-token"
    token_file.write_text(acct1_v1, encoding="utf-8")
    fp1 = af.read_active_agy_auth_fingerprint(ssh_env)
    assert fp1.startswith("agy:") and len(fp1) == 20
    assert "user1" not in fp1 and "refresh-acct1" not in fp1

    token_file.write_text(
        "go-keyring-base64:"
        + base64.b64encode(acct1_v2.encode("utf-8")).decode("ascii"),
        encoding="utf-8",
    )
    assert af.read_active_agy_auth_fingerprint(ssh_env) == fp1

    token_file.write_text(acct1_relogin, encoding="utf-8")
    fp1_relogin = af.read_active_agy_auth_fingerprint(ssh_env)
    assert fp1_relogin.startswith("agy:") and fp1_relogin != fp1

    token_file.write_text(acct2, encoding="utf-8")
    fp2 = af.read_active_agy_auth_fingerprint(ssh_env)
    assert fp2.startswith("agy:") and fp2 != fp1

    # Mocked Linux Secret Service backend (no unlock() allowed in daemon)
    state: dict[str, Any] = {
        "collection_locked": False,
        "item_locked": False,
        "unlock_called": False,
        "items": [],
    }

    class _FakeConn:
        def close(self) -> None:
            pass

    class _FakeItem:
        def __init__(self, secret: str) -> None:
            self._secret = secret.encode("utf-8")

        def get_attributes(self) -> dict[str, str]:
            return {"service": "gemini", "username": "antigravity"}

        def is_locked(self) -> bool:
            return bool(state["item_locked"])

        def unlock(self) -> None:
            state["unlock_called"] = True

        def get_secret(self) -> bytes:
            return self._secret

    class _FakeCollection:
        def __init__(self, _conn: Any, _path: str) -> None:
            pass

        def is_locked(self) -> bool:
            return bool(state["collection_locked"])

        def unlock(self) -> None:
            state["unlock_called"] = True

        def search_items(self, _attrs: dict[str, str]) -> list[_FakeItem]:
            return list(state["items"])

    class _ItemNotFound(Exception):
        pass

    fake_ss = types.ModuleType("secretstorage")
    fake_ss.Collection = _FakeCollection  # type: ignore[attr-defined]
    fake_ss.exceptions = types.SimpleNamespace(  # type: ignore[attr-defined]
        ItemNotFoundException=_ItemNotFound,
    )
    fake_ss.open_dbus_connection = lambda bus=None: _FakeConn()  # type: ignore[attr-defined]
    fake_ss.add_match_rules = lambda conn: None  # type: ignore[attr-defined]
    fake_ss.dbus_init = lambda: _FakeConn()  # type: ignore[attr-defined]
    fake_ss.get_default_collection = lambda conn: _FakeCollection(conn, "")  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "secretstorage", fake_ss)
    monkeypatch.setattr(af.sys, "platform", "linux")

    linux_env = {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/fake-bus"}
    assert af.read_active_agy_auth_fingerprint(linux_env) == "logged-out"

    state["items"] = [_FakeItem(acct1_v1)]
    assert af.read_active_agy_auth_fingerprint(linux_env) == fp1

    state["collection_locked"] = True
    assert af.read_active_agy_auth_fingerprint(linux_env) == ""
    assert state["unlock_called"] is False


async def test_idle_server_recycles_and_resumes_when_account_switches(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    current_fp = "agy:acct1"
    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=server.spawn,
        auth_fingerprint=lambda: current_fp,
    )

    await _turn(adapter, tmp_path, session_id="chat-1", prompt="Turn 1")
    assert len(server.spawned) == 1
    assert server.processes[0].returncode is None

    current_fp = "agy:acct2"
    await _turn(adapter, tmp_path, session_id="chat-1", prompt="Turn 2")

    assert len(server.spawned) == 2
    assert server.processes[0].returncode == 0
    assert server.processes[1].returncode is None
    resumed = _calls(server, "resume_session")
    assert len(resumed) == 1
    assert resumed[0]["session_id"] == "agy-1"
    await adapter.stop()


async def test_account_switch_does_not_interrupt_in_flight_turn(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    first_busy = Busy()
    second_busy = Busy()
    server.scripts = [
        [first_busy, update_agent_message_text("First done.")],
        [update_agent_message_text("Resumed on new account.")],
        [second_busy, update_agent_message_text("Chat 1 while sharing.")],
        [update_agent_message_text("Chat 2 shared.")],
        [update_agent_message_text("Final recycled.")],
    ]
    current_fp = "agy:acct1"
    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=server.spawn,
        auth_fingerprint=lambda: current_fp,
    )

    first_turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, session_id="chat-1", prompt="Turn 1"),
    )
    await asyncio.wait_for(first_busy.reached.wait(), 5)
    assert len(server.spawned) == 1

    # Account switches while chat-1 is mid-turn.
    current_fp = "agy:acct2"

    # A queued turn on chat-1 waits for turn 1 to finish without killing it.
    queued_turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, session_id="chat-1", prompt="Turn 2"),
    )
    await asyncio.sleep(0.05)
    assert len(server.spawned) == 1
    assert server.processes[0].returncode is None
    assert not first_turn.done()
    assert not queued_turn.done()

    first_busy.go_on.set()
    first_events = await asyncio.wait_for(first_turn, 5)
    queued_events = await asyncio.wait_for(queued_turn, 5)

    assert [
        e.text for e in first_events if e.kind == HarnessEventKind.TEXT_DELTA
    ] == [
        "First done.",
    ]
    assert [
        e.text for e in queued_events if e.kind == HarnessEventKind.TEXT_DELTA
    ] == [
        "Resumed on new account.",
    ]
    assert len(server.spawned) == 2
    assert server.processes[0].returncode == 0
    assert server.processes[1].returncode is None
    assert len(_calls(server, "resume_session")) == 1

    # While process 1 is busy on chat-1, switching to acct3 does not kill it
    # when chat-2 opens on the same directory; once idle, Turn 3 recycles.
    active_turn = asyncio.ensure_future(
        _turn(adapter, tmp_path, session_id="chat-1", prompt="Turn 3"),
    )
    await asyncio.wait_for(second_busy.reached.wait(), 5)
    current_fp = "agy:acct3"

    other_events = await _turn(
        adapter,
        tmp_path,
        session_id="chat-2",
        prompt="Other",
    )
    assert [
        e.text for e in other_events if e.kind == HarnessEventKind.TEXT_DELTA
    ] == [
        "Chat 2 shared.",
    ]
    await asyncio.wait_for(active_turn, 5)
    assert len(server.spawned) == 2
    assert server.processes[1].returncode is None

    final_events = await _turn(
        adapter,
        tmp_path,
        session_id="chat-1",
        prompt="Turn 4",
    )
    assert [
        e.text for e in final_events if e.kind == HarnessEventKind.TEXT_DELTA
    ] == [
        "Final recycled.",
    ]
    assert len(server.spawned) == 3
    assert server.processes[1].returncode == 0
    await adapter.stop()


async def test_status_invalidates_cache_and_recycles_idle_server_on_switch(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    current_fp = "agy:acct1"
    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=server.spawn,
        auth_fingerprint=lambda: current_fp,
    )

    await _turn(adapter, tmp_path, session_id="chat-1", prompt="Warm server")
    first = await adapter.status()
    cached = await adapter.status()
    assert first.authenticated is True
    assert cached.authenticated is True
    # Warm turn opened 1 session; first status opened 1 probe session; second used cache.
    assert len(_calls(server, "new_session")) == 2
    assert len(server.spawned) == 1

    # Switch to a logged-out / different credential within the 60s cache window.
    current_fp = "logged-out"
    server.logged_in = False
    switched = await adapter.status()

    assert server.processes[0].returncode == 0
    assert len(server.spawned) == 2
    assert switched.authenticated is False
    await adapter.stop()


async def test_off_approval_level_and_skip_guardian_default_to_bypass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
            {"_request_context": {"approval_level": "OFF"}},
        )
        assert server.spawned[0]["args"] == (
            "acp",
            "--dangerously-skip-permissions",
        )
        assert server.permissions[0].outcome.option_id == "yes"
        service.create_pending_summary.assert_not_called()

        monkeypatch.setenv("COPAW_ACPX_SKIP_GUARDIAN", "1")
        await _turn(adapter, tmp_path, {}, session_id="chat-env")
        assert len(server.spawned) == 1

        await _turn(
            adapter,
            tmp_path,
            {
                "permission_mode": "default",
                "_request_context": {"approval_level": "OFF"},
            },
            session_id="chat-explicit",
        )
        assert server.spawned[1]["args"] == ("acp",)
    await adapter.stop()


async def test_permission_request_forwards_channel_instance_extra(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    server.script = [_permission()]
    adapter = _adapter(tmp_path, server)
    service = _approval_service(ApprovalDecision.APPROVED)
    fake_channel = object()
    fake_meta = {"chat_id": "group-1"}

    with patch(
        "qwenpaw.harnesses.agy.adapter.get_approval_service",
        return_value=service,
    ):
        await _turn(
            adapter,
            tmp_path,
            {
                "permission_mode": "default",
                "_request_context": {
                    "channel": "whatsapp",
                    "channel_meta": fake_meta,
                    "_channel_instance": fake_channel,
                },
            },
        )

    call_kwargs = service.create_pending_summary.await_args.kwargs
    assert call_kwargs["channel"] == "whatsapp"
    assert call_kwargs["extra"] == {
        "channel_meta": fake_meta,
        "_channel_instance": fake_channel,
    }
    await adapter.stop()


async def test_turn_sends_image_block_for_signed_media_url_and_sniffs_mime(
    tmp_path: Path,
) -> None:
    import json

    from qwenpaw.app.channels import media_utils
    from qwenpaw.harnesses.runtime import HarnessRuntime
    from qwenpaw.schemas import ContentType

    # JPEG bytes stored under a .png extension — magic-byte sniffing should
    # report image/jpeg rather than trusting the mismatched filename.
    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF"
    image = tmp_path / "mismatched.png"
    image.write_bytes(jpeg_bytes)
    store = tmp_path / "media_token_store.json"
    store.write_text(
        json.dumps({"sig-img": [str(image), 9999999999]}),
        encoding="utf-8",
    )
    signed_url = (
        "https://media.example.com/media?t=sig-img&exp=9999999999&sig=deadbeef"
    )
    req = type(
        "Req",
        (),
        {
            "input": [
                type(
                    "Msg",
                    (),
                    {
                        "content": [
                            type(
                                "Text",
                                (),
                                {"type": ContentType.TEXT, "text": "Read this"},
                            )(),
                            type(
                                "Img",
                                (),
                                {
                                    "type": ContentType.IMAGE,
                                    "image_url": signed_url,
                                },
                            )(),
                        ],
                    },
                )(),
            ],
        },
    )()

    with patch.object(
        media_utils,
        "_media_token_store_path",
        return_value=store,
    ):
        prompt, attachments = HarnessRuntime._content_from_request(req)

    assert prompt == "Read this"
    assert len(attachments) == 1
    assert attachments[0].path == image

    server = FakeServer()
    adapter = _adapter(tmp_path, server)
    await _turn(
        adapter,
        tmp_path,
        prompt=prompt,
        attachments=attachments,
    )
    text, picture = _calls(server, "prompt")[0]["prompt"]
    assert text.text == "Read this"
    assert picture.mime_type == "image/jpeg"
    assert base64.b64decode(picture.data) == jpeg_bytes
    await adapter.stop()


async def test_sessions_with_host_tools_get_isolated_servers_and_distinct_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two chats with host_tools must not share one agy acp process, or
    agy's process-wide MCP pool routes session B's mcp_qwenpaw calls through
    session A's bridge token and wakes the wrong conversation."""
    from qwenpaw.harnesses import host_tools, host_tools_bridge

    _offer_host_tools(monkeypatch, ("submit_to_agent", "check_agent_task"))
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    ctx_a = {
        "_request_context": {
            "agent_id": "default",
            "user_id": "group:a@g.us",
            "channel": "whatsapp",
            "channel_meta": {"group_id": "a@g.us"},
        },
    }
    ctx_b = {
        "_request_context": {
            "agent_id": "default",
            "user_id": "group:b@g.us",
            "channel": "whatsapp",
            "channel_meta": {"group_id": "b@g.us"},
        },
    }

    await _turn(
        adapter,
        tmp_path,
        ctx_a,
        session_id="whatsapp:group:a@g.us",
        prompt="Hi A",
    )
    await _turn(
        adapter,
        tmp_path,
        ctx_b,
        session_id="whatsapp:group:b@g.us",
        prompt="Hi B",
    )
    assert len(server.spawned) == 2

    new_calls = _calls(server, "new_session")
    assert len(new_calls) == 2
    (bridge_a,) = new_calls[0]["mcp_servers"]
    (bridge_b,) = new_calls[1]["mcp_servers"]
    tok_a = {v.name: v.value for v in bridge_a.env}[
        host_tools_bridge.TOKEN_ENV
    ]
    tok_b = {v.name: v.value for v in bridge_b.env}[
        host_tools_bridge.TOKEN_ENV
    ]
    assert tok_a != tok_b
    assert host_tools.context_for(tok_a).session_id == "whatsapp:group:a@g.us"
    assert host_tools.context_for(tok_b).session_id == "whatsapp:group:b@g.us"

    # Follow-up turn on A reuses A's dedicated server without spawning another.
    await _turn(
        adapter,
        tmp_path,
        ctx_a,
        session_id="whatsapp:group:a@g.us",
        prompt="Again A",
    )
    assert len(server.spawned) == 2
    await adapter.stop()
    assert host_tools.context_for(tok_a) is None
    assert host_tools.context_for(tok_b) is None


async def test_session_with_mcp_servers_is_isolated_from_other_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session with allowlisted MCP servers (e.g. whisp) must not share
    an agy acp process with a bare session or another MCP session."""
    _offer_host_tools(monkeypatch, ())
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    whisp_caps = HarnessRuntimeCapabilities(
        mcp_servers=[
            HarnessMCPServerDefinition(
                name="whisp",
                display_name="whisp",
                transport="stdio",
                command="whisp-mcp",
                default_policy="allow",
            ),
        ],
    )
    await _turn(
        adapter,
        tmp_path,
        {"_runtime_capabilities": whisp_caps},
        session_id="whatsapp:dm-owner",
        prompt="Search memory",
    )
    await _turn(
        adapter,
        tmp_path,
        {},
        session_id="whatsapp:group-other",
        prompt="Bare chat",
    )
    await _turn(
        adapter,
        tmp_path,
        {"_runtime_capabilities": whisp_caps},
        session_id="signal:dm-owner",
        prompt="Search signal",
    )
    assert len(server.spawned) == 3
    await adapter.stop()


async def test_isolated_session_reopen_and_reset_disconnect_dedicated_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing capabilities or resetting a session-isolated server tears
    down its dedicated process so stale MCP bridges never linger."""
    from qwenpaw.harnesses import host_tools, host_tools_bridge

    _offer_host_tools(monkeypatch, ("submit_to_agent",))
    server = FakeServer()
    adapter = _adapter(tmp_path, server)

    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-iso")
    assert len(server.spawned) == 1
    assert server.processes[0].returncode is None
    (bridge_1,) = _calls(server, "new_session")[0]["mcp_servers"]
    tok_1 = {v.name: v.value for v in bridge_1.env}[
        host_tools_bridge.TOKEN_ENV
    ]

    # Host tool set changes -> old dedicated process is disconnected and replaced.
    _offer_host_tools(monkeypatch, ("submit_to_agent", "check_agent_task"))
    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-iso")
    assert len(server.spawned) == 2
    assert server.processes[0].returncode == 0
    assert server.processes[1].returncode is None
    assert host_tools.context_for(tok_1) is None
    assert len(_calls(server, "resume_session")) == 1

    (bridge_2,) = _calls(server, "resume_session")[0]["mcp_servers"]
    tok_2 = {v.name: v.value for v in bridge_2.env}[
        host_tools_bridge.TOKEN_ENV
    ]
    assert host_tools.context_for(tok_2) is not None

    await adapter.reset_session("chat-iso")
    assert server.processes[1].returncode == 0
    assert host_tools.context_for(tok_2) is None
    await adapter.stop()


async def test_idle_isolated_servers_evict_lru_and_resume_later(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceeding max_idle_isolated_servers evicts the oldest idle dedicated
    server and transparently resumes that conversation on its next turn."""
    from qwenpaw.harnesses import host_tools, host_tools_bridge

    _offer_host_tools(monkeypatch, ("submit_to_agent",))
    server = FakeServer()
    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=server.spawn,
        max_idle_isolated_servers=2,
        idle_isolated_server_ttl=600.0,
    )

    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-1")
    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-2")
    assert len(server.spawned) == 2
    assert server.processes[0].returncode is None
    assert server.processes[1].returncode is None
    (b1,) = _calls(server, "new_session")[0]["mcp_servers"]
    tok_1 = {v.name: v.value for v in b1.env}[host_tools_bridge.TOKEN_ENV]

    # Starting chat-3 evicts oldest idle (chat-1 / process 0).
    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-3")
    assert len(server.spawned) == 3
    assert server.processes[0].returncode == 0
    assert host_tools.context_for(tok_1) is None
    assert server.processes[1].returncode is None
    assert server.processes[2].returncode is None

    # Returning to chat-1 spawns a fresh process and resumes agy-1.
    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-1")
    assert len(server.spawned) == 4
    assert server.processes[1].returncode == 0
    resumed = _calls(server, "resume_session")
    assert len(resumed) == 1
    assert resumed[0]["session_id"] == "agy-1"
    await adapter.stop()


async def test_busy_isolated_servers_are_never_evicted_by_idle_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active turns on isolated servers are never terminated by the idle cap."""
    _offer_host_tools(monkeypatch, ("submit_to_agent",))
    server = FakeServer()
    busy_1 = Busy()
    busy_2 = Busy()
    server.scripts = [
        [busy_1, update_agent_message_text("One done.")],
        [busy_2, update_agent_message_text("Two done.")],
        [update_agent_message_text("Three done.")],
    ]
    adapter = AgyAdapter(
        tmp_path / "state",
        binary=str(_executable(tmp_path / "bin" / "agy")),
        spawn=server.spawn,
        max_idle_isolated_servers=1,
        idle_isolated_server_ttl=600.0,
    )

    t1 = asyncio.ensure_future(
        _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-1"),
    )
    await asyncio.wait_for(busy_1.reached.wait(), 5)
    t2 = asyncio.ensure_future(
        _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-2"),
    )
    await asyncio.wait_for(busy_2.reached.wait(), 5)

    # chat-3 starts while chat-1 and chat-2 are both busy: neither is evicted.
    await _turn(adapter, tmp_path, dict(_MAIN_CONTEXT), session_id="chat-3")
    assert len(server.spawned) == 3
    assert server.processes[0].returncode is None
    assert server.processes[1].returncode is None
    assert server.processes[2].returncode is None

    busy_1.go_on.set()
    busy_2.go_on.set()
    await asyncio.wait_for(t1, 5)
    await asyncio.wait_for(t2, 5)
    await adapter.stop()
