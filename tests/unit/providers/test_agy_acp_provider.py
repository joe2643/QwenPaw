# -*- coding: utf-8 -*-
"""Unit tests for Antigravity (``agy acp``) runner and model provider."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from acp import PROTOCOL_VERSION, RequestError
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    PermissionOption,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
)
from agentscope.message import Msg
from agentscope.model import ChatModelBase
from agentscope.model._model_response import ChatResponse

from qwenpaw.app.agent_context import (
    _current_agent_id,
    scoped_session_id,
)
from qwenpaw.config.config import ACPConfig
from qwenpaw.providers.agy_acp_model import (
    AgyAcpChatModel,
    AgyAcpConnectionError,
    AgyAcpError,
    AgyAcpSessionManager,
    AgyAcpTimeoutError,
    _AgyAcpClient,
    prompt_blocks_to_acp_models,
    resolve_agy_binary,
)
from qwenpaw.providers.agy_acp_provider import (
    AGY_ACP_MODELS,
    AgyAcpProbeStatus,
    AgyAcpProvider,
)
from qwenpaw.providers.fallback_chat_model import FallbackChatModel
from qwenpaw.providers.model_error_policy import classify_model_error
from qwenpaw.providers.provider_catalog import (
    BUILTIN_PROVIDERS,
    PROVIDER_AGY_ACP,
)


class _FakeConn:
    def __init__(self, client: Any, session_id: str = "sess-1") -> None:
        self.client = client
        self.session_id = session_id
        self.set_model_calls: list[tuple[str, str]] = []
        self.set_config_calls: list[tuple[str, str, str]] = []
        self.prompt_calls: list[tuple[str, list[Any]]] = []
        self.closed_sessions: list[str] = []

    async def initialize(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            protocol_version=PROTOCOL_VERSION,
            agent_info=SimpleNamespace(version="1.5.9"),
        )

    async def new_session(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            session_id=self.session_id,
            field_meta={"antigravity": {"tier": {"name": "Google AI Ultra"}}},
            models=SimpleNamespace(
                available_models=[
                    SimpleNamespace(
                        model_id="gemini-4-carbon-medium",
                        name="Gemini 4 Carbon (Medium)",
                    ),
                ],
            ),
        )

    async def set_session_model(
        self, *, session_id: str, model_id: str
    ) -> Any:
        self.set_model_calls.append((session_id, model_id))
        return SimpleNamespace()

    async def set_config_option(
        self,
        *,
        session_id: str,
        config_id: str,
        value: str,
    ) -> Any:
        self.set_config_calls.append((session_id, config_id, value))
        return SimpleNamespace()

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
        self.prompt_calls.append((session_id, prompt))
        await self.client.session_update(
            session_id,
            AgentThoughtChunk(
                session_update="agent_thought_chunk",
                content=TextContentBlock(type="text", text="thinking..."),
            ),
        )
        await self.client.session_update(
            session_id,
            ToolCallStart(
                session_update="tool_call",
                tool_call_id="tc-1",
                title="read_file",
                raw_input={"Path": "/tmp/demo.txt"},
            ),
        )
        await self.client.session_update(
            session_id,
            AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text="Hello from agy!"),
            ),
        )
        return SimpleNamespace(stop_reason="end_turn")

    async def cancel(self, *, session_id: str) -> None:
        _ = session_id

    async def close_session(self, *, session_id: str) -> None:
        self.closed_sessions.append(session_id)


def test_default_acp_config_includes_agy_runner() -> None:
    cfg = ACPConfig()
    assert "agy" in cfg.agents
    agy_cfg = cfg.agents["agy"]
    assert agy_cfg.enabled is True
    assert agy_cfg.command == "agy"
    assert agy_cfg.args == ["acp"]
    assert agy_cfg.trusted is True
    assert agy_cfg.tool_parse_mode == "call_detail"


def test_provider_catalog_registers_agy_acp() -> None:
    ids = [p.id for p in BUILTIN_PROVIDERS]
    assert "agy-acp" in ids
    assert isinstance(PROVIDER_AGY_ACP, AgyAcpProvider)
    assert PROVIDER_AGY_ACP.require_api_key is False
    assert PROVIDER_AGY_ACP.support_model_discovery is True
    assert len(AGY_ACP_MODELS) >= 10


def test_prompt_blocks_to_acp_models_supports_text_image_and_resource() -> (
    None
):
    blocks = [
        {"type": "text", "text": "Inspect this"},
        {"type": "image", "mimeType": "image/png", "data": "AAAA"},
        {"type": "resource_link", "uri": "file:///tmp/a.png", "name": "a.png"},
    ]
    models = prompt_blocks_to_acp_models(blocks)
    assert len(models) == 3
    assert models[0].type == "text"
    assert models[1].type == "image"
    assert models[2].type == "resource_link"


def test_resolve_agy_binary_respects_env(tmp_path, monkeypatch) -> None:
    fake_bin = tmp_path / "agy-custom"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("QWENPAW_AGY_BIN", str(fake_bin))
    assert resolve_agy_binary() == str(fake_bin)


@pytest.mark.asyncio
async def test_agy_provider_connection_and_discovery(monkeypatch) -> None:
    fake_probe = AgyAcpProbeStatus(
        cli_available=True,
        binary_path="/usr/bin/agy",
        version="1.5.9",
        ready=True,
        tier="Google AI Ultra",
        models=AGY_ACP_MODELS[:2],
    )
    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_provider.probe_agy_acp",
        AsyncMock(return_value=fake_probe),
    )
    ok, msg = await PROVIDER_AGY_ACP.check_connection()
    assert ok is True
    assert msg == ""

    discovered = await PROVIDER_AGY_ACP.fetch_models()
    assert [m.id for m in discovered] == [m.id for m in AGY_ACP_MODELS[:2]]

    res = await PROVIDER_AGY_ACP.check_model_connection(
        "gemini-4-carbon-medium"
    )
    assert res.success is True

    chat_model = PROVIDER_AGY_ACP.get_chat_model_instance(
        "gemini-4-carbon-medium"
    )
    assert isinstance(chat_model, AgyAcpChatModel)


@pytest.mark.asyncio
async def test_agy_chat_model_stateful_seed_then_ship_tail(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    spawned_conns: list[_FakeConn] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _FakeConn(client, session_id=f"sess-{len(spawned_conns) + 1}")
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=True,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-1")
    try:
        with scoped_session_id("conv-1"):
            # Turn 1: seed_full (stream=True)
            msgs_t1 = [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "First question"},
            ]
            stream = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=msgs_t1,
                stream=True,
                reasoning_effort="high",
            )
            chunks = [c async for c in stream]
            content = "".join(
                c.choices[0].delta.content or "" for c in chunks if c.choices
            )
            assert content == "Hello from agy!"
            assert len(spawned_conns) == 1
            assert spawned_conns[0].set_config_calls == [
                ("sess-1", "thought_level", "high"),
            ]

            # Turn 2: ship_tail reuses the same ACP session without respawning!
            msgs_t2 = msgs_t1 + [
                {"role": "assistant", "content": "Hello from agy!"},
                {"role": "user", "content": "Follow-up question"},
            ]
            comp = await model.client.chat.completions.create(
                model="claude-sonnet-5-5-high",
                messages=msgs_t2,
                stream=False,
            )
            assert comp.choices[0].message.content == "Hello from agy!"
            assert len(spawned_conns) == 1
            assert len(spawned_conns[0].prompt_calls) == 2
            # Verify tail only shipped "Follow-up question"
            second_prompt = spawned_conns[0].prompt_calls[1][1]
            assert len(second_prompt) == 1
            assert second_prompt[0].text == "Follow-up question"
            # Verify model switch happened in-place on sess-1
            assert ("sess-1", "claude-sonnet-5-5-high") in spawned_conns[
                0
            ].set_model_calls
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_agy_chat_model_ephemeral_without_contextvars(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    spawned_conns: list[_FakeConn] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _FakeConn(client, session_id="ephemeral-1")
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-3.8-flash-low",
        stream=False,
        session_manager=mgr,
    )
    comp = await model.client.chat.completions.create(
        model="gemini-3.8-flash-low",
        messages=[{"role": "user", "content": "Generate a short title"}],
        stream=False,
    )
    assert comp.choices[0].message.content == "Hello from agy!"
    assert spawned_conns[0].closed_sessions == ["ephemeral-1"]


@pytest.mark.asyncio
async def test_unconsumed_stream_is_lazy_and_spawns_nothing(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    spawn_count = 0
    captured_transport_kwargs: list[dict[str, Any]] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **kwargs: Any):
        nonlocal spawn_count
        spawn_count += 1
        captured_transport_kwargs.append(
            dict(kwargs.get("transport_kwargs") or {})
        )
        conn = _FakeConn(client, session_id=f"sess-{spawn_count}")
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=True,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-lazy")
    try:
        with scoped_session_id("conv-lazy"):
            stream = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Never iterated"}],
                stream=True,
            )
            assert spawn_count == 0
            await stream.close()
            assert spawn_count == 0
            lock = await mgr.get_key_lock(("agent-lazy", "conv-lazy"))
            assert not lock.locked()

            # Subsequent real turn acquires lock and sets stderr=DEVNULL
            comp = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Real turn"}],
                stream=False,
            )
            assert comp.choices[0].message.content == "Hello from agy!"
            assert spawn_count == 1
            assert (
                captured_transport_kwargs[0].get("stderr")
                == asyncio.subprocess.DEVNULL
            )
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_concurrent_turns_serialize_and_settle_trailing_chunks(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    turn1_entered = asyncio.Event()
    release_turn1 = asyncio.Event()
    spawned_conns: list[Any] = []

    class _DelayedConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            self.prompt_calls.append((session_id, prompt))
            call_no = len(self.prompt_calls)
            if call_no == 1:
                turn1_entered.set()
                await release_turn1.wait()
            # Simulate ClientSideConnection dispatching session_update on a
            # background task that settles right after prompt() returns.
            asyncio.get_running_loop().create_task(
                self.client.session_update(
                    session_id,
                    AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=TextContentBlock(
                            type="text",
                            text=f"reply-{call_no}",
                        ),
                    ),
                ),
            )
            return SimpleNamespace(stop_reason="end_turn")

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _DelayedConn(
            client, session_id=f"sess-{len(spawned_conns) + 1}"
        )
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    async def _run_in_conv(messages: list[dict[str, Any]]) -> str:
        tok = _current_agent_id.set("agent-conc")
        try:
            with scoped_session_id("conv-conc"):
                comp = await model.client.chat.completions.create(
                    model="gemini-4-carbon-medium",
                    messages=messages,
                    stream=False,
                )
                return comp.choices[0].message.content or ""
        finally:
            _current_agent_id.reset(tok)

    try:
        msgs1 = [{"role": "user", "content": "Turn 1"}]
        msgs2 = msgs1 + [
            {"role": "assistant", "content": "reply-1"},
            {"role": "user", "content": "Turn 2"},
        ]

        t1 = asyncio.create_task(_run_in_conv(msgs1))
        await turn1_entered.wait()
        # Start Turn 2 while Turn 1 is still in flight
        t2 = asyncio.create_task(_run_in_conv(msgs2))
        await asyncio.sleep(0.02)
        assert not t2.done()
        assert len(spawned_conns) == 1

        release_turn1.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1 == "reply-1"
        assert r2 == "reply-2"
        # Turn 2 reused the same session via ship_tail instead of respawning
        assert len(spawned_conns) == 1
        assert len(spawned_conns[0].prompt_calls) == 2
        assert spawned_conns[0].prompt_calls[1][1][0].text == "Turn 2"
    finally:
        await mgr.close_all()


@pytest.mark.asyncio
async def test_aborted_stream_discards_dirty_session_and_reseeds(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    spawned_conns: list[_FakeConn] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _FakeConn(client, session_id=f"sess-{len(spawned_conns) + 1}")
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=True,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-abort")
    try:
        with scoped_session_id("conv-abort"):
            stream = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Aborted turn"}],
                stream=True,
            )
            # Pull only the initial assistant role chunk, then abort early
            first_chunk = await stream.__anext__()
            assert first_chunk.choices[0].delta.role == "assistant"
            await stream.close()
            assert spawned_conns[0].closed_sessions == ["sess-1"]

            # Next turn cleanly spawns sess-2
            comp = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Fresh turn"}],
                stream=False,
            )
            assert comp.choices[0].message.content == "Hello from agy!"
            assert len(spawned_conns) == 2
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_agy_acp_client_permissions_and_extensions(tmp_path) -> None:
    client = _AgyAcpClient(cwd=str(tmp_path))
    options = [
        PermissionOption(
            option_id="allow_once",
            name="Allow once",
            kind="allow_once",
        ),
        PermissionOption(
            option_id="reject_once",
            name="Reject",
            kind="reject_once",
        ),
    ]

    # Safe workspace command is approved with allow_once
    safe_resp = await client.request_permission(
        options=options,
        session_id="sess-1",
        tool_call={
            "toolCallId": "tc-safe",
            "title": "run_command",
            "kind": "execute",
            "rawInput": {"CommandLine": "ls -la"},
        },
    )
    assert getattr(safe_resp.outcome, "outcome", None) == "selected"
    assert getattr(safe_resp.outcome, "option_id", None) == "allow_once"

    # Hard-blocked destructive command (PascalCase CommandLine) is cancelled
    blocked_resp = await client.request_permission(
        options=options,
        session_id="sess-1",
        tool_call={
            "toolCallId": "tc-danger",
            "title": "run_command",
            "kind": "execute",
            "rawInput": {"CommandLine": "rm -rf /"},
        },
    )
    assert getattr(blocked_resp.outcome, "outcome", None) == "cancelled"

    # Out-of-workspace path (agy PascalCase Path) is also hard-blocked
    outside_resp = await client.request_permission(
        options=options,
        session_id="sess-1",
        tool_call={
            "toolCallId": "tc-outside",
            "title": "write_file",
            "kind": "edit",
            "rawInput": {"Path": "/etc/passwd"},
        },
    )
    assert getattr(outside_resp.outcome, "outcome", None) == "cancelled"

    # Extension notification is ignored cleanly; unknown method raises -32601
    await client.ext_notification("antigravity/ping", {"ok": True})
    with pytest.raises(RequestError) as exc_info:
        await client.ext_method("antigravity/unknown", {})
    assert exc_info.value.code == -32601


def test_build_acp_process_env_strips_parent_antigravity_ipc_vars() -> None:
    from qwenpaw.agents.acp.node_runtime import build_acp_process_env

    raw = {
        "PATH": "/usr/bin",
        "HOME": "/home/user",
        "ANTIGRAVITY_APP_DATA_DIR": "/home/user/.gemini/antigravity-cli",
        "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:42424",
        "ANTIGRAVITY_CSRF_TOKEN": "secret-token",
        "ANTIGRAVITY_AGENT": "1",
        "ANTIGRAVITY_CUSTOM_OVERRIDE": "keep-me",
    }
    cleaned = build_acp_process_env(
        raw,
        preserve_keys={"ANTIGRAVITY_CUSTOM_OVERRIDE"},
    )
    assert (
        cleaned["ANTIGRAVITY_APP_DATA_DIR"]
        == "/home/user/.gemini/antigravity-cli"
    )
    assert cleaned["ANTIGRAVITY_CUSTOM_OVERRIDE"] == "keep-me"
    assert "ANTIGRAVITY_LS_ADDRESS" not in cleaned
    assert "ANTIGRAVITY_CSRF_TOKEN" not in cleaned
    assert "ANTIGRAVITY_AGENT" not in cleaned


def test_prompt_blocks_inlines_local_file_image_uri(tmp_path) -> None:
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    blocks = [
        {
            "type": "resource_link",
            "uri": img_file.as_uri(),
            "name": "sample.png",
        },
    ]
    models = prompt_blocks_to_acp_models(blocks)
    assert len(models) == 1
    assert models[0].type == "image"
    assert models[0].mime_type == "image/png"


@pytest.mark.asyncio
async def test_fetch_models_raises_when_probe_not_ready(monkeypatch) -> None:
    from qwenpaw.providers.agy_acp_model import AgyAcpError

    failed_probe = AgyAcpProbeStatus(
        cli_available=False,
        ready=False,
        error="agy not installed",
    )
    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_provider.probe_agy_acp",
        AsyncMock(return_value=failed_probe),
    )
    with pytest.raises(AgyAcpError, match="agy not installed"):
        await PROVIDER_AGY_ACP.fetch_models()


@pytest.mark.asyncio
async def test_plugin_sdk_ownership_accepts_agy_acp_provider() -> None:
    from qwenpaw.plugins._models import ModelLease

    lease = ModelLease()
    lease.before_create(PROVIDER_AGY_ACP)
    model = PROVIDER_AGY_ACP.get_chat_model_instance("gemini-4-carbon-medium")
    lease.capture(model)
    await lease.close()


@pytest.mark.asyncio
async def test_cumulative_usage_reports_per_turn_delta_and_aclose(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    class _UsageConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            await super().prompt(session_id=session_id, prompt=prompt)
            turn = len(self.prompt_calls)
            # Simulate cumulative session token counters across turns
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=100 * turn,
                    output_tokens=25 * turn,
                    cached_read_tokens=10 * turn,
                ),
            )

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _UsageConn(client, session_id="sess-usage")
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-usage")
    try:
        with scoped_session_id("conv-usage"):
            m1 = [{"role": "user", "content": "T1"}]
            c1 = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=m1,
                stream=False,
            )
            assert c1.usage is not None
            assert c1.usage.prompt_tokens == 100
            assert c1.usage.completion_tokens == 25

            m2 = m1 + [
                {"role": "assistant", "content": "Hello from agy!"},
                {"role": "user", "content": "T2"},
            ]
            c2 = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=m2,
                stream=False,
            )
            assert c2.usage is not None
            assert c2.usage.prompt_tokens == 100
            assert c2.usage.completion_tokens == 25

            # Also verify .aclose() on unconsumed stream
            s = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=m2,
                stream=True,
            )
            await s.aclose()
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_agy_acp_session_manager_recycles_on_auth_fingerprint_change(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    spawned_conns: list[_FakeConn] = []
    spawned_procs: list[Any] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _FakeConn(client, session_id=f"sess-{len(spawned_conns) + 1}")
        proc = SimpleNamespace(pid=None, returncode=None)
        spawned_conns.append(conn)
        spawned_procs.append(proc)
        yield conn, proc
        proc.returncode = 0

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    current_fp = "agy:acct1"
    mgr = AgyAcpSessionManager(
        binary=str(fake_bin),
        auth_fingerprint=lambda: current_fp,
    )
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-switch")
    try:
        with scoped_session_id("conv-switch"):
            m1 = [{"role": "user", "content": "Hello 1"}]
            await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=m1,
                stream=False,
            )
            assert len(spawned_conns) == 1

            # Same account reuses sess-1 via ship_tail.
            m2 = m1 + [
                {"role": "assistant", "content": "Hello from agy!"},
                {"role": "user", "content": "Follow up"},
            ]
            await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=m2,
                stream=False,
            )
            assert len(spawned_conns) == 1
            assert len(spawned_conns[0].prompt_calls) == 2

            # Switched account recycles sess-1 and seeds full history.
            current_fp = "agy:acct2"
            m3 = m2 + [
                {"role": "assistant", "content": "Hello from agy!"},
                {"role": "user", "content": "After switch"},
            ]
            await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=m3,
                stream=False,
            )
            assert len(spawned_conns) == 2
            assert spawned_conns[0].closed_sessions == ["sess-1"]
            assert spawned_procs[0].returncode == 0
            seeded_text = "\n".join(
                block.text for block in spawned_conns[1].prompt_calls[0][1]
            )
            assert "Hello 1" in seeded_text
            assert "After switch" in seeded_text
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_turn_idle_timeout_resets_on_activity_and_times_out_on_silence(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model._resolve_turn_timeout",
        lambda: 0.15,
    )
    should_hang = False

    class _IdleConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            self.prompt_calls.append((session_id, prompt))
            if not should_hang:
                for idx in range(4):
                    await asyncio.sleep(0.06)
                    if idx % 2 == 0:
                        await self.client.session_update(
                            session_id,
                            AgentThoughtChunk(
                                session_update="agent_thought_chunk",
                                content=TextContentBlock(
                                    type="text",
                                    text=f"step-{idx}",
                                ),
                            ),
                        )
                    else:
                        await self.client.session_update(
                            session_id,
                            ToolCallProgress(
                                session_update="tool_call_update",
                                tool_call_id=f"tc-{idx}",
                                status="completed",
                            ),
                        )
                await self.client.session_update(
                    session_id,
                    AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=TextContentBlock(type="text", text="done"),
                    ),
                )
                return SimpleNamespace(stop_reason="end_turn")
            await asyncio.sleep(0.35)
            return SimpleNamespace(stop_reason="end_turn")

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _IdleConn(client, session_id="sess-idle")
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-idle")
    try:
        with scoped_session_id("conv-idle"):
            comp = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Active multi-step"}],
                stream=False,
            )
            assert comp.choices[0].message.content == "done"

            should_hang = True
            with pytest.raises(AgyAcpTimeoutError) as exc_info:
                await model.client.chat.completions.create(
                    model="gemini-4-carbon-medium",
                    messages=[
                        {"role": "user", "content": "Active multi-step"},
                        {"role": "assistant", "content": "done"},
                        {"role": "user", "content": "Silent hang"},
                    ],
                    stream=False,
                )
            assert isinstance(exc_info.value, AgyAcpError)
            assert isinstance(exc_info.value, TimeoutError)
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_agy_acp_errors_classify_for_retry_and_fallback(
    tmp_path,
    monkeypatch,
) -> None:
    d_timeout = classify_model_error(
        AgyAcpTimeoutError("agy acp turn timed out after 300s"),
    )
    assert d_timeout.kind == "transient"
    assert d_timeout.retryable is True
    assert d_timeout.fallback_eligible is True

    d_conn = classify_model_error(
        AgyAcpConnectionError("Failed to start agy acp session: EOF"),
    )
    assert d_conn.kind == "transient"
    assert d_conn.retryable is True
    assert d_conn.fallback_eligible is True

    d_missing = classify_model_error(
        AgyAcpError("Antigravity CLI ('agy') not found on PATH."),
    )
    assert d_missing.retryable is False

    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model._resolve_turn_timeout",
        lambda: 0.05,
    )

    class _ThinkingTimeoutConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            self.prompt_calls.append((session_id, prompt))
            await self.client.session_update(
                session_id,
                AgentThoughtChunk(
                    session_update="agent_thought_chunk",
                    content=TextContentBlock(
                        type="text",
                        text="thinking before stall",
                    ),
                ),
            )
            await asyncio.sleep(0.20)
            return SimpleNamespace(stop_reason="end_turn")

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _ThinkingTimeoutConn(client, session_id="sess-fb")
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    class _BackupModel(ChatModelBase):
        def __init__(self) -> None:
            super().__init__(
                credential=None,
                model="backup-model",
                parameters=ChatModelBase.Parameters(),
                stream=True,
                context_size=32_768,
            )

        async def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
            async def _gen():
                yield ChatResponse(
                    content=[{"type": "text", "text": "backup-ok"}],
                    is_last=True,
                )

            return _gen()

        async def generate_structured_output(self, *_a: Any, **_kw: Any):
            raise NotImplementedError

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    primary = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=True,
        session_manager=mgr,
    )
    fb_model = FallbackChatModel([primary, _BackupModel()])

    tok_agent = _current_agent_id.set("agent-fb")
    try:
        with scoped_session_id("conv-fb"):
            resp = await fb_model(
                messages=[
                    Msg(
                        name="user",
                        content=[{"type": "text", "text": "hello"}],
                        role="user",
                    ),
                ],
                tools=[],
            )
            chunks = [chunk async for chunk in resp]
            assert any(
                b.get("text") == "backup-ok"
                for c in chunks
                for b in c.content
                if isinstance(b, dict)
            )
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_auxiliary_summary_does_not_evict_or_block_main_conversation(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    turn1_entered = asyncio.Event()
    release_turn1 = asyncio.Event()
    spawned_conns: list[Any] = []

    class _ConcurrentAuxConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            self.prompt_calls.append((session_id, prompt))
            text = "\n".join(getattr(b, "text", "") for b in prompt)
            if "Main persona" in text and len(self.prompt_calls) == 1:
                turn1_entered.set()
                await release_turn1.wait()
            await self.client.session_update(
                session_id,
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(
                        type="text",
                        text=f"reply:{session_id}:{len(self.prompt_calls)}",
                    ),
                ),
            )
            return SimpleNamespace(stop_reason="end_turn")

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _ConcurrentAuxConn(
            client,
            session_id=f"sess-{len(spawned_conns) + 1}",
        )
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("default")
    try:
        with scoped_session_id("wa-1"):
            main_t1_msgs = [
                {"role": "system", "content": "Main persona"},
                {"role": "user", "content": "Hello"},
            ]
            t1 = asyncio.create_task(
                model.client.chat.completions.create(
                    model="gemini-4-carbon-medium",
                    messages=main_t1_msgs,
                    stream=False,
                ),
            )
            await turn1_entered.wait()

            # Summary call under same (agent_id, session_id) must not block.
            summary_comp = await asyncio.wait_for(
                model.client.chat.completions.create(
                    model="gemini-4-carbon-medium",
                    messages=[
                        {
                            "role": "system",
                            "content": "Summarize archived context",
                        },
                        {"role": "user", "content": "Turn history..."},
                    ],
                    stream=False,
                ),
                timeout=1.0,
            )
            assert "reply:sess-2:1" == summary_comp.choices[0].message.content

            release_turn1.set()
            r1 = await t1
            assert r1.choices[0].message.content == "reply:sess-1:1"

            # Turn 2 of main chat reuses sess-1 via ship_tail (no reseed).
            main_t2_msgs = main_t1_msgs + [
                {"role": "assistant", "content": "reply:sess-1:1"},
                {"role": "user", "content": "Second main turn"},
            ]
            r2 = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=main_t2_msgs,
                stream=False,
            )
            assert r2.choices[0].message.content == "reply:sess-1:2"
            assert len(spawned_conns) == 2
            assert len(spawned_conns[0].prompt_calls) == 2
            assert spawned_conns[0].closed_sessions == []
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_skip_guardian_passes_dangerously_skip_permissions_flag(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    captured_args: list[tuple[Any, ...]] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *args: Any, **_kwargs: Any):
        captured_args.append(args)
        conn = _FakeConn(client, session_id=f"sess-{len(captured_args)}")
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-perm-check")
    try:
        monkeypatch.delenv("QWENPAW_AGY_SKIP_GUARDIAN", raising=False)
        monkeypatch.delenv("COPAW_ACPX_SKIP_GUARDIAN", raising=False)
        with scoped_session_id("conv-no-skip"):
            await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
            )
        assert "--dangerously-skip-permissions" not in captured_args[0]

        monkeypatch.setenv("COPAW_ACPX_SKIP_GUARDIAN", "1")
        with scoped_session_id("conv-with-skip"):
            await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
            )
        assert "--dangerously-skip-permissions" in captured_args[1]
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_background_in_progress_tool_triggers_wait_reminder(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    class _BgToolConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            self.prompt_calls.append((session_id, prompt))
            if len(self.prompt_calls) == 1:
                await self.client.session_update(
                    session_id,
                    ToolCallStart(
                        session_update="tool_call",
                        tool_call_id="bg-1",
                        title="run_command",
                        status="in_progress",
                        raw_input={"CommandLine": "pytest"},
                    ),
                )
                return SimpleNamespace(stop_reason="end_turn")

            await self.client.session_update(
                session_id,
                ToolCallProgress(
                    session_update="tool_call_update",
                    tool_call_id="bg-1",
                    status="completed",
                ),
            )
            await self.client.session_update(
                session_id,
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(
                        type="text",
                        text="All tests passed",
                    ),
                ),
            )
            return SimpleNamespace(stop_reason="end_turn")

    spawned_conns: list[_BgToolConn] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _BgToolConn(client, session_id="sess-bg")
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-bg")
    try:
        with scoped_session_id("conv-bg"):
            comp = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Run pytest"}],
                stream=False,
            )
            assert comp.choices[0].message.content == "All tests passed"
            assert len(spawned_conns[0].prompt_calls) == 2
            reminder_text = spawned_conns[0].prompt_calls[1][1][0].text
            assert "still running in the background" in reminder_text
            assert "pytest" in reminder_text
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_cancelled_stream_exits_promptly_under_retry_cleanup_budget(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    prompt_started = asyncio.Event()

    class _HungCancelConn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            self.prompt_calls.append((session_id, prompt))
            prompt_started.set()
            await asyncio.Event().wait()
            return SimpleNamespace(stop_reason="end_turn")

        async def close_session(self, *, session_id: str) -> None:
            await asyncio.sleep(5.0)
            self.closed_sessions.append(session_id)

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _HungCancelConn(client, session_id="sess-hung")
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="gemini-4-carbon-medium",
        stream=True,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-cancel")
    try:
        with scoped_session_id("conv-cancel"):
            stream = await model.client.chat.completions.create(
                model="gemini-4-carbon-medium",
                messages=[{"role": "user", "content": "Hang forever"}],
                stream=True,
            )
            first_chunk = await stream.__anext__()
            assert first_chunk.choices[0].delta.role == "assistant"

            next_task = asyncio.create_task(stream.__anext__())
            await prompt_started.wait()
            t0 = time.monotonic()
            next_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await next_task
            elapsed = time.monotonic() - t0
            assert elapsed < 0.3

            locked_any = any(lock.locked() for lock in mgr._key_locks.values())
            assert not locked_any
            await asyncio.sleep(0.05)
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()


@pytest.mark.asyncio
async def test_colon_model_id_normalizes_to_hyphen_and_effort(
    tmp_path,
    monkeypatch,
) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    spawned_conns: list[_FakeConn] = []

    @asynccontextmanager
    async def _fake_spawn(client: Any, *_args: Any, **_kwargs: Any):
        conn = _FakeConn(client, session_id="sess-norm")
        spawned_conns.append(conn)
        proc = SimpleNamespace(pid=None, returncode=None)
        yield conn, proc

    monkeypatch.setattr(
        "qwenpaw.providers.agy_acp_model.spawn_agent_process",
        _fake_spawn,
    )

    mgr = AgyAcpSessionManager(binary=str(fake_bin))
    model = AgyAcpChatModel(
        model_name="claude-opus-5-5:low",
        stream=False,
        session_manager=mgr,
    )

    tok_agent = _current_agent_id.set("agent-norm")
    try:
        with scoped_session_id("conv-norm"):
            comp = await model.client.chat.completions.create(
                model="claude-opus-5-5:low",
                messages=[{"role": "user", "content": "Hello"}],
                stream=False,
            )
            assert comp.choices[0].message.content == "Hello from agy!"
            assert spawned_conns[0].set_model_calls == [
                ("sess-norm", "claude-opus-5-5-low"),
            ]
            assert spawned_conns[0].set_config_calls == [
                ("sess-norm", "thought_level", "low"),
            ]
    finally:
        _current_agent_id.reset(tok_agent)
        await mgr.close_all()
