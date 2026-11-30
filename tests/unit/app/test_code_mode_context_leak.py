# -*- coding: utf-8 -*-
"""Regression tests for code-mode ContextVar leaks across background tasks."""

from __future__ import annotations

import asyncio
import contextvars
import json
from types import SimpleNamespace
from typing import Any

import pytest
from agentscope.message import TextBlock, ToolCallBlock
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.state import AgentState
from agentscope.tool import ToolBase, ToolChunk, Toolkit

from qwenpaw.app.channels.unified_queue_manager import UnifiedQueueManager
from qwenpaw.app.routers import console as console_router
from qwenpaw.app.task_wake import WakeTarget, schedule_wake
from qwenpaw.config.context import current_script_tool_call
from qwenpaw.modes.coding.code_mode import (
    CodeModeTool,
    CodeModeToolkit,
    _execution_toolkit,
)
from qwenpaw.schemas import AgentRequest, Message, Role

_OTHER_CONTEXT_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "test_other_context_var", default=None
)


class _DummyTool(ToolBase):
    name = "ask_gemini"
    description = "Dummy tool representing a single-tool execution toolkit."
    input_schema = {"type": "object", "properties": {}}

    async def check_permissions(self, input_data=None, context=None):
        del input_data, context
        return PermissionDecision(behavior=PermissionBehavior.ALLOW)

    async def call(self) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text="dummy")])


class _NoSubprocessCodeModeTool(CodeModeTool):
    """CodeModeTool subclass that returns directly without spawning a worker."""

    async def check_permissions(self, input_data=None, context=None):
        del input_data, context
        return PermissionDecision(behavior=PermissionBehavior.ALLOW)

    async def call(self, code: str, _agent_state: AgentState) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=f"ran:{code}")])


class _ContextProbeLabel(str):
    """String subclass that captures ContextVars when formatted by callbacks."""

    def __new__(cls, text: str, sink: dict[str, Any]):
        obj = super().__new__(cls, text)
        obj._sink = sink
        return obj

    def _record(self) -> None:
        self._sink["toolkit"] = _execution_toolkit.get()
        self._sink["script_call"] = current_script_tool_call.get()
        self._sink["other"] = _OTHER_CONTEXT_VAR.get()

    def __str__(self) -> str:
        self._record()
        return super().__str__()

    def __format__(self, format_spec: str) -> str:
        self._record()
        return super().__format__(format_spec)


class _FakeChannel:
    channel = "whatsapp"

    def build_agent_request_from_user_content(self, **kwargs: Any) -> Any:
        return AgentRequest(
            session_id=kwargs["session_id"],
            user_id=kwargs["sender_id"],
            channel=kwargs["channel_id"],
            input=[Message(role=Role.USER, content=kwargs["content_parts"])],
        )


class _FakeChatManager:
    async def get_or_create_chat(
        self,
        session_id: str,
        user_id: str,
        channel: str,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del user_id, channel, kwargs
        return SimpleNamespace(id=f"chat:{session_id}", meta={})

    async def mark_chat_finished(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _IdleTracker:
    async def get_status(self, _chat_id: str) -> str:
        return "idle"


class _RecordingChannelManager:
    def __init__(self, done: asyncio.Event) -> None:
        self._channel = _FakeChannel()
        self._done = done
        self.observed: dict[str, Any] = {}
        self.enqueued: list[tuple[str, Any]] = []

    async def get_channel(self, name: str) -> Any:
        return self._channel if name == self._channel.channel else None

    def enqueue(self, channel_id: str, payload: Any) -> None:
        self.observed["toolkit"] = _execution_toolkit.get()
        self.observed["script_call"] = current_script_tool_call.get()
        self.observed["other"] = _OTHER_CONTEXT_VAR.get()
        self.enqueued.append((channel_id, payload))
        self._done.set()


class _FakeAgentManager:
    def __init__(self, workspaces: dict[str, Any]) -> None:
        self._workspaces = workspaces

    async def get_agent(self, agent_id: str) -> Any:
        return self._workspaces[agent_id]


@pytest.mark.asyncio
async def test_schedule_wake_detaches_code_mode_context() -> None:
    done = asyncio.Event()
    channels = _RecordingChannelManager(done)
    workspace = SimpleNamespace(
        channel_manager=channels,
        chat_manager=_FakeChatManager(),
        task_tracker=_IdleTracker(),
    )
    manager = _FakeAgentManager({"default": workspace})
    target = WakeTarget(
        agent_id="default",
        session_id="whatsapp:dm:1",
        user_id="1",
        channel="whatsapp",
    )

    polluted_toolkit = Toolkit(tools=[_DummyTool()])
    tok_tk = _execution_toolkit.set(polluted_toolkit)
    tok_sc = current_script_tool_call.set(True)
    tok_other = _OTHER_CONTEXT_VAR.set("keep-me")
    try:
        schedule_wake(manager, target, "background task finished")
        # Caller context itself must remain intact.
        assert _execution_toolkit.get() is polluted_toolkit
        assert current_script_tool_call.get() is True
    finally:
        _OTHER_CONTEXT_VAR.reset(tok_other)
        current_script_tool_call.reset(tok_sc)
        _execution_toolkit.reset(tok_tk)

    await asyncio.wait_for(done.wait(), timeout=2.0)
    assert channels.observed["toolkit"] is None
    assert channels.observed["script_call"] is False
    assert channels.observed["other"] == "keep-me"


@pytest.mark.asyncio
async def test_unified_queue_manager_consumer_detaches_code_mode_context() -> None:
    consumed = asyncio.Event()
    observed: dict[str, Any] = {}
    catalog = Toolkit(tools=[_DummyTool()])
    code_toolkit = CodeModeToolkit(_NoSubprocessCodeModeTool(catalog))

    async def consumer(
        queue: asyncio.Queue,
        _channel_id: str,
        _session_id: str,
        _priority: int,
    ) -> None:
        item = await queue.get()
        try:
            observed["item"] = item
            observed["toolkit"] = _execution_toolkit.get()
            observed["script_call"] = current_script_tool_call.get()
            observed["other"] = _OTHER_CONTEXT_VAR.get()
            call = ToolCallBlock(
                id="call-1",
                name="run_code",
                input=json.dumps({"code": "1 + 1"}),
            )
            chunks = [
                chunk async for chunk in code_toolkit.call_tool(call, AgentState())
            ]
            observed["chunks"] = chunks
        finally:
            queue.task_done()
            consumed.set()

    queue_mgr = UnifiedQueueManager(consumer_fn=consumer)
    polluted_toolkit = Toolkit(tools=[_DummyTool()])
    tok_tk = _execution_toolkit.set(polluted_toolkit)
    tok_sc = current_script_tool_call.set(True)
    tok_other = _OTHER_CONTEXT_VAR.set("keep-me")
    try:
        await queue_mgr.enqueue("whatsapp", "whatsapp:dm:1", 20, "wake-msg")
        await asyncio.wait_for(consumed.wait(), timeout=2.0)
    finally:
        _OTHER_CONTEXT_VAR.reset(tok_other)
        current_script_tool_call.reset(tok_sc)
        _execution_toolkit.reset(tok_tk)
        await queue_mgr.stop_all()

    assert observed["item"] == "wake-msg"
    assert observed["toolkit"] is None
    assert observed["script_call"] is False
    assert observed["other"] == "keep-me"
    assert any("ran:1 + 1" in str(chunk) for chunk in observed["chunks"])


@pytest.mark.asyncio
async def test_submit_background_coroutine_task_detaches_run_and_notify() -> None:
    run_observed: dict[str, Any] = {}
    callback_observed: dict[str, Any] = {}
    wake_done = asyncio.Event()
    channels = _RecordingChannelManager(wake_done)
    workspace = SimpleNamespace(
        channel_manager=channels,
        chat_manager=_FakeChatManager(),
        task_tracker=_IdleTracker(),
    )
    manager = _FakeAgentManager({"default": workspace})
    target = WakeTarget(
        agent_id="default",
        session_id="whatsapp:dm:2",
        user_id="2",
        channel="whatsapp",
    )

    async def _coro_factory() -> tuple[str, bool]:
        run_observed["toolkit"] = _execution_toolkit.get()
        run_observed["script_call"] = current_script_tool_call.get()
        run_observed["other"] = _OTHER_CONTEXT_VAR.get()
        return "mcp result", False

    polluted_toolkit = Toolkit(tools=[_DummyTool()])
    tok_tk = _execution_toolkit.set(polluted_toolkit)
    tok_sc = current_script_tool_call.set(True)
    tok_other = _OTHER_CONTEXT_VAR.set("keep-me")
    task_id = ""
    try:
        submission = await console_router.submit_background_coroutine_task(
            _coro_factory,
            worker_label=_ContextProbeLabel("ask_gemini", callback_observed),
            session_id="gem_test",
            timeout_seconds=30,
            wake_target=target,
            agent_manager=manager,
        )
        task_id = submission["task_id"]
    finally:
        _OTHER_CONTEXT_VAR.reset(tok_other)
        current_script_tool_call.reset(tok_sc)
        _execution_toolkit.reset(tok_tk)

    try:
        await asyncio.wait_for(wake_done.wait(), timeout=2.0)
    finally:
        console_router._bg_tasks.pop(task_id, None)

    assert run_observed == {
        "toolkit": None,
        "script_call": False,
        "other": "keep-me",
    }
    assert callback_observed == {
        "toolkit": None,
        "script_call": False,
        "other": "keep-me",
    }
    assert channels.observed == {
        "toolkit": None,
        "script_call": False,
        "other": "keep-me",
    }


@pytest.mark.asyncio
async def test_post_console_chat_task_detaches_run_and_notify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_observed: dict[str, Any] = {}
    callback_observed: dict[str, Any] = {}
    wake_done = asyncio.Event()

    class _FakeConsoleChannel:
        channel = "console"

        def resolve_session_id(
            self,
            *,
            sender_id: str,
            channel_meta: dict[str, Any],
        ) -> str:
            return str(channel_meta.get("session_id") or f"console:{sender_id}")

        async def stream_one(self, _payload: dict[str, Any]):
            yield 'data: {"type":"message","output":[{"type":"message","content":[{"type":"text","text":"done"}]}]}\n\n'

    class _FakeWorkerTracker:
        async def attach_or_start(
            self,
            _chat_id: str,
            _payload: dict[str, Any],
            stream_fn: Any,
            **_kwargs: Any,
        ) -> tuple[asyncio.Queue, bool]:
            queue: asyncio.Queue = asyncio.Queue()
            async for item in stream_fn(_payload):
                await queue.put(item)
            await queue.put(None)
            return queue, True

        async def stream_from_queue(
            self,
            queue: asyncio.Queue,
            _chat_id: str,
        ):
            run_observed["toolkit"] = _execution_toolkit.get()
            run_observed["script_call"] = current_script_tool_call.get()
            run_observed["other"] = _OTHER_CONTEXT_VAR.get()
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item

        async def request_stop(self, _chat_id: str) -> None:
            return None

    class _FakeWorkerChannelManager:
        def __init__(self) -> None:
            self._console = _FakeConsoleChannel()

        async def get_channel(self, name: str) -> Any:
            return self._console if name == "console" else None

    worker_workspace = SimpleNamespace(
        agent_id=_ContextProbeLabel("coder", callback_observed),
        channel_manager=_FakeWorkerChannelManager(),
        chat_manager=_FakeChatManager(),
        task_tracker=_FakeWorkerTracker(),
    )
    submitter_channels = _RecordingChannelManager(wake_done)
    submitter_workspace = SimpleNamespace(
        agent_id="default",
        channel_manager=submitter_channels,
        chat_manager=_FakeChatManager(),
        task_tracker=_IdleTracker(),
    )
    manager = _FakeAgentManager(
        {"coder": worker_workspace, "default": submitter_workspace},
    )

    async def _fake_get_agent_for_request(_request: Any) -> Any:
        return worker_workspace

    monkeypatch.setattr(
        console_router,
        "get_agent_for_request",
        _fake_get_agent_for_request,
    )

    fake_request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(multi_agent_manager=manager)),
    )
    payload = {
        "input": [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "text", "text": "hello"}],
            },
        ],
        "session_id": "worker-sess-1",
        "user_id": "u1",
        "notify_on_finish": WakeTarget(
            agent_id="default",
            session_id="whatsapp:dm:3",
            user_id="3",
            channel="whatsapp",
        ).to_payload(),
    }

    polluted_toolkit = Toolkit(tools=[_DummyTool()])
    tok_tk = _execution_toolkit.set(polluted_toolkit)
    tok_sc = current_script_tool_call.set(True)
    tok_other = _OTHER_CONTEXT_VAR.set("keep-me")
    task_id = ""
    try:
        result = await console_router.post_console_chat_task(
            payload,
            fake_request,
        )
        task_id = result["task_id"]
    finally:
        _OTHER_CONTEXT_VAR.reset(tok_other)
        current_script_tool_call.reset(tok_sc)
        _execution_toolkit.reset(tok_tk)

    try:
        await asyncio.wait_for(wake_done.wait(), timeout=2.0)
    finally:
        console_router._bg_tasks.pop(task_id, None)

    assert run_observed == {
        "toolkit": None,
        "script_call": False,
        "other": "keep-me",
    }
    assert callback_observed == {
        "toolkit": None,
        "script_call": False,
        "other": "keep-me",
    }
    assert submitter_channels.observed == {
        "toolkit": None,
        "script_call": False,
        "other": "keep-me",
    }


@pytest.mark.asyncio
async def test_end_to_end_polluted_tool_wake_to_queue_consumer() -> None:
    """Reproduce full chain: tool -> bg task -> done cb -> wake ->
    call_soon_threadsafe -> UnifiedQueueManager consumer -> run_code."""
    consumed = asyncio.Event()
    consumer_observed: dict[str, Any] = {}
    catalog = Toolkit(tools=[_DummyTool()])
    code_toolkit = CodeModeToolkit(_NoSubprocessCodeModeTool(catalog))
    loop = asyncio.get_running_loop()

    async def consumer(
        queue: asyncio.Queue,
        _channel_id: str,
        _session_id: str,
        _priority: int,
    ) -> None:
        item = await queue.get()
        try:
            consumer_observed["toolkit"] = _execution_toolkit.get()
            consumer_observed["script_call"] = current_script_tool_call.get()
            call = ToolCallBlock(
                id="call-e2e",
                name="run_code",
                input=json.dumps({"code": "2 + 2"}),
            )
            chunks = [
                chunk async for chunk in code_toolkit.call_tool(call, AgentState())
            ]
            consumer_observed["chunks"] = chunks
            consumer_observed["payload"] = item
        finally:
            queue.task_done()
            consumed.set()

    queue_mgr = UnifiedQueueManager(consumer_fn=consumer)
    enqueue_tasks: set[asyncio.Task] = set()

    class _ThreadsafeChannelManager:
        def __init__(self) -> None:
            self._channel = _FakeChannel()

        async def get_channel(self, name: str) -> Any:
            return self._channel if name == self._channel.channel else None

        def enqueue(self, channel_id: str, payload: Any) -> None:
            def _enqueue_one() -> None:
                t = asyncio.create_task(
                    queue_mgr.enqueue(
                        channel_id,
                        payload.session_id,
                        20,
                        payload,
                    ),
                )
                enqueue_tasks.add(t)
                t.add_done_callback(enqueue_tasks.discard)

            loop.call_soon_threadsafe(_enqueue_one)

    workspace = SimpleNamespace(
        channel_manager=_ThreadsafeChannelManager(),
        chat_manager=_FakeChatManager(),
        task_tracker=_IdleTracker(),
    )
    manager = _FakeAgentManager({"default": workspace})
    target = WakeTarget(
        agent_id="default",
        session_id="whatsapp:dm:e2e",
        user_id="e2e",
        channel="whatsapp",
    )

    async def _bg_work() -> tuple[str, bool]:
        return "finished cleanly", False

    polluted_toolkit = Toolkit(tools=[_DummyTool()])
    tok_tk = _execution_toolkit.set(polluted_toolkit)
    tok_sc = current_script_tool_call.set(True)
    task_id = ""
    try:
        sub = await console_router.submit_background_coroutine_task(
            _bg_work,
            worker_label="ask_gemini",
            session_id="gem_e2e",
            timeout_seconds=30,
            wake_target=target,
            agent_manager=manager,
        )
        task_id = sub["task_id"]
    finally:
        current_script_tool_call.reset(tok_sc)
        _execution_toolkit.reset(tok_tk)

    try:
        await asyncio.wait_for(consumed.wait(), timeout=2.0)
        if enqueue_tasks:
            await asyncio.gather(*enqueue_tasks, return_exceptions=True)
    finally:
        console_router._bg_tasks.pop(task_id, None)
        await queue_mgr.stop_all()

    assert consumer_observed["toolkit"] is None
    assert consumer_observed["script_call"] is False
    assert any("ran:2 + 2" in str(chunk) for chunk in consumer_observed["chunks"])


def test_detached_context_resets_only_code_mode_vars() -> None:
    from qwenpaw.modes.coding.code_mode import detached_context

    polluted_toolkit = Toolkit(tools=[_DummyTool()])
    tok_tk = _execution_toolkit.set(polluted_toolkit)
    tok_sc = current_script_tool_call.set(True)
    tok_other = _OTHER_CONTEXT_VAR.set("keep-me")
    try:
        ctx1 = detached_context()
        ctx2 = detached_context()
        assert ctx1 is not ctx2
        # Caller context must not be modified.
        assert _execution_toolkit.get() is polluted_toolkit
        assert current_script_tool_call.get() is True
        assert _OTHER_CONTEXT_VAR.get() == "keep-me"

        assert ctx1.run(_execution_toolkit.get) is None
        assert ctx1.run(current_script_tool_call.get) is False
        assert ctx1.run(_OTHER_CONTEXT_VAR.get) == "keep-me"
    finally:
        _OTHER_CONTEXT_VAR.reset(tok_other)
        current_script_tool_call.reset(tok_sc)
        _execution_toolkit.reset(tok_tk)
