# -*- coding: utf-8 -*-
"""Tests for feeding third-party agent turns to auto-memory."""

# pylint: disable=protected-access

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from agentscope.message import Msg

from qwenpaw.app.chats.session import SafeJSONSession
from qwenpaw.harnesses.base import HarnessAdapter
from qwenpaw.harnesses.events import (
    HarnessAttachment,
    HarnessEvent,
    HarnessEventKind,
    HarnessProvider,
)
from qwenpaw.harnesses.memory import HarnessMemoryFeed
from qwenpaw.harnesses.runtime import HarnessRuntime
from qwenpaw.schemas import AgentRequest, Message, Role, TextContent


class FakeMemoryManager:
    """Record what auto-memory is asked to store."""

    def __init__(self, interval: int = 2) -> None:
        self.interval = interval
        self.submitted: list[dict[str, Any]] = []
        self.fail = False

    def get_auto_memory_interval(self) -> int:
        """Return the configured number of turns per batch."""
        return self.interval

    def submit_auto_memory(self, messages: list, **kwargs: Any) -> str:
        """Record one submitted batch."""
        if self.fail:
            raise RuntimeError("Auto-memory worker is shutting down")
        self.submitted.append({"messages": messages, **kwargs})
        return f"task_{len(self.submitted)}"


class DeferringMemoryManager(FakeMemoryManager):
    """A manager that can write work down for the next instance."""

    def __init__(self, interval: int = 2, accepts: bool = True) -> None:
        super().__init__(interval)
        self.accepts = accepts
        self.deferred: list[dict[str, Any]] = []

    async def defer_auto_memory(self, messages: list, **kwargs: Any) -> bool:
        """Record one batch left for the next instance."""
        if not self.accepts:
            return False
        self.deferred.append({"messages": messages, **kwargs})
        return True


class FakeWorkspace:
    """The part of a workspace the feed reads."""

    def __init__(self, manager: Any) -> None:
        self.memory_manager = manager


def _turn(text: str) -> list[dict[str, Any]]:
    # As the session bridge stores them: dumped messages.
    return [
        Msg(
            name=role,
            role=role,
            content=[{"type": "text", "text": content}],
        ).model_dump(mode="json")
        for role, content in (("user", text), ("assistant", f"re: {text}"))
    ]


def _texts(batch: dict[str, Any]) -> list[str]:
    return [message.get_text_content() for message in batch["messages"]]


async def test_turns_are_submitted_when_the_interval_is_reached() -> None:
    manager = FakeMemoryManager(interval=2)
    feed = HarnessMemoryFeed(FakeWorkspace(manager))

    await feed.add_turn("chat-1", _turn("one"))
    assert manager.submitted == []

    await feed.add_turn("chat-1", _turn("two"))

    (batch,) = manager.submitted
    assert batch["session_id"] == "chat-1"
    assert batch["trigger"] == "harness"
    assert _texts(batch) == ["one", "re: one", "two", "re: two"]

    # The batch was handed over: the next turn starts a new one.
    await feed.add_turn("chat-1", _turn("three"))
    assert len(manager.submitted) == 1


async def test_interval_counts_turns_across_sessions() -> None:
    # A worker agent gets one task per session and would never reach the
    # interval inside any single one.
    manager = FakeMemoryManager(interval=2)
    feed = HarnessMemoryFeed(FakeWorkspace(manager))

    await feed.add_turn("task-a", _turn("a"))
    await feed.add_turn("task-b", _turn("b"))

    assert [batch["session_id"] for batch in manager.submitted] == [
        "task-a",
        "task-b",
    ]
    assert _texts(manager.submitted[1]) == ["b", "re: b"]


async def test_a_disabled_interval_submits_nothing() -> None:
    manager = FakeMemoryManager(interval=0)
    feed = HarnessMemoryFeed(FakeWorkspace(manager))

    await feed.add_turn("chat-1", _turn("one"))
    feed.flush()

    assert manager.submitted == []


async def test_flush_submits_what_is_waiting() -> None:
    manager = FakeMemoryManager(interval=5)
    feed = HarnessMemoryFeed(FakeWorkspace(manager))
    await feed.add_turn("chat-1", _turn("one"))

    feed.flush()
    feed.flush()

    assert len(manager.submitted) == 1


async def test_a_stopping_agent_leaves_its_turns_for_the_next_one() -> None:
    # Auto-memory is a model call; one started while the agent stops would
    # be cut short and the turns lost.
    manager = DeferringMemoryManager(interval=5)
    feed = HarnessMemoryFeed(FakeWorkspace(manager))
    await feed.add_turn("chat-1", _turn("one"))
    await feed.add_turn("chat-2", _turn("two"))

    await feed.hand_over()
    await feed.hand_over()

    assert manager.submitted == []
    assert [batch["session_id"] for batch in manager.deferred] == [
        "chat-1",
        "chat-2",
    ]
    assert {batch["trigger"] for batch in manager.deferred} == {"harness"}
    assert _texts(manager.deferred[0]) == ["one", "re: one"]


async def test_turns_that_cannot_be_left_are_submitted_instead() -> None:
    for manager in (
        DeferringMemoryManager(interval=5, accepts=False),
        FakeMemoryManager(interval=5),
    ):
        feed = HarnessMemoryFeed(FakeWorkspace(manager))
        await feed.add_turn("chat-1", _turn("one"))

        await feed.hand_over()

        assert len(manager.submitted) == 1


async def test_a_refused_batch_does_not_raise() -> None:
    manager = FakeMemoryManager(interval=1)
    manager.fail = True
    feed = HarnessMemoryFeed(FakeWorkspace(manager))

    await feed.add_turn("chat-1", _turn("one"))

    assert manager.submitted == []


async def test_a_workspace_without_memory_is_ignored() -> None:
    feed = HarnessMemoryFeed(None)

    await feed.add_turn("chat-1", _turn("one"))
    feed.flush()


class _Adapter(HarnessAdapter):
    """Answer every turn with one line."""

    async def status(self) -> HarnessProvider:
        return HarnessProvider(id="codex", name="Codex", available=True)

    async def start_login(self, device_code: bool = False) -> dict:
        return {}

    async def logout(self) -> None:
        return None

    async def run_turn(  # pylint: disable=invalid-overridden-method
        self,
        *,
        session_id: str,
        prompt: str,
        cwd: Path,
        settings: dict,
        attachments: list[HarnessAttachment] | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        yield HarnessEvent(kind=HarnessEventKind.TEXT_DELTA, text="Fixed")
        yield HarnessEvent(kind=HarnessEventKind.COMPLETED)

    async def run_command(self, **_kwargs: Any) -> list[HarnessEvent]:
        return [
            HarnessEvent(kind=HarnessEventKind.TEXT_DELTA, text="Compacted"),
            HarnessEvent(kind=HarnessEventKind.COMPLETED),
        ]

    async def stop(self) -> None:
        return None


def _request(text: str) -> AgentRequest:
    return AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[Message(role=Role.USER, content=[TextContent(text=text)])],
    )


async def _run(runtime: HarnessRuntime, tmp_path: Path, text: str) -> None:
    async for _ in runtime.stream(
        backend="codex",
        request=_request(text),
        cwd=tmp_path.resolve(),
    ):
        pass


async def test_runtime_feeds_stored_turns_but_not_commands(
    tmp_path: Path,
) -> None:
    manager = FakeMemoryManager(interval=1)
    runtime = HarnessRuntime(tmp_path, SafeJSONSession(str(tmp_path)))
    runtime._memory_feed = HarnessMemoryFeed(FakeWorkspace(manager))
    runtime._adapters["codex"] = _Adapter()

    await _run(runtime, tmp_path, "Fix it")
    await _run(runtime, tmp_path, "/compact")

    (batch,) = manager.submitted
    assert batch["session_id"] == "chat-1"
    assert _texts(batch) == ["Fix it", "Fixed"]
    assert [message.role for message in batch["messages"]] == [
        "user",
        "assistant",
    ]


async def test_runtime_hands_over_waiting_turns_on_request(
    tmp_path: Path,
) -> None:
    # The workspace asks for this before it stops the memory manager.
    manager = DeferringMemoryManager(interval=5)
    runtime = HarnessRuntime(tmp_path, SafeJSONSession(str(tmp_path)))
    runtime._memory_feed = HarnessMemoryFeed(FakeWorkspace(manager))
    runtime._adapters["codex"] = _Adapter()
    await _run(runtime, tmp_path, "Fix it")
    assert manager.submitted == []

    await runtime.hand_over_memory()

    assert manager.submitted == []
    assert len(manager.deferred) == 1
