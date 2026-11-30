# -*- coding: utf-8 -*-
# pylint: disable=redefined-outer-name,protected-access,unused-argument
"""Tests for BaseMemoryManager abstract base class."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from agentscope.message import Msg, TextBlock, ToolResultState
from agentscope.tool import ToolChunk

from qwenpaw.agents.memory import base_memory_manager
from qwenpaw.constant import AUTO_MEMORY_SEARCH_BLOCK_IDS_KEY

# ---------------------------------------------------------------------------
# Concrete subclass for testing the abstract base
# ---------------------------------------------------------------------------


def _make_concrete_class():
    """Return a minimal concrete subclass of BaseMemoryManager."""
    from qwenpaw.agents.memory.base_memory_manager import (
        BaseMemoryManager,
    )

    class ConcreteMemoryManager(BaseMemoryManager):
        async def start(self):
            pass

        def get_memory_prompt(self) -> str:
            return ""

        def list_memory_tools(self):
            return []

        # Compat: older installed versions declare these as abstract too
        async def compact_tool_result(self, **_kwargs):
            pass

        async def check_context(self, **_kwargs):
            return ([], [], True)

        async def compact_memory(self, messages, **_kwargs):
            return ""

        async def summary_memory(self, messages, **_kwargs):
            return ""

        async def memory_search(self, query, **_kwargs):
            return None

        async def auto_memory(self, messages, **_kwargs):
            return ""

        def get_in_memory_memory(self, **_kwargs):
            return None

    return ConcreteMemoryManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def manager_class():
    return _make_concrete_class()


@pytest.fixture(autouse=True)
def short_unwind_window(monkeypatch):
    """A worker that never stops must not cost each test two seconds."""
    monkeypatch.setattr(
        base_memory_manager,
        "AUTO_MEMORY_WORKER_CANCEL_GRACE_SECONDS",
        0.2,
    )
    base_memory_manager._SAVED_TASKS_IN_FLIGHT.clear()
    yield
    base_memory_manager._SAVED_TASKS_IN_FLIGHT.clear()


@pytest.fixture
def manager(manager_class, tmp_path):
    return manager_class(
        working_dir=str(tmp_path),
        agent_id="test-agent",
    )


# ---------------------------------------------------------------------------
# TestBaseMemoryManagerInit
# ---------------------------------------------------------------------------


class TestBaseMemoryManagerInit:
    """P0: Initialization tests for BaseMemoryManager."""

    def test_working_dir_is_stored(self, manager, tmp_path):
        assert manager.working_dir == str(tmp_path)

    def test_agent_id_is_stored(self, manager):
        assert manager.agent_id == "test-agent"

    def test_auto_memory_task_info_starts_empty(self, manager):
        assert manager._auto_memory_task_info == {}

    def test_task_counter_starts_at_zero(self, manager):
        assert manager._task_counter == 0

    def test_auto_memory_worker_task_is_none_initially(self, manager):
        assert manager._auto_memory_worker_task is None

    async def test_close_stops_worker_before_backend(self, manager):
        manager._shutdown_auto_memory_worker = AsyncMock(return_value=True)
        manager._close_backend = AsyncMock(return_value=True)

        assert await manager.close() is True
        manager._shutdown_auto_memory_worker.assert_awaited_once_with()
        manager._close_backend.assert_awaited_once_with()


# ---------------------------------------------------------------------------
# TestBaseMemoryManagerSubmitAutoMemory
# ---------------------------------------------------------------------------


class TestBaseMemoryManagerSubmitAutoMemory:
    """P1: Tests for submit_auto_memory."""

    async def test_adds_task_info_entry(self, manager):
        """Scheduling a task creates an entry in _auto_memory_task_info."""
        msgs = [MagicMock()]
        manager.submit_auto_memory(msgs)
        assert len(manager._auto_memory_task_info) == 1
        if manager._auto_memory_worker_task:
            manager._auto_memory_worker_task.cancel()
            try:
                await manager._auto_memory_worker_task
            except (asyncio.CancelledError, Exception):
                pass

    async def test_task_starts_as_pending(self, manager):
        """New task has status 'pending'."""
        manager.submit_auto_memory([MagicMock()])
        info = list(manager._auto_memory_task_info.values())[0]
        assert info["status"] == "pending"
        if manager._auto_memory_worker_task:
            manager._auto_memory_worker_task.cancel()
            try:
                await manager._auto_memory_worker_task
            except (asyncio.CancelledError, Exception):
                pass

    async def test_counter_increments_per_task(self, manager):
        """Each call increments the task counter."""
        manager.submit_auto_memory([MagicMock()])
        manager.submit_auto_memory([MagicMock()])
        assert manager._task_counter == 2
        if manager._auto_memory_worker_task:
            manager._auto_memory_worker_task.cancel()
            try:
                await manager._auto_memory_worker_task
            except (asyncio.CancelledError, Exception):
                pass

    async def test_auto_memory_worker_task_created(self, manager):
        """Scheduling a task starts the background worker."""
        manager.submit_auto_memory([MagicMock()])
        assert manager._auto_memory_worker_task is not None
        if manager._auto_memory_worker_task:
            manager._auto_memory_worker_task.cancel()
            try:
                await manager._auto_memory_worker_task
            except (asyncio.CancelledError, Exception):
                pass

    async def test_task_info_does_not_retain_worker(self, manager):
        manager.submit_auto_memory([MagicMock()])

        info = next(iter(manager._auto_memory_task_info.values()))
        assert "task" not in info

        await manager._shutdown_auto_memory_worker()

    async def test_keeps_only_latest_terminal_tasks(
        self,
        manager,
        monkeypatch,
    ):
        monkeypatch.setattr(
            base_memory_manager,
            "MAX_AUTO_MEMORY_TASK_HISTORY",
            2,
        )
        completed = asyncio.Event()
        calls = 0

        async def auto_memory(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                completed.set()
            return f"result-{calls}"

        manager.auto_memory = auto_memory
        for _ in range(3):
            manager.submit_auto_memory([MagicMock()])

        await asyncio.wait_for(completed.wait(), timeout=1)
        await asyncio.sleep(0)

        assert list(manager._auto_memory_task_info) == ["task_2", "task_3"]
        await manager._shutdown_auto_memory_worker()

    def test_pruning_keeps_non_terminal_tasks(self, manager, monkeypatch):
        monkeypatch.setattr(
            base_memory_manager,
            "MAX_AUTO_MEMORY_TASK_HISTORY",
            1,
        )
        manager._auto_memory_task_info = {
            "task_1": {"status": "completed"},
            "task_2": {"status": "running"},
            "task_3": {"status": "failed"},
            "task_4": {"status": "pending"},
        }

        manager._prune_auto_memory_task_info()

        assert list(manager._auto_memory_task_info) == [
            "task_2",
            "task_3",
            "task_4",
        ]

    async def test_shutdown_exits_when_nested_call_swallows_cancellation(
        self,
        manager,
    ):
        """A swallowed cancellation must not send the worker back to get()."""
        started = asyncio.Event()

        async def swallow_cancellation(*_args, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                return "completed after cancellation"

        manager.auto_memory = swallow_cancellation
        manager.submit_auto_memory([MagicMock()])
        await started.wait()

        stopped = await manager._shutdown_auto_memory_worker(timeout=0.5)

        assert stopped is True
        assert manager._auto_memory_worker_task is None

    async def test_shutdown_drains_queued_work_before_stopping(self, manager):
        started = asyncio.Event()
        release = asyncio.Event()
        completed: list[str] = []

        async def auto_memory(messages, **_kwargs):
            started.set()
            await release.wait()
            completed.append(messages[0])
            return "saved"

        manager.auto_memory = auto_memory
        manager.submit_auto_memory(["first"])
        manager.submit_auto_memory(["second"])
        await started.wait()

        shutdown = asyncio.create_task(
            manager._shutdown_auto_memory_worker(timeout=0.5),
        )
        await asyncio.sleep(0)
        assert not shutdown.done()

        release.set()
        assert await shutdown is True
        assert completed == ["first", "second"]
        assert manager._auto_memory_worker_task is None

    async def test_submit_rejected_while_worker_is_shutting_down(
        self,
        manager,
    ):
        manager._auto_memory_worker_stopping = True

        with pytest.raises(RuntimeError, match="shutting down"):
            manager.submit_auto_memory([MagicMock()])

    async def test_shutdown_timeout_cancels_active_and_queued_work(
        self,
        manager,
    ):
        started = asyncio.Event()

        async def blocked_auto_memory(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        manager.auto_memory = blocked_auto_memory
        manager.submit_auto_memory([MagicMock()])
        manager.submit_auto_memory([MagicMock()])
        await started.wait()

        stopped = await manager._shutdown_auto_memory_worker(timeout=0.01)

        assert stopped is True
        assert manager._auto_memory_task_queue.empty()
        assert {
            info["status"] for info in manager._auto_memory_task_info.values()
        } == {"cancelled"}

    async def test_shutdown_timeout_is_bounded(self, manager):
        """Repeated cancellation suppression cannot hang close."""
        keep_running = asyncio.Event()
        started = asyncio.Event()

        async def ignore_cancellation():
            started.set()
            while not keep_running.is_set():
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    continue

        worker = asyncio.create_task(ignore_cancellation())
        manager._auto_memory_worker_task = worker
        await started.wait()

        stopped = await manager._shutdown_auto_memory_worker(timeout=0.01)

        assert stopped is False
        keep_running.set()
        worker.cancel()
        await asyncio.wait({worker}, timeout=0.5)

    def test_runtime_status_includes_bounded_auto_memory_tasks(
        self,
        manager,
    ):
        manager.get_auto_memory_interval = MagicMock(return_value=5)
        long_result = "r" * (base_memory_manager.MAX_RUNTIME_RESULT_CHARS + 10)
        manager._auto_memory_task_info = {
            "task_1": {
                "task_id": "task_1",
                "status": "completed",
                "start_time": base_memory_manager.datetime(
                    2026,
                    8,
                    9,
                    23,
                    59,
                    tzinfo=base_memory_manager.timezone.utc,
                ),
                "finished_at": base_memory_manager.datetime(
                    2026,
                    8,
                    10,
                    tzinfo=base_memory_manager.timezone.utc,
                ),
                "message_count": 4,
                "result": long_result,
            },
            "task_2": {
                "task_id": "task_2",
                "status": "failed",
                "start_time": base_memory_manager.datetime(
                    2026,
                    8,
                    10,
                    0,
                    59,
                    tzinfo=base_memory_manager.timezone.utc,
                ),
                "finished_at": base_memory_manager.datetime(
                    2026,
                    8,
                    10,
                    1,
                    tzinfo=base_memory_manager.timezone.utc,
                ),
                "error": "e" * 250,
                "message_count": 2,
            },
        }

        status = manager.get_runtime_status()

        assert status["worker"]["status"] == "idle"
        assert status["auto_memory"] == {
            "enabled": True,
            "interval": 5,
        }
        assert status["tasks"] == [
            {
                "task_id": "task_2",
                "status": "failed",
                "queued_at": "2026-08-10T00:59:00+00:00",
                "finished_at": "2026-08-10T01:00:00+00:00",
                "message_count": 2,
                "trigger": "manual",
                "result": None,
                "error": "e" * 240,
            },
            {
                "task_id": "task_1",
                "status": "completed",
                "queued_at": "2026-08-09T23:59:00+00:00",
                "finished_at": "2026-08-10T00:00:00+00:00",
                "message_count": 4,
                "trigger": "manual",
                "result": long_result[
                    : base_memory_manager.MAX_RUNTIME_RESULT_CHARS
                ],
                "error": None,
            },
        ]
        assert status["recent"]["last_error"] == "e" * 240


def _batch(text: str) -> list[Msg]:
    return [
        Msg(name="user", role="user", content=[TextBlock(text=text)]),
        Msg(
            name="assistant",
            role="assistant",
            content=[TextBlock(text=f"about {text}")],
        ),
    ]


def _saved(tmp_path: Path) -> list[dict]:
    path = tmp_path / base_memory_manager.AUTO_MEMORY_PENDING_FILE
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


def _texts(messages) -> list[str]:
    return [message.get_text_content() for message in messages]


class TestAutoMemoryUnfinishedWork:
    """Work an instance cannot finish before it stops is not thrown away."""

    async def test_work_cut_short_by_shutdown_is_written_down(
        self,
        manager,
        tmp_path,
    ):
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        manager.auto_memory = blocked
        manager.submit_auto_memory(
            _batch("the deploy"),
            trigger="harness",
            session_id="chat-1",
        )
        await started.wait()

        assert await manager._shutdown_auto_memory_worker(timeout=0.01)

        (entry,) = _saved(tmp_path)
        assert entry["trigger"] == "harness"
        assert entry["kwargs"] == {"session_id": "chat-1"}
        assert [m["role"] for m in entry["messages"]] == ["user", "assistant"]

    async def test_a_swallowed_cancellation_does_not_count_as_done(
        self,
        manager,
        tmp_path,
    ):
        """The live failure: a nested agent call turns the cancellation into
        an ordinary empty return, so the task looked completed while nothing
        was stored."""
        started = asyncio.Event()

        async def swallow(*_args, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                return ""

        manager.auto_memory = swallow
        task_id = manager.submit_auto_memory(_batch("x"), session_id="chat-1")
        await started.wait()

        assert await manager._shutdown_auto_memory_worker(timeout=0.01)

        assert manager._auto_memory_task_info[task_id]["status"] == "cancelled"
        assert len(_saved(tmp_path)) == 1

    async def test_queued_work_is_written_down_too(self, manager, tmp_path):
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        manager.auto_memory = blocked
        manager.submit_auto_memory(_batch("one"), session_id="chat-1")
        manager.submit_auto_memory(_batch("two"), session_id="chat-2")
        await started.wait()

        assert await manager._shutdown_auto_memory_worker(timeout=0.01)

        assert [e["kwargs"]["session_id"] for e in _saved(tmp_path)] == [
            "chat-1",
            "chat-2",
        ]

    async def test_work_is_written_down_before_the_wait(
        self,
        manager,
        tmp_path,
    ):
        """The process may be killed during the wait."""
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow(*_args, **_kwargs):
            started.set()
            await release.wait()
            return "saved"

        manager.auto_memory = slow
        manager.submit_auto_memory(_batch("one"), session_id="chat-1")
        await started.wait()

        shutdown = asyncio.create_task(
            manager._shutdown_auto_memory_worker(timeout=5),
        )
        for _ in range(200):
            if _saved(tmp_path):
                break
            await asyncio.sleep(0.01)
        assert len(_saved(tmp_path)) == 1
        assert not shutdown.done()

        # Finished inside the wait after all: nothing is left to redo.
        release.set()
        assert await shutdown is True
        assert not _saved(tmp_path)

    async def test_a_cancelled_worker_gets_time_to_unwind(self, manager):
        """Unwinding takes event-loop turns; the drain wait may have used
        its whole window already."""
        started = asyncio.Event()

        async def slow_to_unwind(*_args, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)
                return ""

        manager.auto_memory = slow_to_unwind
        manager.submit_auto_memory(_batch("x"), session_id="chat-1")
        await started.wait()

        assert await manager._shutdown_auto_memory_worker(timeout=0.01)
        assert manager._auto_memory_worker_task is None

    async def test_the_next_instance_redoes_saved_work(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        manager.auto_memory = blocked
        manager.submit_auto_memory(
            _batch("the deploy"),
            trigger="harness",
            session_id="chat-1",
        )
        await started.wait()
        await manager._shutdown_auto_memory_worker(timeout=0.01)

        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        seen: list[tuple[list[str], dict]] = []

        async def record(messages, **kwargs):
            seen.append((_texts(messages), kwargs))
            return "saved"

        successor.auto_memory = record

        assert await successor.resume_saved_auto_memory() == 1
        await successor._auto_memory_task_queue.join()
        await asyncio.sleep(0.05)

        assert seen == [
            (["the deploy", "about the deploy"], {"session_id": "chat-1"}),
        ]
        (info,) = successor._auto_memory_task_info.values()
        assert info["trigger"] == "harness"
        assert info["status"] == "completed"
        assert not _saved(tmp_path)
        await successor._shutdown_auto_memory_worker(timeout=0.5)

    async def test_saved_work_is_not_picked_up_twice(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        """A reloaded agent has two managers for a moment."""
        assert await manager.defer_auto_memory(_batch("x"), session_id="s")
        release = asyncio.Event()
        calls = 0

        async def slow(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            await release.wait()
            return "saved"

        first = manager_class(working_dir=str(tmp_path), agent_id="bot")
        second = manager_class(working_dir=str(tmp_path), agent_id="bot")
        first.auto_memory = slow
        second.auto_memory = slow

        assert await first.resume_saved_auto_memory() == 1
        assert await second.resume_saved_auto_memory() == 0
        assert await first.resume_saved_auto_memory() == 0

        release.set()
        await first._auto_memory_task_queue.join()
        assert calls == 1
        await first._shutdown_auto_memory_worker(timeout=0.5)

    async def test_deferred_work_is_written_down_without_running(
        self,
        manager,
        tmp_path,
    ):
        manager.auto_memory = AsyncMock(return_value="saved")

        assert await manager.defer_auto_memory(
            _batch("the deploy"),
            trigger="harness",
            session_id="chat-1",
        )

        manager.auto_memory.assert_not_awaited()
        assert manager._auto_memory_worker_task is None
        (entry,) = _saved(tmp_path)
        assert entry["trigger"] == "harness"
        assert entry["kwargs"] == {"session_id": "chat-1"}

    async def test_work_interrupted_again_stays_saved(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        assert await manager.defer_auto_memory(_batch("x"), session_id="s")
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        successor.auto_memory = blocked
        assert await successor.resume_saved_auto_memory() == 1
        await started.wait()
        assert await successor._shutdown_auto_memory_worker(timeout=0.01)

        (entry,) = _saved(tmp_path)
        assert entry["attempts"] == 1

    async def test_saved_work_is_given_up_after_repeated_interruptions(
        self,
        manager,
        manager_class,
        tmp_path,
        caplog,
    ):
        assert await manager.defer_auto_memory(_batch("x"), session_id="s")
        path = tmp_path / base_memory_manager.AUTO_MEMORY_PENDING_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["tasks"][0]["attempts"] = (
            base_memory_manager.AUTO_MEMORY_MAX_RESUMES
        )
        path.write_text(json.dumps(data), encoding="utf-8")
        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        successor.auto_memory = AsyncMock(return_value="saved")

        with caplog.at_level("WARNING"):
            assert await successor.resume_saved_auto_memory() == 0

        successor.auto_memory.assert_not_awaited()
        assert not _saved(tmp_path)
        assert "given up" in caplog.text

    async def test_a_file_that_is_not_json_is_moved_aside(
        self,
        manager,
        tmp_path,
    ):
        path = tmp_path / base_memory_manager.AUTO_MEMORY_PENDING_FILE
        path.parent.mkdir(parents=True)
        path.write_text("{not json", encoding="utf-8")

        assert await manager.resume_saved_auto_memory() == 0
        assert await manager.defer_auto_memory(_batch("x"), session_id="s")

        assert len(_saved(tmp_path)) == 1
        (aside,) = path.parent.glob(f"{path.name}.invalid-*")
        assert aside.read_text(encoding="utf-8") == "{not json"

    async def test_a_file_that_cannot_be_read_is_left_alone(
        self,
        manager,
        tmp_path,
        monkeypatch,
    ):
        """Writing over it would throw the saved work away."""
        assert await manager.defer_auto_memory(_batch("kept"), session_id="s")
        path = tmp_path / base_memory_manager.AUTO_MEMORY_PENDING_FILE
        before = path.read_bytes()

        def unreadable(_path):
            raise PermissionError("no access")

        monkeypatch.setattr(base_memory_manager, "read_json", unreadable)

        assert await manager.resume_saved_auto_memory() == 0
        deferred = await manager.defer_auto_memory(_batch("x"), session_id="s")

        assert deferred is False
        assert path.read_bytes() == before

    async def test_one_text_the_file_cannot_hold_costs_one_task(
        self,
        manager,
        tmp_path,
    ):
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        manager.auto_memory = blocked
        manager.submit_auto_memory(_batch("fine"), session_id="chat-1")
        manager.submit_auto_memory(_batch("bad \ud83d"), session_id="chat-2")
        await started.wait()

        assert await manager._shutdown_auto_memory_worker(timeout=0.01)

        assert [e["kwargs"]["session_id"] for e in _saved(tmp_path)] == [
            "chat-1",
        ]

    async def test_work_the_stopping_instance_still_runs_is_not_picked_up(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        """On a reload the new instance runs while the old one drains."""
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        manager.auto_memory = blocked
        manager.submit_auto_memory(_batch("x"), session_id="chat-1")
        await started.wait()
        shutdown = asyncio.create_task(
            manager._shutdown_auto_memory_worker(timeout=0.6),
        )
        for _ in range(200):
            if _saved(tmp_path):
                break
            await asyncio.sleep(0.01)
        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        successor.auto_memory = AsyncMock(return_value="saved")

        # Written down, but the old instance has not given up on it yet.
        assert len(_saved(tmp_path)) == 1
        assert await successor.resume_saved_auto_memory() == 0

        assert await shutdown is True
        assert await successor.resume_saved_auto_memory() == 1
        await successor._auto_memory_task_queue.join()
        await asyncio.sleep(0.05)
        assert not _saved(tmp_path)
        await successor._shutdown_auto_memory_worker(timeout=0.5)

    async def test_a_failed_round_keeps_the_work_saved(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        """For example the model is rate limited right after a restart."""
        assert await manager.defer_auto_memory(_batch("x"), session_id="s")
        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        successor.auto_memory = AsyncMock(side_effect=RuntimeError("429"))

        assert await successor.resume_saved_auto_memory() == 1
        await successor._auto_memory_task_queue.join()
        await asyncio.sleep(0.05)

        (info,) = successor._auto_memory_task_info.values()
        assert info["status"] == "failed"
        (entry,) = _saved(tmp_path)
        assert entry["attempts"] == 1
        await successor._shutdown_auto_memory_worker(timeout=0.5)

    async def test_only_work_that_began_a_round_is_charged_for_it(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        """Tasks queued behind an interrupted one have not had their turn."""
        for name in ("one", "two", "three"):
            assert await manager.defer_auto_memory(
                _batch(name),
                session_id=name,
            )
        started = asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(3600)

        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        successor.auto_memory = blocked
        assert await successor.resume_saved_auto_memory() == 3
        await started.wait()
        assert await successor._shutdown_auto_memory_worker(timeout=0.01)

        assert [
            (e["kwargs"]["session_id"], e["attempts"])
            for e in _saved(tmp_path)
        ] == [("one", 1), ("two", 0), ("three", 0)]

    async def test_saved_work_waits_until_the_backend_can_run_it(
        self,
        manager,
        manager_class,
        tmp_path,
    ):
        assert await manager.defer_auto_memory(_batch("x"), session_id="s")
        successor = manager_class(working_dir=str(tmp_path), agent_id="bot")
        successor.auto_memory = AsyncMock(return_value="")
        successor._can_run_auto_memory = lambda: False

        assert await successor.resume_saved_auto_memory() == 0

        successor.auto_memory.assert_not_awaited()
        assert len(_saved(tmp_path)) == 1

    async def test_nothing_is_written_without_a_working_directory(
        self,
        manager_class,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        manager = manager_class(working_dir="", agent_id="bot")

        deferred = await manager.defer_auto_memory(_batch("x"), session_id="s")

        assert deferred is False
        assert await manager.resume_saved_auto_memory() == 0
        assert not list(tmp_path.iterdir())


class TestAutoMemorySearchSanitization:
    """P1: auto_memory input should exclude auto-search blocks only."""

    def test_build_query_uses_latest_user_message_only(self, manager):
        messages = [
            Msg(
                name="user",
                role="user",
                content=[TextBlock(text="NVDA 股价")],
            ),
            Msg(
                name="assistant",
                role="assistant",
                content=[
                    TextBlock(
                        text=("达股价查询：NVDA $195.93 (+0.56%)，" "市值 $4.746T"),
                    ),
                ],
            ),
            Msg(
                name="user",
                role="user",
                content=[TextBlock(text="台积电股价")],
            ),
        ]

        assert manager._build_query(messages) == "台积电股价"

    def test_build_query_truncates_long_user_message(self, manager):
        long_text = "a" * 60
        messages = [
            Msg(
                name="user",
                role="user",
                content=[TextBlock(text=long_text)],
            ),
        ]

        assert manager._build_query(messages) == "a" * 50

    def test_build_query_returns_empty_without_user_text(self, manager):
        messages = [
            Msg(
                name="assistant",
                role="assistant",
                content=[TextBlock(text="memory noise")],
            ),
        ]

        assert manager._build_query(messages) == ""

    @pytest.mark.parametrize(
        "empty_result",
        ["", "No relevant memories found.", "(no memory results)"],
    )
    async def test_auto_search_does_not_inject_empty_result(
        self,
        manager,
        empty_result,
    ):
        manager.get_auto_memory_search_options = AsyncMock(
            return_value=base_memory_manager.AutoMemorySearchOptions(),
        )
        manager._search_for_auto_memory = AsyncMock(
            return_value=ToolChunk(
                is_last=True,
                state=ToolResultState.SUCCESS,
                content=[TextBlock(type="text", text=empty_result)],
            ),
        )

        result = await manager.auto_memory_search(
            Msg(
                name="user",
                role="user",
                content=[TextBlock(type="text", text="remember this")],
            ),
        )

        assert result is None

    def test_builds_mock_assistant_msg_with_configured_estimated_usage(
        self,
        manager,
    ):
        msg = manager._build_auto_memory_search_msg(
            query="hello",
            max_results=2,
            text="remembered fact",
            estimate_divisor=2,
        )

        assert msg.role == "assistant"
        assert msg.name == "memory_search"
        assert msg.usage is not None
        assert msg.usage.input_tokens > 0
        assert msg.usage.output_tokens == 0
        assert msg.metadata[AUTO_MEMORY_SEARCH_BLOCK_IDS_KEY] == [
            block.id for block in msg.content
        ]
        assert msg.metadata["auto_memory_search_usage"] == {
            "estimated": True,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": 0,
            "estimate_divisor": 2,
        }
        assert msg.metadata.get("auto_memory_search_internal") is True
        # v2.3.0: the recall travels in one HintBlock — no user-facing
        # text block, no simulated tool call/result.
        assert [getattr(b, "type", None) for b in msg.content] == ["hint"]
        assert "remembered fact" in msg.content[0].hint

    def test_build_query_skips_auto_memory_fixed_sentence(self, manager):
        from qwenpaw.agents.memory.base_memory_manager import (
            LEGACY_AUTO_MEMORY_SEARCH_TEXT as AUTO_MEMORY_SEARCH_TEXT,
        )

        messages = [
            Msg(
                name="user",
                role="user",
                content=[TextBlock(text=AUTO_MEMORY_SEARCH_TEXT)],
            ),
        ]
        assert manager._build_query(messages) == ""

        messages = [
            Msg(
                name="user",
                role="user",
                content=[
                    TextBlock(text=f"Pivot: {AUTO_MEMORY_SEARCH_TEXT}"),
                ],
            ),
        ]
        assert manager._build_query(messages) == ""

        # A quoted copy of today's recall payload must not re-arm it either.
        recall = manager._build_auto_memory_search_msg(
            query="hello",
            max_results=2,
            text="remembered fact",
        )
        messages = [
            Msg(
                name="user",
                role="user",
                content=[TextBlock(text=recall.content[0].hint)],
            ),
        ]
        assert manager._build_query(messages) == ""

    def test_build_message_uses_in_memory_default_without_config_io(
        self,
        manager,
    ):
        manager._get_token_estimate_divisor = MagicMock(
            side_effect=AssertionError("must not read configuration"),
        )

        msg = manager._build_auto_memory_search_msg(
            query="hello",
            max_results=2,
            text="remembered fact",
        )

        assert (
            msg.metadata["auto_memory_search_usage"]["estimate_divisor"] == 4.0
        )
        manager._get_token_estimate_divisor.assert_not_called()

    def test_keeps_regular_reply_blocks(self, manager):
        auto_block = TextBlock(text="memory result")
        reply_block = TextBlock(text="actual reply")
        msg = Msg(
            name="agent",
            role="assistant",
            metadata={
                AUTO_MEMORY_SEARCH_BLOCK_IDS_KEY: [auto_block.id],
            },
            content=[auto_block, reply_block],
        )

        result = manager._messages_without_auto_memory_search([msg])

        assert len(result) == 1
        assert result[0] is not msg
        assert result[0].content == [reply_block]
        assert AUTO_MEMORY_SEARCH_BLOCK_IDS_KEY not in result[0].metadata
        assert msg.content == [auto_block, reply_block]

    def test_drops_message_when_only_auto_search_blocks_remain(self, manager):
        auto_block = TextBlock(text="memory result")
        msg = Msg(
            name="agent",
            role="assistant",
            metadata={
                AUTO_MEMORY_SEARCH_BLOCK_IDS_KEY: [auto_block.id],
            },
            content=[auto_block],
        )

        assert manager._messages_without_auto_memory_search([msg]) == []


# ---------------------------------------------------------------------------
# TestBaseMemoryManagerListAutoMemoryTasks
# ---------------------------------------------------------------------------


class TestBaseMemoryManagerListAutoMemoryTasks:
    """P1: Tests for list_auto_memory_tasks."""

    def test_returns_empty_when_no_tasks(self, manager):
        result = manager.list_auto_memory_tasks()
        assert result == []

    async def test_returns_status_for_pending_task(self, manager):
        manager.submit_auto_memory([MagicMock()])
        statuses = manager.list_auto_memory_tasks()
        assert len(statuses) == 1
        assert statuses[0]["status"] == "pending"
        if manager._auto_memory_worker_task:
            manager._auto_memory_worker_task.cancel()
            try:
                await manager._auto_memory_worker_task
            except (asyncio.CancelledError, Exception):
                pass

    async def test_status_dict_has_required_keys(self, manager):
        manager.submit_auto_memory([MagicMock()])
        status = manager.list_auto_memory_tasks()[0]
        for key in ("task_id", "start_time", "status", "result", "error"):
            assert key in status
        if manager._auto_memory_worker_task:
            manager._auto_memory_worker_task.cancel()
            try:
                await manager._auto_memory_worker_task
            except (asyncio.CancelledError, Exception):
                pass
