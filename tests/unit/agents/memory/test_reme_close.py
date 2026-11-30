# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Regression tests for bounded ReMe shutdown."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from qwenpaw.agents.memory.base_memory_manager import BaseMemoryManager
from qwenpaw.agents.memory.reme_light_memory_manager import (
    ReMeLightMemoryManager,
)


@pytest.mark.asyncio
async def test_close_is_bounded_when_auto_memory_never_releases_lease(
    monkeypatch,
) -> None:
    manager = object.__new__(ReMeLightMemoryManager)
    BaseMemoryManager.__init__(manager, working_dir="", agent_id="bot")
    manager._lifecycle_writer_lock = asyncio.Lock()
    manager._lifecycle_condition = asyncio.Condition()
    manager._lifecycle_operation = None
    manager._active_reme_jobs = 0
    manager._reme = SimpleNamespace(close=AsyncMock())
    started = asyncio.Event()
    release = asyncio.Event()

    async def stuck_auto_memory(*_args, **_kwargs) -> str:
        async with manager._reme_job_lease():
            started.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
        return "saved"

    manager.auto_memory = stuck_auto_memory
    manager.submit_auto_memory([])
    worker = manager._auto_memory_worker_task
    assert worker is not None
    await started.wait()
    monkeypatch.setattr(
        "qwenpaw.agents.memory.reme_light_memory_manager."
        "AUTO_MEMORY_WORKER_CLOSE_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(
        "qwenpaw.agents.memory.base_memory_manager."
        "AUTO_MEMORY_WORKER_CANCEL_GRACE_SECONDS",
        0.01,
    )

    try:
        assert await asyncio.wait_for(manager.close(), timeout=0.2) is False
        manager._reme.close.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(worker, timeout=0.2)


def _bare_manager(working_dir: str) -> ReMeLightMemoryManager:
    manager = object.__new__(ReMeLightMemoryManager)
    BaseMemoryManager.__init__(
        manager,
        working_dir=working_dir,
        agent_id="bot",
    )
    manager._lifecycle_writer_lock = asyncio.Lock()
    manager._lifecycle_condition = asyncio.Condition()
    manager._lifecycle_operation = None
    manager._active_reme_jobs = 0
    return manager


@pytest.mark.asyncio
async def test_reme_still_closes_after_a_worker_that_had_to_be_cut_short(
    monkeypatch,
    tmp_path,
) -> None:
    """The live failure: the drain wait used the whole shared deadline, so
    the worker and ReMe were both reported as not stopped and the old
    instance was retried, each round cancelling another memory task."""
    manager = _bare_manager(str(tmp_path))
    manager._reme = SimpleNamespace(close=AsyncMock())
    reme = manager._reme
    started = asyncio.Event()

    async def swallows_cancellation(*_args, **_kwargs) -> str:
        async with manager._reme_job_lease():
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                await asyncio.sleep(0.02)
        return ""

    manager.auto_memory = swallows_cancellation
    manager.submit_auto_memory([])
    await started.wait()
    monkeypatch.setattr(
        "qwenpaw.agents.memory.reme_light_memory_manager."
        "AUTO_MEMORY_WORKER_CLOSE_TIMEOUT_SECONDS",
        0.05,
    )

    assert await asyncio.wait_for(manager.close(), timeout=2) is True
    reme.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_picks_up_what_the_previous_instance_left(
    tmp_path,
) -> None:
    manager = _bare_manager(str(tmp_path))
    manager._reme = SimpleNamespace(start=AsyncMock(), is_started=True)
    manager._update_qwenpaw_model = AsyncMock()
    manager.resume_saved_auto_memory = AsyncMock(return_value=0)

    await manager.start()

    manager.resume_saved_auto_memory.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_a_failed_start_leaves_saved_work_alone(tmp_path) -> None:
    # Without ReMe an auto-memory call returns empty-handed, which would
    # throw the saved work away.
    manager = _bare_manager(str(tmp_path))
    manager._reme = SimpleNamespace(
        start=AsyncMock(side_effect=RuntimeError("no index")),
    )
    manager._update_qwenpaw_model = AsyncMock()
    manager.resume_saved_auto_memory = AsyncMock(return_value=0)

    await manager.start()

    manager.resume_saved_auto_memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_saved_work_waits_while_there_is_no_model(tmp_path) -> None:
    # Without a model the call would fail; the work is kept for a start
    # that has one.
    from agentscope.message import Msg, TextBlock
    from qwenpaw.exceptions import ProviderError

    manager = _bare_manager(str(tmp_path))
    manager._reme = SimpleNamespace(start=AsyncMock(), is_started=True)
    manager._update_qwenpaw_model = AsyncMock(
        side_effect=ProviderError("No active model configured."),
    )
    manager.auto_memory = AsyncMock(return_value="")
    assert await manager.defer_auto_memory(
        [Msg(name="user", role="user", content=[TextBlock(text="x")])],
        session_id="s",
    )

    await manager.start()

    manager.auto_memory.assert_not_awaited()
    assert manager._auto_memory_worker_task is None


@pytest.mark.asyncio
async def test_a_failed_reme_job_is_reported_as_a_failure(tmp_path) -> None:
    """ReMe answers a failed model call with an unsuccessful response; as
    plain text it counted as done and saved work was dropped."""
    from agentscope.message import Msg, TextBlock

    manager = _bare_manager(str(tmp_path))
    manager._run_reme_job = AsyncMock(
        return_value=SimpleNamespace(success=False, answer="429 rate limit"),
    )

    with pytest.raises(RuntimeError, match="429 rate limit"):
        await manager.auto_memory(
            [Msg(name="user", role="user", content=[TextBlock(text="x")])],
            session_id="chat-1",
        )
    assert manager._run_reme_job.await_args.kwargs["raise_on_error"] is True


@pytest.mark.asyncio
async def test_reme_close_keeps_the_whole_stop_bounded(
    monkeypatch,
    tmp_path,
) -> None:
    """The service is killed ten seconds after it is asked to stop."""
    manager = _bare_manager(str(tmp_path))
    never = asyncio.Event()

    async def hangs() -> None:
        await never.wait()

    manager._reme = SimpleNamespace(close=hangs)
    monkeypatch.setattr(
        "qwenpaw.agents.memory.reme_light_memory_manager."
        "AUTO_MEMORY_WORKER_CLOSE_TIMEOUT_SECONDS",
        0.2,
    )
    monkeypatch.setattr(
        "qwenpaw.agents.memory.reme_light_memory_manager."
        "REME_CLOSE_MIN_SECONDS",
        0.05,
    )
    loop = asyncio.get_running_loop()
    began = loop.time()

    assert await manager.close() is False

    assert loop.time() - began < 0.5
