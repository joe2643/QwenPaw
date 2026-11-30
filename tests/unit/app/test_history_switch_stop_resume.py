# -*- coding: utf-8 -*-
"""A reload that moves an agent onto Scroll history must not wait for ever.

Before the move, the old instance's running turns have to end: their final
saves must land before the history is imported.  A turn that never ends (an
``agy`` backend turn whose stream stalled) used to hold the agent locked
until the process was restarted.  Now such a turn is given a short grace,
then stopped, and its conversation is woken once the new instance serves.
"""

# pylint: disable=protected-access,redefined-outer-name,unused-argument

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from qwenpaw.app import multi_agent_manager as mam
from qwenpaw.app.multi_agent_manager import MultiAgentManager, ReloadResult
from qwenpaw.app.task_tracker import TaskTracker
from qwenpaw.app.task_wake import WakeTarget
from qwenpaw.config.config import AgentProfileConfig

GROUP = WakeTarget(
    agent_id="agent",
    session_id="whatsapp:group:1@g.us",
    user_id="+100",
    channel="whatsapp",
    channel_meta={"chat_jid": "1@g.us", "is_group": True},
    depth=1,
)


def _workspace(workspace_dir, *, scroll: bool) -> MagicMock:
    ws = MagicMock()
    ws.agent_id = "agent"
    ws.workspace_dir = workspace_dir
    ws.config = AgentProfileConfig(id="agent", name="Agent")
    ws.config.running.light_context_config.strategy = (
        "scroll" if scroll else "native"
    )
    ws.history_store = None
    ws.cron_manager = None
    ws.channel_manager = None
    ws.task_tracker = TaskTracker()
    ws.start_history_retention = AsyncMock()
    ws.start = AsyncMock()
    ws.stop = AsyncMock()
    ws.set_manager = MagicMock()
    ws.set_task_tracker = MagicMock()
    ws.set_reusable_components = AsyncMock()
    ws._service_manager.get_reusable_services.return_value = {}
    return ws


async def _start_turn(ws, run_key: str, *, target=None, release=None):
    """Start a turn on *ws* that runs until *release* is set (or for ever)."""
    started = asyncio.Event()
    release = release or asyncio.Event()

    async def stream(_payload):
        started.set()
        await release.wait()
        yield "data: done\n\n"

    await ws.task_tracker.attach_or_start(
        run_key,
        None,
        stream,
        owner=ws,
        resume_target=target,
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    return release


@pytest.fixture
def switch(monkeypatch, tmp_path):
    """A manager whose agent is about to move onto Scroll history."""
    mgr = MultiAgentManager()
    old = _workspace(tmp_path, scroll=False)
    new = _workspace(tmp_path, scroll=True)
    mgr.agents["agent"] = old
    mgr._create_workspace = lambda agent_id, workspace_dir: new

    profile = SimpleNamespace(workspace_dir=str(tmp_path))
    monkeypatch.setattr(
        mam,
        "load_config",
        lambda: SimpleNamespace(
            agents=SimpleNamespace(profiles={"agent": profile}),
        ),
    )
    monkeypatch.setattr(mgr, "_graceful_stop_old_instance", AsyncMock())
    monkeypatch.setattr(
        mgr,
        "_mark_rejected_reusable_services_for_cleanup",
        MagicMock(),
    )
    monkeypatch.setattr(mam, "_HISTORY_SWITCH_GRACE_SECONDS", 0.05)

    woken: list[tuple[WakeTarget, str, bool, bool]] = []

    def fake_schedule_wake(manager, target, text):
        # Where the agent stands at the moment its conversation is woken.
        woken.append(
            (
                target,
                text,
                "agent" in manager._history_transition_agents,
                manager.agents["agent"] is new,
            ),
        )

    monkeypatch.setattr(mam, "schedule_wake", fake_schedule_wake)
    return SimpleNamespace(mgr=mgr, old=old, new=new, woken=woken)


async def test_a_turn_that_never_ends_does_not_hold_the_switch(switch):
    await _start_turn(switch.old, "chat-1", target=GROUP)

    result = await asyncio.wait_for(
        switch.mgr.reload_agent("agent"),
        timeout=5,
    )

    assert result is ReloadResult.RELOADED
    assert switch.mgr.agents["agent"] is switch.new
    assert await switch.old.task_tracker.get_status("chat-1") == "idle"
    # New requests are accepted again.
    switch.mgr.assert_agent_available("agent")


async def test_the_stopped_conversation_is_woken_on_the_new_instance(switch):
    await _start_turn(switch.old, "chat-1", target=GROUP)

    await asyncio.wait_for(switch.mgr.reload_agent("agent"), timeout=5)

    assert len(switch.woken) == 1
    target, text, still_locked, on_new_instance = switch.woken[0]
    assert target == GROUP
    assert "<system-notification>" in text
    assert "stopped" in text
    # A wake sent while the agent refuses requests would be dropped.
    assert not still_locked
    assert on_new_instance


async def test_a_turn_that_ends_within_the_grace_is_left_alone(
    switch,
    monkeypatch,
):
    monkeypatch.setattr(mam, "_HISTORY_SWITCH_GRACE_SECONDS", 5.0)
    cancelled: list[str] = []
    started = asyncio.Event()

    async def stream(_payload):
        started.set()
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            cancelled.append("chat-1")
            raise
        yield "data: done\n\n"

    await switch.old.task_tracker.attach_or_start(
        "chat-1",
        None,
        stream,
        owner=switch.old,
        resume_target=GROUP,
    )
    await asyncio.wait_for(started.wait(), timeout=1)

    result = await asyncio.wait_for(
        switch.mgr.reload_agent("agent"),
        timeout=5,
    )

    assert result is ReloadResult.RELOADED
    assert not cancelled
    assert not switch.woken


async def test_a_running_cron_job_is_cancelled_and_not_woken(switch):
    job = asyncio.ensure_future(asyncio.Event().wait())
    switch.old.cron_manager = MagicMock()
    switch.old.cron_manager.snapshot_active_tasks.return_value = {
        "cron:1": job,
    }

    result = await asyncio.wait_for(
        switch.mgr.reload_agent("agent"),
        timeout=5,
    )

    assert result is ReloadResult.RELOADED
    assert job.cancelled()
    assert not switch.woken


async def test_a_turn_without_a_conversation_is_stopped_but_not_woken(switch):
    await _start_turn(switch.old, "chat-1", target=None)

    await asyncio.wait_for(switch.mgr.reload_agent("agent"), timeout=5)

    assert await switch.old.task_tracker.get_status("chat-1") == "idle"
    assert not switch.woken


async def test_parallel_turns_of_one_conversation_are_woken_once(switch):
    await _start_turn(switch.old, "chat-1", target=GROUP)
    await _start_turn(switch.old, "chat-2", target=GROUP)

    await asyncio.wait_for(switch.mgr.reload_agent("agent"), timeout=5)

    assert [entry[0] for entry in switch.woken] == [GROUP]


async def test_a_turn_that_ignores_the_stop_does_not_hold_the_switch(
    switch,
    monkeypatch,
):
    monkeypatch.setattr(mam, "_HISTORY_SWITCH_STOP_SECONDS", 0.05)
    release = asyncio.Event()
    started = asyncio.Event()

    async def stubborn(_payload):
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue
        yield "data: done\n\n"

    await switch.old.task_tracker.attach_or_start(
        "chat-1",
        None,
        stubborn,
        owner=switch.old,
        resume_target=GROUP,
    )
    await asyncio.wait_for(started.wait(), timeout=1)

    try:
        result = await asyncio.wait_for(
            switch.mgr.reload_agent("agent"),
            timeout=5,
        )
        assert result is ReloadResult.RELOADED
        switch.mgr.assert_agent_available("agent")
    finally:
        release.set()


# ---------------------------------------------------------------------------
# Requests that arrive while the agent is moving
# ---------------------------------------------------------------------------


async def _switch_held_open(switch):
    """Start the switch and hold it open; returns (reload task, release)."""
    gate = asyncio.Event()

    async def gated_start() -> None:
        await gate.wait()

    switch.new.start = gated_start
    reload_task = asyncio.create_task(switch.mgr.reload_agent("agent"))
    while not switch.mgr.is_switching_history("agent"):
        await asyncio.sleep(0)
    return reload_task, gate


async def test_a_request_during_the_switch_waits_for_it_to_end(switch):
    reload_task, gate = await _switch_held_open(switch)

    waiter = asyncio.create_task(switch.mgr.wait_for_history_switch("agent"))
    await asyncio.sleep(0.05)
    assert not waiter.done()

    gate.set()
    assert await asyncio.wait_for(reload_task, 5) is ReloadResult.RELOADED
    assert await asyncio.wait_for(waiter, 5) is True
    assert switch.mgr.agents["agent"] is switch.new


async def test_nothing_waits_when_the_agent_is_not_switching(switch):
    assert await switch.mgr.wait_for_history_switch("agent") is False


async def test_a_waiting_request_gives_way_when_told_to(switch):
    reload_task, gate = await _switch_held_open(switch)

    with pytest.raises(RuntimeError, match="switching to Scroll history"):
        await asyncio.wait_for(
            switch.mgr.wait_for_history_switch(
                "agent",
                give_up=lambda: True,
            ),
            timeout=5,
        )

    gate.set()
    await asyncio.wait_for(reload_task, 5)


async def test_a_wait_that_outlasts_its_limit_ends_in_the_old_error(
    switch,
    monkeypatch,
):
    monkeypatch.setattr(mam, "_HISTORY_SWITCH_WAIT_SECONDS", 0.05)
    reload_task, gate = await _switch_held_open(switch)

    with pytest.raises(RuntimeError, match="switching to Scroll history"):
        await asyncio.wait_for(
            switch.mgr.wait_for_history_switch("agent"),
            timeout=5,
        )

    gate.set()
    await asyncio.wait_for(reload_task, 5)


async def test_a_turn_waiting_for_the_switch_is_not_stopped_by_it(
    switch,
    monkeypatch,
):
    # The message arrived just as the switch began: its turn is already
    # registered, but it has done nothing yet.  Stopping it would lose the
    # message; it only has to wait.
    monkeypatch.setattr(mam, "_HISTORY_SWITCH_GRACE_SECONDS", 30.0)
    mgr = switch.mgr
    cancelled: list[str] = []

    async def stream(_payload):
        try:
            while not mgr.is_switching_history("agent"):
                await asyncio.sleep(0)
            await mgr.wait_for_history_switch("agent")
        except asyncio.CancelledError:
            cancelled.append("chat-1")
            raise
        yield "data: answered\n\n"

    queue, _ = await switch.old.task_tracker.attach_or_start(
        "chat-1",
        None,
        stream,
        owner=switch.old,
        resume_target=GROUP,
    )

    # Well inside the grace: the switch does not sit it out for a waiter.
    result = await asyncio.wait_for(mgr.reload_agent("agent"), timeout=5)

    assert result is ReloadResult.RELOADED
    assert await asyncio.wait_for(queue.get(), 5) == "data: answered\n\n"
    assert not cancelled
    assert not switch.woken
