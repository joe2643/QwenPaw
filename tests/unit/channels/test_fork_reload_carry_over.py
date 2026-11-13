# -*- coding: utf-8 -*-
"""Fork: live in-process channels survive an agent reload.

Upstream v2.3.0 reloads an agent by draining and stopping every channel of
the old ChannelManager before the new workspace's manager starts.  The fork
keeps WhatsApp / Signal (in-process, one exclusive platform connection
each) connected across a reload: ``ChannelManager.carry_over_from`` moves
the live channel instance and its per-session queues into the candidate's
manager, so upstream's stop/start flow never sees them.
"""
# pylint: disable=protected-access,redefined-outer-name,unused-argument
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from qwenpaw.app.channels.base import BaseChannel
from qwenpaw.app.channels.manager import ChannelManager


class _FakeInProcessChannel(BaseChannel):
    """Stands in for WhatsApp: built-in key, in-process, one connection."""

    channel = "whatsapp"

    def __init__(self, *, update_result: Any = "absent") -> None:
        async def process(_request):
            if False:  # pragma: no cover - never iterated
                yield None

        super().__init__(process)
        self.start_calls = 0
        self.stop_calls = 0
        self.seen: list[str] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.started: dict[str, asyncio.Event] = {}
        self.update_calls: list[Any] = []
        if update_result != "absent":

            async def update_config(config):
                self.update_calls.append(config)
                return update_result

            self.update_config = update_config  # type: ignore[attr-defined]

    @classmethod
    def from_env(cls, process, on_reply_sent=None):  # pragma: no cover
        return cls()

    @classmethod
    def from_config(cls, process, config, **_kwargs):  # pragma: no cover
        return cls()

    def build_agent_request_from_native(
        self,
        native_payload,
    ):  # pragma: no cover
        raise NotImplementedError

    async def start(self) -> None:
        self.start_calls += 1

    async def stop(self) -> None:
        self.stop_calls += 1

    async def send(self, to_handle, text, meta=None):  # pragma: no cover
        return None

    def gate(self, name: str) -> asyncio.Event:
        return self.gates.setdefault(name, asyncio.Event())

    def started_event(self, name: str) -> asyncio.Event:
        return self.started.setdefault(name, asyncio.Event())

    async def _consume_one_request(self, payload: Any) -> None:
        # One "turn": runs until the test opens its gate.
        name = payload["name"]
        self.seen.append(name)
        self.started_event(name).set()
        await self.gate(name).wait()


def _config(**overrides: Any) -> SimpleNamespace:
    values = {"enabled": True, "bot_prefix": "", "require_mention": False}
    values.update(overrides)
    return SimpleNamespace(channels={"whatsapp": values})


def _payload(name: str) -> dict:
    return {
        "name": name,
        "session_id": "whatsapp:+10000000000",
        "content_parts": [],
        "meta": {},
    }


async def _live_manager(channel: _FakeInProcessChannel) -> ChannelManager:
    manager = ChannelManager([channel])
    manager._workspace_config = _config()
    await manager.start_all()
    for _ in range(50):
        if id(channel) in manager._started_channels:
            break
        await asyncio.sleep(0)
    assert id(channel) in manager._started_channels
    return manager


def _candidate(placeholder: _FakeInProcessChannel, **cfg: Any):
    manager = ChannelManager([placeholder])
    manager._workspace_config = _config(**cfg)
    manager._defer_channel_start = True
    return manager


async def _shutdown(*managers: ChannelManager, channel=None) -> None:
    if channel is not None:
        for gate in channel.gates.values():
            gate.set()
        await asyncio.sleep(0.05)
    for manager in managers:
        try:
            await manager.stop_all()
        except Exception:  # noqa: BLE001 - best-effort test cleanup
            pass


async def test_unchanged_channel_is_carried_without_reconnect():
    live = _FakeInProcessChannel()
    placeholder = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(placeholder)
    try:
        carried = await new.carry_over_from(old)

        assert carried == ["whatsapp"]
        assert new._find_channel("whatsapp") is live
        assert old._find_channel("whatsapp") is None
        # Upstream's handoff: the old manager drains and stops what is
        # left, then the new one starts.  Neither may touch the live one.
        assert await old.quiesce()
        await old.stop_all()
        new._defer_channel_start = False
        await new.start_all()
        await asyncio.sleep(0)
        assert live.stop_calls == 0
        assert live.start_calls == 1
        assert placeholder.start_calls == 0
    finally:
        await _shutdown(new, old, channel=live)


async def test_running_turn_does_not_block_and_keeps_session_order():
    live = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(_FakeInProcessChannel())
    try:
        # A turn is in flight on the old manager when the reload happens.
        live._enqueue(_payload("first"))
        await asyncio.wait_for(live.started_event("first").wait(), 2)

        assert await new.carry_over_from(old) == ["whatsapp"]
        # The old manager has nothing left to drain: no CHANNEL_DRAIN_TIMEOUT.
        assert await old.quiesce(timeout=0.5)
        await old.stop_all()

        # A message arriving after the handoff goes to the new manager and
        # waits behind the turn that was already running for that session.
        live._enqueue(_payload("second"))
        await asyncio.sleep(0.1)
        assert live.seen == ["first"]

        live.gate("first").set()
        await asyncio.wait_for(live.started_event("second").wait(), 2)
        assert live.seen == ["first", "second"]
        assert live.stop_calls == 0
    finally:
        await _shutdown(new, old, channel=live)


async def test_update_config_false_means_restart():
    """WhatsApp/Signal return False for a dead client or a restart-only
    field: the channel must take upstream's stop-then-start path."""
    live = _FakeInProcessChannel(update_result=False)
    placeholder = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(placeholder)
    try:
        assert await new.carry_over_from(old) == []
        assert len(live.update_calls) == 1
        assert old._find_channel("whatsapp") is live
        assert new._find_channel("whatsapp") is placeholder
        # Upstream flow: stop old, then start the fresh instance.
        assert await old.quiesce()
        await old.stop_all()
        assert live.stop_calls == 1
    finally:
        await _shutdown(new, old, channel=live)


async def test_in_place_update_keeps_the_connection():
    live = _FakeInProcessChannel(update_result=True)
    old = await _live_manager(live)
    new = _candidate(_FakeInProcessChannel(), require_mention=True)
    try:
        assert await new.carry_over_from(old) == ["whatsapp"]
        assert live.update_calls[0].require_mention is True
        assert new._find_channel("whatsapp") is live
        assert live.stop_calls == 0
    finally:
        await _shutdown(new, old, channel=live)


async def test_changed_config_without_update_hook_means_restart():
    live = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(_FakeInProcessChannel(), require_mention=True)
    try:
        assert await new.carry_over_from(old) == []
        assert old._find_channel("whatsapp") is live
    finally:
        await _shutdown(new, old, channel=live)


async def test_disabled_channel_is_not_carried():
    live = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = ChannelManager([])
    new._workspace_config = _config(enabled=False)
    try:
        assert await new.carry_over_from(old) == []
        assert old._find_channel("whatsapp") is live
    finally:
        await _shutdown(new, old, channel=live)


async def test_failed_handoff_hands_the_channel_back():
    live = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(_FakeInProcessChannel())
    try:
        live._enqueue(_payload("first"))
        await asyncio.wait_for(live.started_event("first").wait(), 2)
        carried = await new.carry_over_from(old)
        assert carried == ["whatsapp"]

        # The candidate is rejected: give the channel back before it stops.
        await new.hand_back_to(old, carried)
        assert old._find_channel("whatsapp") is live
        assert new._find_channel("whatsapp") is None
        await new.stop_all()
        assert live.stop_calls == 0

        # The old manager serves again, still ordered behind the turn.
        live._enqueue(_payload("second"))
        await asyncio.sleep(0.1)
        assert live.seen == ["first"]
        live.gate("first").set()
        await asyncio.wait_for(live.started_event("second").wait(), 2)
    finally:
        await _shutdown(new, old, channel=live)


async def test_scheduled_enqueue_follows_the_channel():
    """A callback already scheduled on the loop by a platform thread when
    the channel moved must not be dropped by the old manager."""
    live = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(_FakeInProcessChannel())
    try:
        stale_callback = live._enqueue  # bound to the old manager
        assert await new.carry_over_from(old) == ["whatsapp"]
        stale_callback(_payload("late"))
        await asyncio.wait_for(live.started_event("late").wait(), 2)
    finally:
        await _shutdown(new, old, channel=live)


async def test_outgoing_manager_still_reaches_the_carried_channel():
    """A turn still running on the old workspace sends through
    ``old_ws.channel_manager``; that lookup must follow the channel."""
    live = _FakeInProcessChannel()
    old = await _live_manager(live)
    new = _candidate(_FakeInProcessChannel())
    try:
        assert await new.carry_over_from(old) == ["whatsapp"]
        assert await old.get_channel("whatsapp") is live
        assert await new.get_channel("whatsapp") is live
        # Ownership checks do not follow the chain.
        assert old._find_channel("whatsapp") is None
        assert await old.get_channel("telegram") is None
    finally:
        await _shutdown(new, old, channel=live)


@pytest.mark.parametrize("key", ["telegram", "matrix"])
async def test_non_builtin_keys_follow_upstream(key):
    live = _FakeInProcessChannel()
    live.channel = key
    old = ChannelManager([live])
    old._workspace_config = SimpleNamespace(channels={key: {"enabled": True}})
    old._started_channels.add(id(live))
    placeholder = _FakeInProcessChannel()
    placeholder.channel = key
    new = ChannelManager([placeholder])
    new._workspace_config = SimpleNamespace(channels={key: {"enabled": True}})

    assert await new.carry_over_from(old) == []
    assert old._find_channel(key) is live


# ---------------------------------------------------------------------------
# MultiAgentManager.reload_agent wiring
# ---------------------------------------------------------------------------


def _fake_workspace(channel_manager):
    from unittest.mock import AsyncMock, MagicMock

    from qwenpaw.config.config import AgentProfileConfig

    ws = MagicMock()
    ws.config = AgentProfileConfig(id="agent", name="Agent")
    ws.config.running.light_context_config.strategy = "native"
    ws.start_history_retention = AsyncMock()
    ws.start = AsyncMock()
    ws.stop = AsyncMock()
    ws.cancel_active_requests = AsyncMock()
    ws.set_manager = MagicMock()
    ws.set_task_tracker = MagicMock()
    ws.set_reusable_components = AsyncMock()
    ws.channel_manager = channel_manager
    ws._service_manager.services.get.return_value = None
    ws._service_manager.get_reusable_services.return_value = {}
    ws.task_tracker.snapshot_active_tasks = AsyncMock(return_value=[])
    return ws


def _reload_manager(monkeypatch, old_ws):
    from unittest.mock import AsyncMock, MagicMock

    from qwenpaw.app.multi_agent_manager import MultiAgentManager

    mgr = MultiAgentManager()
    mgr.agents["agent"] = old_ws
    profile = SimpleNamespace(workspace_dir="/tmp/ws/agent")
    monkeypatch.setattr(
        "qwenpaw.app.multi_agent_manager.load_config",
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
    return mgr


async def test_reload_keeps_live_channel_connected(monkeypatch):
    from qwenpaw.app.multi_agent_manager import ReloadResult

    live = _FakeInProcessChannel()
    old_cm = await _live_manager(live)
    placeholder = _FakeInProcessChannel()
    new_cm = _candidate(placeholder)
    old_ws, new_ws = _fake_workspace(old_cm), _fake_workspace(new_cm)
    mgr = _reload_manager(monkeypatch, old_ws)
    mgr._create_workspace = lambda agent_id, workspace_dir: new_ws
    try:
        # A turn is running on the channel while the config is saved.
        live._enqueue(_payload("first"))
        await asyncio.wait_for(live.started_event("first").wait(), 2)

        assert await mgr.reload_agent("agent") is ReloadResult.RELOADED

        assert mgr.agents["agent"] is new_ws
        assert new_cm._find_channel("whatsapp") is live
        assert live.stop_calls == 0 and live.start_calls == 1
        assert placeholder.start_calls == 0
        assert live.seen == ["first"]  # still running, not cancelled
    finally:
        await _shutdown(new_cm, old_cm, channel=live)


async def test_failed_reload_returns_channel_to_old_instance(monkeypatch):
    from qwenpaw.app.multi_agent_manager import ReloadResult

    live = _FakeInProcessChannel()
    old_cm = await _live_manager(live)
    new_cm = _candidate(_FakeInProcessChannel())
    old_ws, new_ws = _fake_workspace(old_cm), _fake_workspace(new_cm)
    mgr = _reload_manager(monkeypatch, old_ws)
    mgr._create_workspace = lambda agent_id, workspace_dir: new_ws

    async def failing_start_all():
        raise RuntimeError("candidate channels failed to start")

    new_cm.start_all = failing_start_all
    try:
        assert await mgr.reload_agent("agent") is ReloadResult.NOT_RUNNING

        assert mgr.agents["agent"] is old_ws
        assert old_cm._find_channel("whatsapp") is live
        assert live.stop_calls == 0
        # The old instance accepts input again.
        live._enqueue(_payload("after"))
        await asyncio.wait_for(live.started_event("after").wait(), 2)
    finally:
        await _shutdown(new_cm, old_cm, channel=live)
