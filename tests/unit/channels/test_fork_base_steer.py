# -*- coding: utf-8 -*-
"""Fork-only BaseChannel behaviour: steer mode and per-session concurrency.

Upstream v2.3.0 deleted ``tests/unit/channels/test_base_core.py`` (its
generic BaseChannel coverage moved to the channel host / contract suites).
The fork had added the tests below to that file; they cover behaviour that
exists only in the fork and is still load-bearing after the merge:

* ``same_session_mode == "steer"`` in ``BaseChannel._consume_with_tracker``
  (inject into the active run, race recovery, forced serial start);
* ``BaseChannel.get_max_concurrent_runs`` (sizes the queue worker pool; the
  steer-mode DM widening is what lets a sibling message reach the steer
  path at all);
* the turn-scoped duplicate-text drop keeping its state JSON-safe, because
  ``IsolatedChannelProxy`` ships ``meta`` to plugin processes as JSON.
"""
# pylint: disable=redefined-outer-name,protected-access,unused-argument
# pylint: disable=reimported,broad-exception-raised,using-constant-test
from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from qwenpaw.app.channels.base import BaseChannel, ProcessHandler
from qwenpaw.app.channels.console.channel import ConsoleChannel


@pytest.fixture
def mock_process() -> ProcessHandler:
    """Mock agent processing flow, returns simple text response."""

    async def process(_request: Any):
        from qwenpaw.schemas import (
            RunStatus,
            Event,
            Message,
            MessageType,
            Role,
            TextContent,
            ContentType,
        )

        yield Event(
            object="message",
            status=RunStatus.Completed,
            type="message.completed",
            id="test-1",
            created_at=1234567890,
            message=Message(
                type=MessageType.MESSAGE,
                role=Role.ASSISTANT,
                content=[
                    TextContent(type=ContentType.TEXT, text="Test response"),
                ],
            ),
        )

    return process


@pytest.fixture
def base_channel(mock_process) -> BaseChannel:
    """ConsoleChannel is the simplest concrete BaseChannel."""
    return ConsoleChannel(
        process=mock_process,
        enabled=True,
        bot_prefix="[TEST] ",
    )


@pytest.mark.asyncio
class TestConsumeWithTrackerSteer:
    """``same_session_mode == "steer"`` in ``_consume_with_tracker``."""

    async def test_consume_with_tracker_steer_injects_into_active_run(
        self,
        base_channel,
    ):
        """Steer mode injects sibling msg via enqueue_pending_input."""
        mock_workspace = MagicMock()
        mock_workspace.config = MagicMock()
        mock_workspace.config.running = MagicMock(same_session_mode="steer")
        mock_chat_manager = AsyncMock()

        attach_calls: list = []
        injected: list = []

        async def mock_attach_or_start(*args, **kwargs):
            attach_calls.append((args, kwargs))
            return (MagicMock(), True)

        async def mock_enqueue_pending_input(chat_id, msgs):
            injected.append((chat_id, msgs))
            # Active run found → return a fake subscriber queue.
            return MagicMock()

        async def mock_detach_subscriber(*_args, **_kwargs):
            return None

        async def mock_stream(*args, **kwargs):
            if False:
                yield None
            return

        mock_task_tracker = MagicMock()
        mock_task_tracker.attach_or_start = mock_attach_or_start
        mock_task_tracker.enqueue_pending_input = mock_enqueue_pending_input
        mock_task_tracker.detach_subscriber = mock_detach_subscriber
        mock_task_tracker.stream_from_queue = mock_stream

        mock_workspace.chat_manager = mock_chat_manager
        mock_workspace.task_tracker = mock_task_tracker
        mock_chat_manager.get_or_create_chat.return_value = MagicMock(
            id="chat-grp",
        )

        base_channel.set_workspace(mock_workspace)
        mock_request = MagicMock(
            session_id="whatsapp:group:abc",
            user_id="userY",
            channel="whatsapp",
        )
        mock_payload = {"content_parts": []}

        with patch.object(
            base_channel,
            "_extract_chat_name",
            return_value="Group Chat",
        ), patch.object(
            base_channel,
            "_payload_to_agentscope_msgs",
            return_value=[MagicMock()],
        ):
            await base_channel._consume_with_tracker(
                mock_request,
                mock_payload,
            )

        assert injected, "expected enqueue_pending_input to be called"
        assert injected[0][0] == "chat-grp"
        # No new run should be started when steer succeeds.
        assert not attach_calls, "attach_or_start must NOT run after steer"

    async def test_consume_with_tracker_steer_falls_back_when_no_active_run(
        self,
        base_channel,
    ):
        """Steer mode with no active run starts fresh with max_concurrent=1."""
        mock_workspace = MagicMock()
        mock_workspace.config = MagicMock()
        mock_workspace.config.running = MagicMock(same_session_mode="steer")
        mock_chat_manager = AsyncMock()

        attach_calls: list = []

        async def mock_attach_or_start(*args, **kwargs):
            attach_calls.append((args, kwargs))
            return (MagicMock(), True)

        async def mock_enqueue_pending_input(*args, **kwargs):
            return None  # no active run

        async def mock_stream(*args, **kwargs):
            if False:
                yield None
            return

        mock_task_tracker = MagicMock()
        mock_task_tracker.attach_or_start = mock_attach_or_start
        mock_task_tracker.enqueue_pending_input = mock_enqueue_pending_input
        mock_task_tracker.stream_from_queue = mock_stream

        mock_workspace.chat_manager = mock_chat_manager
        mock_workspace.task_tracker = mock_task_tracker
        mock_chat_manager.get_or_create_chat.return_value = MagicMock(
            id="chat-fresh",
        )

        base_channel.set_workspace(mock_workspace)
        mock_request = MagicMock(
            session_id="whatsapp:group:fresh",
            user_id="userX",
            channel="whatsapp",
        )
        mock_payload = {"content_parts": []}

        with patch.object(
            base_channel,
            "_extract_chat_name",
            return_value="Group Chat",
        ), patch.object(
            base_channel,
            "_payload_to_agentscope_msgs",
            return_value=[MagicMock()],
        ):
            await base_channel._consume_with_tracker(
                mock_request,
                mock_payload,
            )

        # Steer empty -> attach_or_start gets called with max_concurrent_runs=1.
        assert attach_calls, "attach_or_start should run when no active run"
        kwargs = attach_calls[0][1]
        assert kwargs.get("max_concurrent_runs") == 1

    async def test_consume_with_tracker_steer_detaches_subscriber_queue(
        self,
        base_channel,
    ):
        """Steer inject must release the subscriber queue returned by
        ``enqueue_pending_input``: push channels do not consume that
        SSE stream, so leaving it attached would accumulate buffered
        events for the lifetime of the run."""
        mock_workspace = MagicMock()
        mock_workspace.config = MagicMock()
        mock_workspace.config.running = MagicMock(same_session_mode="steer")
        mock_chat_manager = AsyncMock()

        injected_queue = MagicMock(name="steer_subscriber_queue")
        detached: list = []

        async def mock_enqueue_pending_input(*_args, **_kwargs):
            return injected_queue

        async def mock_detach_subscriber(chat_id, queue):
            detached.append((chat_id, queue))

        async def mock_attach_or_start(*_args, **_kwargs):
            return (MagicMock(), True)

        async def mock_stream(*_args, **_kwargs):
            if False:
                yield None
            return

        mock_task_tracker = MagicMock()
        mock_task_tracker.enqueue_pending_input = mock_enqueue_pending_input
        mock_task_tracker.detach_subscriber = mock_detach_subscriber
        mock_task_tracker.attach_or_start = mock_attach_or_start
        mock_task_tracker.stream_from_queue = mock_stream

        mock_workspace.chat_manager = mock_chat_manager
        mock_workspace.task_tracker = mock_task_tracker
        mock_chat_manager.get_or_create_chat.return_value = MagicMock(
            id="chat-leak",
        )

        base_channel.set_workspace(mock_workspace)
        mock_request = MagicMock(
            session_id="signal:group:leak",
            user_id="userZ",
            channel="signal",
        )
        mock_payload = {"content_parts": []}

        with patch.object(
            base_channel,
            "_extract_chat_name",
            return_value="Leak Test",
        ), patch.object(
            base_channel,
            "_payload_to_agentscope_msgs",
            return_value=[MagicMock()],
        ):
            await base_channel._consume_with_tracker(
                mock_request,
                mock_payload,
            )

        assert detached == [("chat-leak", injected_queue)], (
            "expected detach_subscriber call for the queue returned by "
            "enqueue_pending_input"
        )

    async def test_consume_with_tracker_steer_retries_when_attach_loses_race(
        self,
        base_channel,
    ):
        """Race recovery: enqueue→attach loses to a sibling, retry inject."""
        mock_workspace = MagicMock()
        mock_workspace.config = MagicMock()
        mock_workspace.config.running = MagicMock(same_session_mode="steer")
        mock_chat_manager = AsyncMock()

        recovered_queue = MagicMock(name="recovered_queue")
        enqueue_calls: list = []
        attach_calls: list = []
        detached: list = []

        async def mock_enqueue_pending_input(chat_id, msgs):
            enqueue_calls.append((chat_id, msgs))
            # First call: no active run. Second call: sibling started.
            if len(enqueue_calls) == 1:
                return None
            return recovered_queue

        async def mock_attach_or_start(*_args, **kwargs):
            attach_calls.append(kwargs)
            # Sibling won the race: is_new=False forces the retry path.
            return (MagicMock(name="loser_queue"), False)

        async def mock_detach_subscriber(chat_id, queue):
            detached.append((chat_id, queue))

        async def mock_stream(*_args, **_kwargs):
            if False:
                yield None
            return

        mock_task_tracker = MagicMock()
        mock_task_tracker.enqueue_pending_input = mock_enqueue_pending_input
        mock_task_tracker.attach_or_start = mock_attach_or_start
        mock_task_tracker.detach_subscriber = mock_detach_subscriber
        mock_task_tracker.stream_from_queue = mock_stream

        mock_workspace.chat_manager = mock_chat_manager
        mock_workspace.task_tracker = mock_task_tracker
        mock_chat_manager.get_or_create_chat.return_value = MagicMock(
            id="chat-race",
        )

        base_channel.set_workspace(mock_workspace)
        mock_request = MagicMock(
            session_id="whatsapp:group:race",
            user_id="userR",
            channel="whatsapp",
        )
        mock_payload = {"content_parts": []}

        with patch.object(
            base_channel,
            "_extract_chat_name",
            return_value="Race Test",
        ), patch.object(
            base_channel,
            "_payload_to_agentscope_msgs",
            return_value=[MagicMock()],
        ):
            await base_channel._consume_with_tracker(
                mock_request,
                mock_payload,
            )

        # Both enqueues happened: first lost the race, second recovered.
        assert len(enqueue_calls) == 2, (
            "expected retry inject after attach_or_start returned is_new=False"
        )
        assert len(attach_calls) == 1, (
            "expected one attach_or_start call between the two enqueues"
        )
        # The recovered queue must be detached so it does not linger.
        assert ("chat-race", recovered_queue) in detached, (
            "expected detach_subscriber for the recovered queue"
        )

    async def test_consume_with_tracker_steer_bounds_repeated_race_loss(
        self,
        base_channel,
    ):
        """If both enqueue and attach repeatedly lose the race (highly
        unlikely under normal load), the loop bounds itself and exits
        cleanly rather than spinning forever."""
        mock_workspace = MagicMock()
        mock_workspace.config = MagicMock()
        mock_workspace.config.running = MagicMock(same_session_mode="steer")
        mock_chat_manager = AsyncMock()

        enqueue_calls: list = []
        attach_calls: list = []

        async def mock_enqueue_pending_input(chat_id, msgs):
            enqueue_calls.append((chat_id, msgs))
            return None  # always misses

        async def mock_attach_or_start(*_args, **kwargs):
            attach_calls.append(kwargs)
            return (MagicMock(), False)  # always loses

        async def mock_detach_subscriber(*_args, **_kwargs):
            return None

        async def mock_stream(*_args, **_kwargs):
            if False:
                yield None
            return

        mock_task_tracker = MagicMock()
        mock_task_tracker.enqueue_pending_input = mock_enqueue_pending_input
        mock_task_tracker.attach_or_start = mock_attach_or_start
        mock_task_tracker.detach_subscriber = mock_detach_subscriber
        mock_task_tracker.stream_from_queue = mock_stream

        mock_workspace.chat_manager = mock_chat_manager
        mock_workspace.task_tracker = mock_task_tracker
        mock_chat_manager.get_or_create_chat.return_value = MagicMock(
            id="chat-bounded",
        )

        base_channel.set_workspace(mock_workspace)
        mock_request = MagicMock(
            session_id="signal:group:bounded",
            user_id="userB",
            channel="signal",
        )
        mock_payload = {"content_parts": []}

        with patch.object(
            base_channel,
            "_extract_chat_name",
            return_value="Bounded",
        ), patch.object(
            base_channel,
            "_payload_to_agentscope_msgs",
            return_value=[MagicMock()],
        ):
            await base_channel._consume_with_tracker(
                mock_request,
                mock_payload,
            )

        # Loop bounded by 3 iterations; both paths losing every time
        # produces at most 3 of each call, then the warning path.
        assert 1 <= len(enqueue_calls) <= 3
        assert 1 <= len(attach_calls) <= 3

    async def test_consume_with_tracker_steer_forces_serial_on_empty_msgs(
        self,
        base_channel,
    ):
        """Steer mode must still force ``max_concurrent_runs=1`` when
        payload conversion yields no msgs. Otherwise a malformed steer
        payload would silently fall back to bounded-parallel children,
        defeating the steer semantic for that chat."""
        mock_workspace = MagicMock()
        mock_workspace.config = MagicMock()
        mock_workspace.config.running = MagicMock(same_session_mode="steer")
        mock_chat_manager = AsyncMock()

        attach_calls: list = []
        enqueue_calls: list = []

        async def mock_attach_or_start(*_args, **kwargs):
            attach_calls.append(kwargs)
            return (MagicMock(), True)

        async def mock_enqueue_pending_input(*args, **_kwargs):
            enqueue_calls.append(args)
            return None

        async def mock_detach_subscriber(*_args, **_kwargs):
            return None

        async def mock_stream(*_args, **_kwargs):
            if False:
                yield None
            return

        mock_task_tracker = MagicMock()
        mock_task_tracker.attach_or_start = mock_attach_or_start
        mock_task_tracker.enqueue_pending_input = mock_enqueue_pending_input
        mock_task_tracker.detach_subscriber = mock_detach_subscriber
        mock_task_tracker.stream_from_queue = mock_stream

        mock_workspace.chat_manager = mock_chat_manager
        mock_workspace.task_tracker = mock_task_tracker
        mock_chat_manager.get_or_create_chat.return_value = MagicMock(
            id="chat-empty-steer",
        )

        base_channel.set_workspace(mock_workspace)
        mock_request = MagicMock(
            session_id="signal:group:empty",
            user_id="userE",
            channel="signal",
        )
        # Payload claims a higher concurrency budget — steer must override.
        mock_payload = {"content_parts": [], "max_concurrent_runs": 3}

        with patch.object(
            base_channel,
            "_extract_chat_name",
            return_value="Empty Steer",
        ), patch.object(
            base_channel,
            "_payload_to_agentscope_msgs",
            return_value=[],  # conversion yields no msgs
        ), patch.object(
            base_channel,
            "get_payload_max_concurrent_runs",
            return_value=3,
        ):
            await base_channel._consume_with_tracker(
                mock_request,
                mock_payload,
            )

        # No enqueue (empty pending_msgs short-circuits the steer branch).
        assert not enqueue_calls
        # attach_or_start must have been called with max_concurrent_runs=1
        # despite the payload requesting 3.
        assert attach_calls, "expected attach_or_start to start a fresh run"
        assert attach_calls[0].get("max_concurrent_runs") == 1, (
            "steer mode must force serial even when pending_msgs is empty"
        )


class TestGetMaxConcurrentRuns:
    """
    get_max_concurrent_runs tests.

    Sizes the UnifiedQueueManager worker pool per session.  The steer-mode
    DM widening here is load-bearing: with a single worker, a sibling DM
    arriving while a run is active waits in the queue and never reaches
    ``_consume_with_tracker``, so it cannot be steered.  Promoting DMs in
    steer mode lets siblings reach the steer path.
    """

    def _channel_with_mode(self, mode: str | None) -> BaseChannel:
        ch = ConsoleChannel(
            process=lambda *a, **k: None,  # type: ignore[arg-type]
            enabled=True,
            bot_prefix="[TEST] ",
        )
        if mode is None:
            ch.set_workspace(None)
        else:
            ws = MagicMock()
            ws.config = MagicMock()
            ws.config.running = MagicMock(same_session_mode=mode)
            ch.set_workspace(ws)
        return ch

    def test_dm_serial_in_parallel_mode(self):
        """Default DM behavior stays serial (max_concurrent=1)."""
        ch = self._channel_with_mode("parallel")
        payload = {"session_id": "whatsapp:+85211112222"}
        assert ch.get_max_concurrent_runs(payload) == 1

    def test_dm_promoted_in_steer_mode(self):
        """In steer mode, DMs widen to the group concurrency budget so a
        sibling DM can reach _consume_with_tracker mid-run instead of
        waiting behind the active worker."""
        ch = self._channel_with_mode("steer")
        ch.group_session_max_concurrent_runs = 3
        payload = {"session_id": "whatsapp:+85211112222"}
        assert ch.get_max_concurrent_runs(payload) == 3

    def test_group_unaffected_by_mode(self):
        """Groups use the configured budget regardless of session mode."""
        ch_parallel = self._channel_with_mode("parallel")
        ch_parallel.group_session_max_concurrent_runs = 3
        ch_steer = self._channel_with_mode("steer")
        ch_steer.group_session_max_concurrent_runs = 3
        payload = {"session_id": "whatsapp:group:abc"}
        assert ch_parallel.get_max_concurrent_runs(payload) == 3
        assert ch_steer.get_max_concurrent_runs(payload) == 3

    def test_slash_command_stays_serial_even_in_steer(self):
        """Control commands always serial — promoting them would let
        /stop and /new race the run they are meant to interrupt."""
        ch = self._channel_with_mode("steer")
        ch.group_session_max_concurrent_runs = 3
        payload = {"session_id": "whatsapp:+85211112222"}
        assert (
            ch.get_max_concurrent_runs(payload, query="/stop") == 1
        )

    def test_low_priority_stays_serial_even_in_steer(self):
        """Below normal priority (e.g. system / control), stay serial."""
        ch = self._channel_with_mode("steer")
        ch.group_session_max_concurrent_runs = 3
        payload = {"session_id": "whatsapp:+85211112222"}
        assert ch.get_max_concurrent_runs(payload, priority_level=10) == 1


class TestDuplicateTextDropState:
    """The mid-turn duplicate-text drop must keep ``meta`` JSON-safe."""

    def _parts(self, *texts: str):
        from qwenpaw.schemas import ContentType, TextContent

        return [TextContent(type=ContentType.TEXT, text=t) for t in texts]

    def test_duplicate_long_text_dropped_within_one_turn(self, base_channel):
        meta: dict = {}
        text = "I am going to look this up for you right now."
        first = base_channel._drop_duplicate_text_parts(
            self._parts(text),
            meta,
        )
        second = base_channel._drop_duplicate_text_parts(
            self._parts(text, "ok"),
            meta,
        )
        assert [p.text for p in first] == [text]
        # The repeat is dropped; short lines always pass.
        assert [p.text for p in second] == ["ok"]

    def test_state_survives_strict_json(self, base_channel):
        """``IsolatedChannelProxy._route`` sends ``meta`` over JSON-RPC; a
        ``set`` in it raised ``TypeError`` on every proactive send."""
        meta: dict = {}
        base_channel._drop_duplicate_text_parts(
            self._parts("A sufficiently long sentence to be tracked."),
            meta,
        )
        assert isinstance(meta["_sent_text_hashes"], list)
        json.dumps(meta, allow_nan=False)

    def test_legacy_set_state_is_normalised(self, base_channel):
        text = "A sufficiently long sentence to be tracked."
        meta: dict = {}
        base_channel._drop_duplicate_text_parts(self._parts(text), meta)
        meta["_sent_text_hashes"] = set(meta["_sent_text_hashes"])
        out = base_channel._drop_duplicate_text_parts(self._parts(text), meta)
        assert out == []
        assert isinstance(meta["_sent_text_hashes"], list)


class TestQueueCancellationFindsChildRun:
    """Upstream's ``stream_from_queue(cancel_run=True)`` must cancel the
    producer of a fork bounded-parallel run, which is registered under a
    concrete child key (``<chat>::run:<id>``), not the chat key."""

    @pytest.mark.parametrize("max_concurrent_runs", [1, 3])
    async def test_cancelled_consumer_cancels_its_producer(
        self,
        max_concurrent_runs,
    ):
        import asyncio

        from qwenpaw.app.task_tracker import TaskTracker

        tracker = TaskTracker()
        producing = asyncio.Event()
        cancelled = asyncio.Event()

        async def stream(_payload):
            producing.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            yield "never"  # pragma: no cover

        queue, is_new = await tracker.attach_or_start(
            "chat-1",
            {"p": 1},
            stream,
            max_concurrent_runs=max_concurrent_runs,
            channel_id="whatsapp",
        )
        assert is_new

        async def consume():
            async for _ in tracker.stream_from_queue(
                queue,
                "chat-1",
                cancel_run=True,
            ):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(producing.wait(), 2)
        assert await tracker.get_status("chat-1") == "running"

        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        assert cancelled.is_set()
        assert await tracker.get_status("chat-1") == "idle"

    async def test_stop_reaches_child_runs_with_reason(self):
        import asyncio

        from qwenpaw.app.task_tracker import TaskTracker

        tracker = TaskTracker()
        producing = asyncio.Event()

        async def stream(_payload):
            producing.set()
            await asyncio.Event().wait()
            yield "never"  # pragma: no cover

        await tracker.attach_or_start(
            "chat-1",
            {"p": 1},
            stream,
            max_concurrent_runs=3,
        )
        await asyncio.wait_for(producing.wait(), 2)

        assert await tracker.request_stop("chat-1", reason="user") is True
        assert await tracker.get_status("chat-1") == "idle"


@pytest.mark.asyncio
async def test_a_channel_turn_is_started_with_its_conversation(base_channel):
    """The tracker is told which conversation a turn answers, so the turn
    can be woken again if the system has to stop it."""
    from types import SimpleNamespace

    from qwenpaw.app.task_wake import WakeTarget

    attach_calls: list = []

    async def mock_attach_or_start(*args, **kwargs):
        attach_calls.append((args, kwargs))
        return (MagicMock(), False)

    mock_workspace = MagicMock()
    mock_workspace.agent_id = "default"
    mock_workspace.config.running = MagicMock(same_session_mode="parallel")
    mock_workspace.chat_manager = AsyncMock()
    mock_workspace.chat_manager.get_or_create_chat.return_value = MagicMock(
        id="chat-1",
    )
    mock_workspace.task_tracker = MagicMock()
    mock_workspace.task_tracker.attach_or_start = mock_attach_or_start
    mock_workspace.task_tracker.detach_subscriber = AsyncMock()
    base_channel.set_workspace(mock_workspace)
    request = SimpleNamespace(
        session_id="whatsapp:group:1@g.us",
        user_id="+100",
        channel="whatsapp",
        channel_meta={"chat_jid": "1@g.us", "is_group": True},
    )

    with patch.object(
        base_channel,
        "_extract_chat_name",
        return_value="Group Chat",
    ):
        await base_channel._consume_with_tracker(request, {})

    assert attach_calls[0][1]["resume_target"] == WakeTarget(
        agent_id="default",
        session_id="whatsapp:group:1@g.us",
        user_id="+100",
        channel="whatsapp",
        channel_meta={"chat_jid": "1@g.us", "is_group": True},
        depth=1,
    )
