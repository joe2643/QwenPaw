# -*- coding: utf-8 -*-
"""Task tracker for background runs: streaming, reconnect, multi-subscriber.

``run_key`` is typically ``ChatSpec.id`` (chat_id). Per run: task, queues,
event buffer. Reconnects get buffer replay + new events. Cleanup when task
completes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Optional,
)

logger = logging.getLogger(__name__)

_SENTINEL = None

# Indirection so tests can simulate a failing task creation without
# patching the process-wide ``asyncio`` module.
_create_task = asyncio.create_task

# Emitted to reconnect subscribers right after the buffered events, so
# the client can render the replayed part instantly (no token-by-token
# re-animation) and switch to live streaming afterwards.
REPLAY_END_SSE = f"data: {json.dumps({'type': 'replay_end'})}\n\n"


@dataclass
class _RunState:
    """Per-run state (task, queues, buffer), guarded by tracker lock."""

    task: asyncio.Future
    queues: list[asyncio.Queue] = field(default_factory=list)
    buffer: list[str] = field(default_factory=list)
    pending_inputs: list[Any] = field(default_factory=list)
    parent_key: str | None = None
    # Set once the producer task emits its first SSE event. Steer input
    # that arrives before this is technically pre-stream and will be
    # picked up by the very first ``_drain_pending_steer_messages`` at
    # the top of ``_reasoning``.
    streaming_started: bool = False
    # Set true while the agent is inside a compaction LLM call (driven
    # by ``LightContextManager.pre_reasoning``). Steer input is still
    # accepted but is logged so timing is observable in logs.
    compacting: bool = False
    start_time: Optional[datetime] = None
    finish_time: Optional[datetime] = None
    owner: object | None = None
    channel_id: str | None = None
    # The conversation this run answers, when the caller named one: what
    # is woken again if the system has to stop the run.
    resume_target: Any | None = None


@dataclass(frozen=True)
class ActiveRun:
    """A running task and the conversation it was started for."""

    task: asyncio.Future
    resume_target: Any | None = None


class TaskTracker:
    """Per-agent tracker: run_key -> RunState.

    All mutations to _runs under _lock. Producer broadcasts under lock.
    Subscribers use unbounded per-connection queues; disconnect removes them
    via :meth:`detach_subscriber`. A workspace reload reuses the same tracker
    so active runs remain reconnectable.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._runs: dict[str, _RunState] = {}
        self._child_runs: dict[str, set[str]] = {}
        self._queue_run_keys = weakref.WeakKeyDictionary()
        self._global_last_run_at: Optional[datetime] = None
        self._global_last_finish_at: Optional[datetime] = None

    @property
    def lock(self) -> asyncio.Lock:
        return self._lock

    async def get_status(self, run_key: str) -> str:
        """Return ``'idle'`` or ``'running'``."""
        async with self._lock:
            state = self._runs.get(run_key)
            child_keys = self._active_child_keys_locked(run_key)
            if child_keys:
                return "running"
        if state is None or state.task.done():
            return "idle"
        return "running"

    async def get_global_status(self) -> dict:
        """Get global agent status summary.

        Returns:
            dict with keys:
                - status: 'idle' | 'running'
                - running_task_count: int
                - last_run_at: Optional[datetime]
                - last_finish_at: Optional[datetime]
        """
        async with self._lock:
            running_count = sum(
                1 for state in self._runs.values() if not state.task.done()
            )
            status = "running" if running_count > 0 else "idle"

            return {
                "status": status,
                "running_task_count": running_count,
                "last_run_at": self._global_last_run_at,
                "last_finish_at": self._global_last_finish_at,
            }

    async def has_active_tasks(self) -> bool:
        """Check if any tasks are currently running.

        Returns:
            bool: True if any tasks are active, False otherwise
        """
        async with self._lock:
            for state in self._runs.values():
                if not state.task.done():
                    return True
            return False

    async def has_active_tasks_excluding(
        self,
        excluded_task: asyncio.Future | None,
    ) -> bool:
        """Check for active tasks other than ``excluded_task``."""
        async with self._lock:
            return any(
                not state.task.done() and state.task is not excluded_task
                for state in self._runs.values()
            )

    async def list_active_tasks(self) -> list[str]:
        """List all currently running task keys.

        Returns:
            list[str]: List of active run_keys
        """
        async with self._lock:
            return [
                run_key
                for run_key, state in self._runs.items()
                if not state.task.done()
            ]

    async def snapshot_active_tasks(
        self,
        owner: object | None = None,
        channel_id: str | None = None,
    ) -> dict[str, asyncio.Future]:
        """Return the currently active tasks without tracking later runs."""
        async with self._lock:
            return {
                run_key: state.task
                for run_key, state in self._runs.items()
                if not state.task.done()
                and (owner is None or state.owner is owner)
                and (channel_id is None or state.channel_id == channel_id)
            }

    async def snapshot_active_runs(
        self,
        owner: object | None = None,
    ) -> dict[str, ActiveRun]:
        """The currently active runs with the conversation each answers."""
        async with self._lock:
            return {
                run_key: ActiveRun(state.task, state.resume_target)
                for run_key, state in self._runs.items()
                if not state.task.done()
                and (owner is None or state.owner is owner)
            }

    async def wait_tasks_done(
        self,
        tasks: list[asyncio.Future],
        timeout: float = 300.0,
    ) -> bool:
        """Wait for a fixed task snapshot without cancelling on timeout."""
        if not tasks:
            return True

        async def _wait_snapshot() -> None:
            await asyncio.gather(
                *(asyncio.shield(task) for task in tasks),
                return_exceptions=True,
            )

        try:
            await asyncio.wait_for(_wait_snapshot(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def wait_all_done(self, timeout: float = 300.0) -> bool:
        """Wait for all active tasks to complete.

        Args:
            timeout: Maximum time to wait in seconds (default: 300s = 5min)

        Returns:
            bool: True if all tasks completed, False if timeout occurred
        """

        async def _wait_loop() -> None:
            while await self.has_active_tasks():
                await asyncio.sleep(0.5)

        try:
            await asyncio.wait_for(_wait_loop(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def attach(self, run_key: str) -> asyncio.Queue | None:
        """Attach to an existing run.

        Returns a new queue pre-filled with the event buffer plus a
        ``replay_end`` marker, or ``None`` if no run is active for
        *run_key*.
        """
        async with self._lock:
            concrete_key, state = self._select_attach_state_locked(run_key)
            if state is None or state.task.done():
                return None
            q: asyncio.Queue = asyncio.Queue()
            for sse in state.buffer:
                q.put_nowait(sse)
            q.put_nowait(REPLAY_END_SSE)
            state.queues.append(q)
            self._queue_run_keys[q] = concrete_key
            return q

    async def detach_subscriber(
        self,
        run_key: str,
        queue: asyncio.Queue,
    ) -> None:
        """Remove *queue* from *run_key*'s subscriber list.

        Idempotent if the run ended or *queue* was already removed.
        """
        async with self._lock:
            concrete_key = self._queue_run_keys.get(queue, run_key)
            state = self._runs.get(concrete_key)
            if state is None:
                return
            try:
                state.queues.remove(queue)
            except ValueError:
                pass
            self._queue_run_keys.pop(queue, None)

    async def request_stop(
        self,
        run_key: str,
        *,
        reason: str = "user",
    ) -> bool:
        """Cancel the run. Returns ``True`` if it was running."""
        logger.debug("[STOP] request_stop called for run_key=%s", run_key)
        async with self._lock:
            target_keys = [run_key]
            target_keys.extend(sorted(self._child_runs.get(run_key, set())))
            states = [
                self._runs[key]
                for key in target_keys
                if key in self._runs and not self._runs[key].task.done()
            ]
            logger.debug(
                "[STOP] run_key=%s running_count=%s",
                run_key,
                len(states),
            )
            if not states:
                logger.debug(
                    "[STOP] Cannot stop run_key=%s (not running)",
                    run_key,
                )
                return False
            logger.debug(
                "[STOP] Calling task.cancel() for run_key=%s",
                run_key,
            )
            tasks = [state.task for state in states]
            for task in tasks:
                task.cancel(reason)
            logger.debug("[STOP] task.cancel() called for run_key=%s", run_key)
        # Await outside the lock: a cancelled run's cleanup path may itself
        # need ``self._lock``, so awaiting while holding it would deadlock.
        # Returning only once every task has actually finished is what makes
        # ``/stop`` truthful — reporting "stopped" while the run was still
        # unwinding is how it came back claiming nothing was running.
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        return True

    async def attach_or_start(
        self,
        run_key: str,
        payload: Any,
        stream_fn: Callable[[Any], AsyncIterator[str]],
        max_concurrent_runs: int = 1,
        owner: object | None = None,
        on_finished: Callable[[str, datetime], Awaitable[Any]] | None = None,
        channel_id: str | None = None,
        resume_target: Any | None = None,
    ) -> tuple[asyncio.Queue, bool]:
        """Attach to an existing run or start a new one.

        ``resume_target`` names the conversation a new run answers; it is
        kept with the run for :meth:`snapshot_active_runs`.

        Returns ``(queue, is_new_run)``.
        """
        async with self._lock:
            max_concurrent_runs = max(1, int(max_concurrent_runs or 1))
            concrete_run_key = run_key
            parent_key: str | None = None

            if max_concurrent_runs <= 1:
                state = self._runs.get(run_key)
            else:
                active_children = self._active_child_keys_locked(run_key)
                if len(active_children) >= max_concurrent_runs:
                    concrete_run_key, state = self._select_attach_state_locked(
                        run_key,
                    )
                else:
                    state = None
                    parent_key = run_key
                    concrete_run_key = (
                        f"{run_key}::run:{uuid.uuid4().hex[:12]}"
                    )

            if state is not None and not state.task.done():
                q: asyncio.Queue = asyncio.Queue()
                for sse in state.buffer:
                    q.put_nowait(sse)
                state.queues.append(q)
                self._queue_run_keys[q] = concrete_run_key
                return q, False

            my_queue: asyncio.Queue = asyncio.Queue()
            run = _RunState(
                task=asyncio.Future(),  # placeholder, replaced below
                queues=[my_queue],
                buffer=[],
                parent_key=parent_key,
                owner=owner,
                channel_id=channel_id,
                resume_target=resume_target,
            )
            self._queue_run_keys[my_queue] = concrete_run_key

            tracker_ref = weakref.ref(self)

            async def _producer() -> None:
                start_time = datetime.now(timezone.utc)

                try:
                    tracker = tracker_ref()
                    if tracker is not None:
                        async with tracker.lock:
                            run.start_time = start_time
                            # pylint: disable=protected-access
                            tracker._global_last_run_at = start_time

                    async for sse in stream_fn(payload):
                        tracker = tracker_ref()
                        if tracker is None:
                            return
                        async with tracker.lock:
                            if not run.streaming_started:
                                run.streaming_started = True
                            run.buffer.append(sse)
                            for q in run.queues:
                                q.put_nowait(sse)
                except asyncio.CancelledError:
                    logger.debug("run cancelled run_key=%s", concrete_run_key)
                except Exception:
                    logger.exception("run error run_key=%s", concrete_run_key)
                    err_sse = (
                        "data: "
                        f"{json.dumps({'error': 'internal server error'})}\n\n"
                    )
                    tracker = tracker_ref()
                    if tracker is not None:
                        async with tracker.lock:
                            run.buffer.append(err_sse)
                            for q in run.queues:
                                q.put_nowait(err_sse)
                finally:
                    finish_time = datetime.now(timezone.utc)
                    if on_finished is not None:
                        try:
                            await on_finished(run_key, finish_time)
                        except Exception:  # pylint: disable=broad-except
                            logger.exception(
                                "run completion callback failed run_key=%s",
                                run_key,
                            )
                    tracker = tracker_ref()
                    if tracker is not None:
                        async with tracker.lock:
                            if run.pending_inputs:
                                logger.warning(
                                    "Steer: %d pending input(s) never "
                                    "drained before run end run_key=%s — "
                                    "input lost (arrived after the last "
                                    "reasoning pass)",
                                    len(run.pending_inputs),
                                    concrete_run_key,
                                )
                            run.finish_time = finish_time
                            # pylint: disable=protected-access
                            tracker._global_last_finish_at = finish_time
                            for q in run.queues:
                                q.put_nowait(_SENTINEL)
                            # pylint: disable=protected-access
                            tracker._runs.pop(
                                concrete_run_key,
                                None,
                            )
                            tracker._remove_child_locked(
                                concrete_run_key,
                                run,
                            )

            # Register the run only once the producer task exists.
            # Registering a placeholder first would leak a permanent
            # "running" entry -- the status counters read
            # ``not state.task.done()``, and a bare Future is never done --
            # if task creation ever failed. This is defensive hardening:
            # the window is synchronous and a running loop cannot be
            # closed, so the failure is not reachable in practice.
            # Fork: the run is registered under its *concrete* key (the
            # chat key itself for a serial run, ``<chat>::run:<id>`` for a
            # bounded-parallel child), and a child is linked to its parent.
            run.task = _create_task(_producer())
            self._runs[concrete_run_key] = run
            if parent_key is not None:
                self._child_runs.setdefault(parent_key, set()).add(
                    concrete_run_key,
                )
            return my_queue, True

    async def enqueue_pending_input(
        self,
        run_key: str,
        pending_input: Any | list[Any],
    ) -> asyncio.Queue | None:
        """Queue same-turn input for an active run and attach to its stream.

        Returns a subscriber queue for the active run, or ``None`` when there
        is no live run for *run_key*.

        Steer that arrives before the producer streams its first event, or
        while the agent is mid-compaction, is still accepted (drained at
        the next ``_reasoning`` boundary) but is logged so timing can be
        traced if a steer feels "lost".
        """
        async with self._lock:
            concrete_key, state = self._select_attach_state_locked(run_key)
            if state is None or state.task.done():
                return None

            if isinstance(pending_input, list):
                state.pending_inputs.extend(pending_input)
                count = len(pending_input)
            else:
                state.pending_inputs.append(pending_input)
                count = 1

            if state.compacting:
                logger.info(
                    "Steer queued during compaction run_key=%s count=%d "
                    "(will inject after compaction LLM call returns)",
                    concrete_key,
                    count,
                )
            elif not state.streaming_started:
                logger.info(
                    "Steer queued before streaming started run_key=%s count=%d "
                    "(will inject at first reasoning step)",
                    concrete_key,
                    count,
                )
            else:
                logger.info(
                    "Steer queued run_key=%s count=%d pending_total=%d",
                    concrete_key,
                    count,
                    len(state.pending_inputs),
                )

            q: asyncio.Queue = asyncio.Queue()
            for sse in state.buffer:
                q.put_nowait(sse)
            state.queues.append(q)
            self._queue_run_keys[q] = concrete_key
            return q

    async def mark_compacting(self, run_key: str, flag: bool) -> bool:
        """Toggle the compacting flag for a run.

        Called by the agent's pre_reasoning compaction hook around the
        compactor LLM call so :meth:`enqueue_pending_input` can log the
        timing of any steer that arrives during compaction.

        Returns ``True`` if the flag was applied, ``False`` if no live
        run is found for *run_key*.
        """
        async with self._lock:
            _concrete_key, state = self._select_attach_state_locked(run_key)
            if state is None or state.task.done():
                return False
            state.compacting = bool(flag)
            return True

    async def is_compacting(self, run_key: str) -> bool:
        """Return whether the run is currently inside a compaction LLM call."""
        async with self._lock:
            _concrete_key, state = self._select_attach_state_locked(run_key)
            if state is None or state.task.done():
                return False
            return state.compacting

    async def is_streaming(self, run_key: str) -> bool:
        """Return whether the producer has emitted its first SSE event."""
        async with self._lock:
            _concrete_key, state = self._select_attach_state_locked(run_key)
            if state is None or state.task.done():
                return False
            return state.streaming_started

    async def drain_pending_input(self, run_key: str) -> list[Any]:
        """Drain pending same-turn input for an active run."""
        async with self._lock:
            _concrete_key, state = self._select_attach_state_locked(run_key)
            if state is None or state.task.done():
                return []
            pending = list(state.pending_inputs)
            state.pending_inputs.clear()
            return pending

    def _active_child_keys_locked(self, parent_key: str) -> list[str]:
        """Return live concrete run keys for a parent chat key."""
        keys = list(self._child_runs.get(parent_key, set()))
        live: list[str] = []
        for key in keys:
            state = self._runs.get(key)
            if state is not None and not state.task.done():
                live.append(key)
        if live:
            self._child_runs[parent_key] = set(live)
        else:
            self._child_runs.pop(parent_key, None)
        return live

    def _select_attach_state_locked(
        self,
        run_key: str,
    ) -> tuple[str, _RunState | None]:
        """Pick an active concrete state for reconnect/overflow attach."""
        state = self._runs.get(run_key)
        if state is not None and not state.task.done():
            return run_key, state
        for child_key in sorted(self._active_child_keys_locked(run_key)):
            child = self._runs.get(child_key)
            if child is not None and not child.task.done():
                return child_key, child
        return run_key, None

    def _remove_child_locked(
        self,
        concrete_run_key: str,
        state: _RunState,
    ) -> None:
        """Detach a completed child from its parent mapping."""
        parent_key = state.parent_key
        if not parent_key:
            return
        children = self._child_runs.get(parent_key)
        if not children:
            return
        children.discard(concrete_run_key)
        if not children:
            self._child_runs.pop(parent_key, None)

    async def stream_from_queue(
        self,
        queue: asyncio.Queue,
        run_key: str,
        *,
        cancel_run: bool = False,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE strings from *queue* until the sentinel ``None``.

        Always detaches *queue* from *run_key* when this stream ends or is
        closed (including client disconnect), so reconnects do not leak queues.
        Channel queue executions opt into cancelling and joining their exact
        producer; ordinary subscribers leave the run alive on disconnect.
        """

        async def owned_task():
            async with self._lock:
                # Fork: bounded-parallel group runs are registered under a
                # concrete child key (``<chat>::run:<id>``), so resolve the
                # producer through the queue's own run key first.
                state = self._runs.get(
                    self._queue_run_keys.get(queue, run_key),
                )
                return (
                    state.task
                    if state is not None and queue in state.queues
                    else None
                )

        producer = None
        try:
            if cancel_run:
                producer = await owned_task()
            while True:
                try:
                    event = await queue.get()
                    if event is _SENTINEL:
                        break
                    yield event
                except asyncio.CancelledError:
                    if cancel_run:
                        raise
                    break
        finally:
            if cancel_run and asyncio.current_task().cancelling():
                from ..utils.io_utils import run_async_to_completion

                async def stop_and_detach():
                    # Capture may itself have been cancelled waiting on the
                    # lock. The exact subscriber queue excludes later runs
                    # that reuse this key.
                    task = producer or await owned_task()
                    if task is not None:
                        if not task.done() and not task.cancelling():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    await self.detach_subscriber(run_key, queue)

                await run_async_to_completion(stop_and_detach())
            else:
                await self.detach_subscriber(run_key, queue)
