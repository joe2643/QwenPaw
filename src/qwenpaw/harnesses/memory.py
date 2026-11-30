# -*- coding: utf-8 -*-
"""Hand third-party agent turns to the workspace's memory manager.

A QwenPaw agent's turns reach auto-memory through its own middleware.  A
third-party backend never runs that middleware, so without this its
conversations leave no notes and the scheduled dream has nothing to
consolidate.
"""

from __future__ import annotations

import logging
from typing import Any

from agentscope.message import Msg

from ..utils.io_utils import run_sync_io

logger = logging.getLogger(__name__)


class HarnessMemoryFeed:
    """Batch finished turns and submit them for auto-memory.

    The memory manager's own interval decides how often: after that many
    turns, counted across the agent's sessions rather than per session.  A
    worker agent that is handed one task per session would otherwise never
    reach the interval in any of them.

    What waits for the interval is held in memory only, so it never grows
    past one interval; :meth:`hand_over` leaves it for the agent's next
    instance before the memory manager is closed.
    """

    def __init__(self, workspace: Any) -> None:
        self._workspace = workspace
        # Per session, the message dicts of each turn not yet submitted.
        self._pending: dict[str, list[list[dict[str, Any]]]] = {}

    async def add_turn(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
    ) -> None:
        """Record one finished turn; submit the batch when it is due."""
        manager = self._manager()
        if manager is None or not session_id or not messages:
            return
        try:
            interval = int(
                await run_sync_io(manager.get_auto_memory_interval) or 0,
            )
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "harness memory: reading the auto-memory interval failed",
                exc_info=True,
            )
            return
        if interval <= 0:
            # Periodic auto-memory is switched off for this agent.
            self._pending.clear()
            return
        self._pending.setdefault(session_id, []).append(messages)
        waiting = sum(len(turns) for turns in self._pending.values())
        if waiting >= interval:
            self.flush()

    def flush(self) -> None:
        """Submit every held turn, one task per session."""
        manager = self._manager()
        pending, self._pending = self._pending, {}
        if manager is None:
            return
        for session_id, turns in pending.items():
            self._submit(manager, session_id, turns)

    async def hand_over(self) -> None:
        """Leave every held turn for the next instance of this agent.

        For an agent that is stopping.  Auto-memory is a model call, and
        one started now would be cut short by the shutdown, so the memory
        manager writes the turns down and the next instance runs them.  A
        manager that cannot do that gets them submitted as usual.
        """
        manager = self._manager()
        pending, self._pending = self._pending, {}
        if manager is None:
            return
        defer = getattr(manager, "defer_auto_memory", None)
        for session_id, turns in pending.items():
            deferred = False
            if defer is not None:
                try:
                    deferred = await defer(
                        self._messages(turns),
                        trigger="harness",
                        session_id=session_id,
                    )
                except Exception:  # pylint: disable=broad-except
                    logger.warning(
                        "harness memory: turns of session %s could not be "
                        "left for the next start",
                        session_id,
                        exc_info=True,
                    )
            if not deferred:
                self._submit(manager, session_id, turns)

    @staticmethod
    def _messages(turns: list[list[dict[str, Any]]]) -> list[Msg]:
        return [
            Msg.model_validate(message) for turn in turns for message in turn
        ]

    def _submit(
        self,
        manager: Any,
        session_id: str,
        turns: list[list[dict[str, Any]]],
    ) -> None:
        try:
            manager.submit_auto_memory(
                self._messages(turns),
                trigger="harness",
                session_id=session_id,
            )
        except Exception:  # pylint: disable=broad-except
            # For example the worker is shutting down.  Memory is a
            # by-product: losing a batch must not fail a turn.
            logger.warning(
                "harness memory: auto-memory was not accepted for "
                "session %s (%d turn(s))",
                session_id,
                len(turns),
                exc_info=True,
            )

    def _manager(self) -> Any:
        manager = getattr(self._workspace, "memory_manager", None)
        if manager is None or not hasattr(manager, "submit_auto_memory"):
            return None
        return manager


__all__ = ["HarnessMemoryFeed"]
