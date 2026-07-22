# -*- coding: utf-8 -*-
"""Handler for /stop command.

The /stop command immediately terminates an ongoing agent task.
"""

from __future__ import annotations

import logging

from .base import BaseControlCommandHandler, ControlContext

logger = logging.getLogger(__name__)


class StopCommandHandler(BaseControlCommandHandler):
    """Handler for /stop command.

    Features:
    - Immediate response (priority level 0)
    - Stops task via TaskTracker.request_stop (native cancellation)
    - Default: stops current session
    - Optional: specify target session_id

    Usage:
        /stop                  # Stop current session
        /stop session=console:user1  # Stop specific session
    """

    command_name = "/stop"

    async def handle(self, context: ControlContext) -> str:
        """Handle /stop command.

        Args:
            context: Control command context

        Returns:
            Response text (success or error message)
        """
        target_session_id = context.args.get(
            "session",
            context.session_id,
        )

        logger.info(
            f"/stop command: current_session={context.session_id[:30]} "
            f"target_session={target_session_id[:30]} "
            f"user_id={context.user_id}",
        )

        workspace = context.workspace
        channel_id = context.channel.channel

        # Scope the lookup to the requesting user so users sharing the same
        # session_id (group members, or DM users whose conversation_id suffix
        # collides) can only stop their OWN task — an unscoped lookup here
        # would let one user's /stop cancel another user's running task.
        # Within that scope, consider every chat (not just the newest): a
        # session accumulates chats over time and the live run may hang off
        # an older one.
        chat_ids = await workspace.chat_manager.get_chat_ids_by_session(
            target_session_id,
            channel_id,
            user_id=context.user_id,
        )
        chat_id = chat_ids[0] if chat_ids else None

        if chat_id is None:
            logger.warning(
                f"/stop: No active chat found for "
                f"session={target_session_id[:30]} channel={channel_id}",
            )
            return (
                f"**No Active Task**\n\n"
                f"No running task found for session "
                f"`{target_session_id[:40]}`."
            )

        # Prefer the manager, which cancels across the current instance
        # AND any draining old instances (a reload leaves an in-flight
        # run on the previous workspace's tracker, unreachable from the
        # new one). Fall back to the current workspace's tracker only
        # when the manager isn't wired up.
        stopped_count = 0
        manager = getattr(workspace, "_manager", None)
        agent_id = getattr(workspace, "agent_id", "")
        used_manager = False
        if manager is not None and hasattr(manager, "request_stop_session"):
            try:
                stopped_count = await manager.request_stop_session(
                    agent_id,
                    chat_ids,
                )
                used_manager = True
            except Exception:
                logger.debug(
                    "/stop: manager cross-instance stop failed",
                    exc_info=True,
                )

        if not used_manager:
            tracker = workspace.task_tracker
            for candidate in chat_ids:
                if await tracker.request_stop(candidate):
                    stopped_count += 1

        stopped = stopped_count > 0
        if stopped:
            chat_id = chat_ids[0]

        cleared = await workspace.channel_manager.clear_queue(
            channel_id,
            target_session_id,
            20,
        )

        if stopped or cleared > 0:
            logger.info(
                f"/stop: stopped={stopped} cleared={cleared} "
                f"chat_id={chat_id} session={target_session_id[:30]}",
            )
            status_parts = []
            if stopped:
                status_parts.append("running task stopped")
            if cleared > 0:
                status_parts.append(f"{cleared} queued message(s) cleared")
            status_text = " and ".join(status_parts)
            return (
                f"**Task Stopped**\n\n"
                f"Session `{target_session_id[:40]}`: {status_text}."
            )
        else:
            # Diagnostic for the "said Nothing to stop while the task was
            # visibly still running" reports: if live_runs is non-empty
            # here, the run exists under a run_key none of this session's
            # chats resolve to; if it is empty, the run belongs to a
            # different workspace's tracker than the one that handled the
            # command (agent= tells us which one that was).
            try:
                live_runs = await tracker.list_active_tasks()
            except Exception:  # pragma: no cover - diagnostics only
                live_runs = ["<unavailable>"]
            logger.warning(
                f"/stop: Nothing to stop: "
                f"chat_id={chat_id} session={target_session_id[:30]} "
                f"agent={getattr(workspace, 'agent_id', '?')} "
                f"candidates={chat_ids} "
                f"live_runs={live_runs}",
            )
            return (
                f"**Task Not Running**\n\n"
                f"No active task or queued messages for session "
                f"`{target_session_id[:40]}`."
            )
