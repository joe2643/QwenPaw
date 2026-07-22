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
        # collides) can only stop their own task.
        # Every chat for this session, not just the newest: a session
        # accumulates chats when messages arrive under different user
        # ids, and the live run may hang off an older one.  Falling back
        # to the unscoped list covers the case where the /stop sender
        # differs from whoever triggered the run.
        chat_ids = await workspace.chat_manager.get_chat_ids_by_session(
            target_session_id,
            channel_id,
            user_id=context.user_id,
        )
        if not chat_ids:
            chat_ids = await workspace.chat_manager.get_chat_ids_by_session(
                target_session_id,
                channel_id,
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

        tracker = workspace.task_tracker
        stopped_ids = []
        for candidate in chat_ids:
            if await tracker.request_stop(candidate):
                stopped_ids.append(candidate)

        # Also reach runs stranded on a draining old instance after a
        # reload: the run keeps executing on the previous workspace's
        # tracker, but ``workspace`` here is the current (new) one. The
        # manager can stop across both.
        manager = getattr(workspace, "_manager", None)
        agent_id = getattr(workspace, "agent_id", "")
        if manager is not None and hasattr(manager, "request_stop_session"):
            try:
                extra = await manager.request_stop_session(agent_id, chat_ids)
                if extra:
                    logger.info(
                        "/stop: cancelled %d run(s) on draining instance(s) "
                        "for %s",
                        extra,
                        agent_id,
                    )
                    if not stopped_ids:
                        stopped_ids = list(chat_ids)
            except Exception:
                logger.debug(
                    "/stop: manager cross-instance stop failed",
                    exc_info=True,
                )

        stopped = bool(stopped_ids)
        if stopped:
            chat_id = stopped_ids[0]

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
