# -*- coding: utf-8 -*-
"""Messages sent to a conversation while its turn is still running.

With ``same_session_mode: steer`` a channel does not start another run for
such a message: it leaves it with the task tracker, for the run in flight.
QwenPaw's own agent collects those before each model call.  A third-party
backend runs its own loop, so the runtime offers them to its adapter as an
inbox.  An adapter that can pass a message on in the middle of a turn takes
it from there; what is still waiting when the turn ends is run as a turn of
its own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .events import HarnessAttachment

# How often the tracker is asked for new messages while a turn runs.
_POLL_SECONDS = 0.5


@dataclass
class SteerMessage:
    """One message that arrived during a turn."""

    text: str = ""
    attachments: list[HarnessAttachment] = field(default_factory=list)
    # The message as it is written to the stored conversation.
    stored: list[dict[str, Any]] = field(default_factory=list)


class SteerInbox:
    """The messages waiting for one running turn.

    ``drain`` hands over what has arrived since it was last called.
    """

    def __init__(
        self,
        drain: Callable[[], Awaitable[list[SteerMessage]]],
        *,
        poll_seconds: float = _POLL_SECONDS,
    ) -> None:
        self._drain = drain
        self._poll_seconds = poll_seconds
        # Drained or given back, and not taken yet.
        self._held: list[SteerMessage] = []

    async def wait(self) -> None:
        """Return once a message is waiting."""
        while not self._held:
            self._held.extend(await self._drain())
            if self._held:
                return
            await asyncio.sleep(self._poll_seconds)

    async def take(self) -> list[SteerMessage]:
        """Hand out every waiting message, oldest first."""
        self._held.extend(await self._drain())
        taken, self._held = self._held, []
        return taken

    def give_back(self, messages: list[SteerMessage]) -> None:
        """Put back messages that could not be passed on.

        They come out again ahead of anything newer.
        """
        self._held[:0] = messages


def as_one_prompt(
    messages: list[SteerMessage],
) -> tuple[str, list[HarnessAttachment]]:
    """The text and attachments of several messages, sent as one."""
    text = "\n\n".join(message.text for message in messages if message.text)
    attachments = [
        attachment
        for message in messages
        for attachment in message.attachments
    ]
    return text, attachments


__all__ = ["SteerInbox", "SteerMessage", "as_one_prompt"]
