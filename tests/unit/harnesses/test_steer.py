# -*- coding: utf-8 -*-
"""Tests for the inbox of messages sent while a turn is running."""

from __future__ import annotations

import asyncio
from pathlib import Path

from qwenpaw.harnesses.events import HarnessAttachment, HarnessAttachmentKind
from qwenpaw.harnesses.steer import SteerInbox, SteerMessage, as_one_prompt


def _inbox(waiting: list[SteerMessage]) -> SteerInbox:
    async def drain() -> list[SteerMessage]:
        taken = list(waiting)
        waiting.clear()
        return taken

    return SteerInbox(drain, poll_seconds=0.01)


async def test_take_hands_out_what_is_waiting_once() -> None:
    waiting = [SteerMessage(text="one"), SteerMessage(text="two")]
    inbox = _inbox(waiting)

    first = await inbox.take()
    second = await inbox.take()

    assert [message.text for message in first] == ["one", "two"]
    assert not second


async def test_wait_returns_when_a_message_arrives() -> None:
    waiting: list[SteerMessage] = []
    inbox = _inbox(waiting)
    waiter = asyncio.create_task(inbox.wait())

    await asyncio.sleep(0.05)
    still_waiting = not waiter.done()
    waiting.append(SteerMessage(text="now"))
    await asyncio.wait_for(waiter, 1)

    assert still_waiting
    assert [message.text for message in await inbox.take()] == ["now"]


async def test_a_message_given_back_comes_out_before_newer_ones() -> None:
    waiting = [SteerMessage(text="first")]
    inbox = _inbox(waiting)
    taken = await inbox.take()

    inbox.give_back(taken)
    waiting.append(SteerMessage(text="second"))
    await asyncio.wait_for(inbox.wait(), 1)

    assert [message.text for message in await inbox.take()] == [
        "first",
        "second",
    ]


def test_several_messages_make_one_prompt() -> None:
    picture = HarnessAttachment(
        kind=HarnessAttachmentKind.IMAGE,
        path=Path("/tmp/a.png"),
        name="a.png",
    )

    text, attachments = as_one_prompt(
        [
            SteerMessage(text="Use the blue one"),
            SteerMessage(text="", attachments=[picture]),
            SteerMessage(text="and ship it"),
        ],
    )

    assert text == "Use the blue one\n\nand ship it"
    assert attachments == [picture]
