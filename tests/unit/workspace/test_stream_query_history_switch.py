# -*- coding: utf-8 -*-
"""A message that arrives while its agent moves onto Scroll history.

The old instance used to refuse it, and the sender got an error.  It now
waits for the move to end and is answered by the instance that serves then.
"""

# pylint: disable=protected-access

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qwenpaw.app.workspace.workspace import Workspace


class _Manager:
    def __init__(self, serving, *, refuse: bool = False) -> None:
        self._serving = serving
        self._refuse = refuse
        self.give_up_seen: list[bool] = []

    def is_switching_history(self, agent_id: str) -> bool:
        return True

    async def wait_for_history_switch(self, agent_id: str, *, give_up=None):
        self.give_up_seen.append(bool(give_up()))
        if self._refuse or self.give_up_seen[-1]:
            raise RuntimeError(
                f"Agent '{agent_id}' is switching to Scroll history",
            )
        return True

    def get_loaded_agent(self, agent_id: str):
        return self._serving


class _Serving:
    """The instance that serves once the move is over."""

    def __init__(self) -> None:
        self.asked: list = []
        self.closed = False

    async def stream_query(self, request):
        self.asked.append(request)
        try:
            yield "first"
            yield "second"
        finally:
            self.closed = True


def _old_instance(manager, paused=()):
    return SimpleNamespace(
        _manager=manager,
        agent_id="agent",
        channel_manager=SimpleNamespace(_paused_channels=set(paused)),
    )


async def test_the_message_is_answered_by_the_instance_that_serves_now():
    serving = _Serving()
    manager = _Manager(serving)
    request = SimpleNamespace(channel="whatsapp", session_id="s")

    items = [
        item
        async for item in Workspace.stream_query(
            _old_instance(manager),
            request,
        )
    ]

    assert items == ["first", "second"]
    assert serving.asked == [request]
    assert manager.give_up_seen == [False]


async def test_a_reader_that_stops_early_closes_the_serving_stream():
    serving = _Serving()
    stream = Workspace.stream_query(
        _old_instance(_Manager(serving)),
        SimpleNamespace(channel="whatsapp", session_id="s"),
    )

    assert await anext(stream) == "first"
    await stream.aclose()

    assert serving.closed


async def test_a_channel_that_is_being_stopped_does_not_wait():
    # The reload waits for this channel's turns to end before it stops the
    # channel; a turn waiting for the reload would hold both up.
    manager = _Manager(_Serving())
    stream = Workspace.stream_query(
        _old_instance(manager, paused={"telegram"}),
        {"channel": "telegram", "session_id": "s"},
    )

    with pytest.raises(RuntimeError, match="switching to Scroll history"):
        await anext(stream)
    assert manager.give_up_seen == [True]
