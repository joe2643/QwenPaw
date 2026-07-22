# -*- coding: utf-8 -*-
"""/stop must reach a run stranded on a draining old workspace instance.

A reload swaps in a new workspace (new, empty tracker) while the old
one keeps draining an in-flight run. The /stop handler resolves the new
instance, so its tracker alone can't cancel the run — the manager scans
both current and draining instances.
"""
import asyncio
from types import SimpleNamespace

import pytest

from qwenpaw.app.multi_agent_manager import MultiAgentManager


class _Tracker:
    def __init__(self, running_key=None):
        self.running_key = running_key
        self.calls = []

    async def request_stop(self, run_key):
        self.calls.append(run_key)
        return run_key == self.running_key


def _ws(tracker):
    return SimpleNamespace(task_tracker=tracker)


def _manager():
    # Bypass __init__ side effects; set only what the method touches.
    m = MultiAgentManager.__new__(MultiAgentManager)
    m.agents = {}
    m._draining = {}
    return m


def test_stops_run_on_current_instance():
    m = _manager()
    m.agents["a1"] = _ws(_Tracker(running_key="chat-1"))
    n = asyncio.run(m.request_stop_session("a1", ["chat-1"]))
    assert n == 1


def test_stops_run_on_draining_instance():
    m = _manager()
    # current instance has nothing; the run is on a draining old one
    m.agents["a1"] = _ws(_Tracker(running_key=None))
    old = _ws(_Tracker(running_key="chat-1"))
    m._draining["a1"] = [old]

    n = asyncio.run(m.request_stop_session("a1", ["chat-1"]))

    assert n == 1
    assert old.task_tracker.calls == ["chat-1"]


def test_returns_zero_when_no_run_anywhere():
    m = _manager()
    m.agents["a1"] = _ws(_Tracker(running_key=None))
    m._draining["a1"] = [_ws(_Tracker(running_key=None))]
    n = asyncio.run(m.request_stop_session("a1", ["chat-1", "chat-2"]))
    assert n == 0


def test_unknown_agent_is_safe():
    m = _manager()
    n = asyncio.run(m.request_stop_session("nope", ["chat-1"]))
    assert n == 0


def test_current_instance_not_double_counted_if_also_in_draining():
    m = _manager()
    ws = _ws(_Tracker(running_key="chat-1"))
    m.agents["a1"] = ws
    m._draining["a1"] = [ws]  # same object also listed as draining
    n = asyncio.run(m.request_stop_session("a1", ["chat-1"]))
    # only one stop, not two — the current instance is skipped in the
    # draining loop
    assert n == 1
    assert ws.task_tracker.calls == ["chat-1"]
