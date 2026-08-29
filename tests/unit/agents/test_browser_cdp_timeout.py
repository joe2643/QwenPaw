# -*- coding: utf-8 -*-
"""connect_over_cdp must fail fast against a dead/half-alive browser.

A chromium that started but never presented a usable CDP endpoint made
the websocket handshake block indefinitely, wedging the whole agent
turn (observed: a whatsapp turn stuck for minutes, /stop unable to
reach it). _connect_over_cdp_bounded caps the connect regardless of
call-context.
"""
import asyncio

import pytest

from qwenpaw.agents.tools.deprecated_browser import browser_control as bc


class _HangingChromium:
    async def connect_over_cdp(self, url):
        # Never resolves — models a dead endpoint's handshake.
        await asyncio.Event().wait()


class _FastChromium:
    def __init__(self, marker):
        self._marker = marker

    async def connect_over_cdp(self, url):
        return self._marker


class _PW:
    def __init__(self, chromium):
        self.chromium = chromium


@pytest.mark.asyncio
async def test_bounded_connect_times_out(monkeypatch):
    monkeypatch.setattr(bc, "_CDP_CONNECT_TIMEOUT_SECONDS", 0.3)
    pw = _PW(_HangingChromium())
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        await bc._connect_over_cdp_bounded(pw, "http://127.0.0.1:9222")


@pytest.mark.asyncio
async def test_bounded_connect_returns_browser_when_fast():
    pw = _PW(_FastChromium(marker="BROWSER"))
    out = await bc._connect_over_cdp_bounded(pw, "http://127.0.0.1:9222")
    assert out == "BROWSER"


@pytest.mark.asyncio
async def test_bounded_connect_finishes_within_ceiling(monkeypatch):
    monkeypatch.setattr(bc, "_CDP_CONNECT_TIMEOUT_SECONDS", 0.5)
    pw = _PW(_HangingChromium())
    loop = asyncio.get_event_loop()
    start = loop.time()
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        await bc._connect_over_cdp_bounded(pw, "http://127.0.0.1:9222")
    # Must not outlive the ceiling by much.
    assert loop.time() - start < 2.0
