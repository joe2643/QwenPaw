# -*- coding: utf-8 -*-
"""Tool calls must actually time out.

Two independent defects combined to remove every tool timeout:

1. ``cancellable_wait`` honoured ``fallback_secs`` only when there was no
   call context.  With a ctx it waited on ``(task, cancel_event)`` with no
   timeout at all, delegating enforcement to the manager.
2. That manager-side enforcement has been disabled since #6058 —
   ``_coordinator`` handles ``deadline_reached`` by clearing the deadline
   and never sets ``cancel_event`` (``_handle_deadline_reached`` is
   commented out).

So nothing ever expired.  Observed 2026-08-17: an agent turn launching
Chromium blocked indefinitely while ``shell_command_timeout=60`` did
nothing.
"""

from __future__ import annotations

import asyncio

import pytest

from qwenpaw.tool_calls import _timeout_helper
from qwenpaw.tool_calls._timeout_helper import cancellable_wait


class _Ctx:
    """Minimal stand-in for ToolCallContext."""

    def __init__(self, deadline=None):
        self.cancel_event = asyncio.Event()
        self.cancel_reason = None
        self.deadline = deadline
        self.tool_name = "Bash"
        self.tool_call_id = "call-1"


@pytest.fixture
def with_ctx(monkeypatch):
    """Install a ctx, which is the path that had no timeout."""

    def _install(ctx):
        monkeypatch.setattr(
            _timeout_helper,
            "get_call_context",
            lambda: ctx,
        )
        return ctx

    return _install


async def _never():
    await asyncio.Event().wait()


class TestFallbackAppliesWithContext:
    @pytest.mark.asyncio
    async def test_hanging_call_times_out(self, with_ctx):
        """THE regression: with a ctx this waited forever."""
        with_ctx(_Ctx())

        with pytest.raises(asyncio.TimeoutError):
            await cancellable_wait(_never(), fallback_secs=0.05)

    @pytest.mark.asyncio
    async def test_timeout_message_names_the_tool(self, with_ctx):
        with_ctx(_Ctx())

        with pytest.raises(asyncio.TimeoutError) as excinfo:
            await cancellable_wait(_never(), fallback_secs=0.05)

        assert "Bash" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_completed_call_returns_its_value(self, with_ctx):
        with_ctx(_Ctx())

        async def _quick():
            return "ok"

        assert await cancellable_wait(_quick(), fallback_secs=5) == "ok"

    @pytest.mark.asyncio
    async def test_underlying_task_is_cancelled_on_timeout(self, with_ctx):
        """A timed-out tool must not keep running in the background."""
        with_ctx(_Ctx())
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def _work():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        with pytest.raises(asyncio.TimeoutError):
            await cancellable_wait(_work(), fallback_secs=0.05)

        assert started.is_set()
        await asyncio.sleep(0)
        assert cancelled.is_set()


class TestExistingBehaviourPreserved:
    @pytest.mark.asyncio
    async def test_cancel_event_still_wins(self, with_ctx):
        ctx = with_ctx(_Ctx())

        async def _cancel_soon():
            await asyncio.sleep(0.02)
            ctx.cancel_reason = "manual"
            ctx.cancel_event.set()

        asyncio.create_task(_cancel_soon())

        with pytest.raises(asyncio.CancelledError):
            await cancellable_wait(_never(), fallback_secs=5)

    @pytest.mark.asyncio
    async def test_no_fallback_means_no_timeout(self, with_ctx):
        """Callers that pass no budget keep the old wait-forever
        semantics — the fix must not impose a limit they never asked
        for."""
        with_ctx(_Ctx())

        with pytest.raises(asyncio.TimeoutError):
            # asyncio's own timeout, not ours: proves cancellable_wait
            # did not impose one of its own.
            await asyncio.wait_for(
                cancellable_wait(_never()),
                timeout=0.1,
            )

    @pytest.mark.asyncio
    async def test_no_ctx_path_unchanged(self, monkeypatch):
        monkeypatch.setattr(
            _timeout_helper,
            "get_call_context",
            lambda: None,
        )

        with pytest.raises(asyncio.TimeoutError):
            await cancellable_wait(_never(), fallback_secs=0.05)


class TestExtendDeadlineStillWins:
    @pytest.mark.asyncio
    async def test_deadline_pushed_out_restarts_the_budget(self, with_ctx):
        """``/extend-deadline`` is an explicit request for more time, so
        it must survive the reinstated cap."""
        loop = asyncio.get_running_loop()
        ctx = with_ctx(_Ctx(deadline=loop.time() + 10))
        extended = False

        async def _finish_after_two_budgets():
            nonlocal extended
            await asyncio.sleep(0.08)
            return "done"

        async def _extend():
            nonlocal extended
            await asyncio.sleep(0.03)
            ctx.deadline = loop.time() + 60
            extended = True

        asyncio.create_task(_extend())

        result = await cancellable_wait(
            _finish_after_two_budgets(),
            fallback_secs=0.05,
        )

        assert result == "done"
        assert extended

    @pytest.mark.asyncio
    async def test_cleared_deadline_is_not_an_extension(self, with_ctx):
        """The coordinator nulls an elapsed deadline. That must read as
        'expired', not 'extended' — otherwise the cap is bypassed by the
        very code path that broke timeouts."""
        loop = asyncio.get_running_loop()
        ctx = with_ctx(_Ctx(deadline=loop.time() + 10))

        async def _clear():
            await asyncio.sleep(0.02)
            ctx.deadline = None

        asyncio.create_task(_clear())

        with pytest.raises(asyncio.TimeoutError):
            await cancellable_wait(_never(), fallback_secs=0.05)
