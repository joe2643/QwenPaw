# -*- coding: utf-8 -*-
"""A command that leaves a background process must still return.

Real subprocesses, no mocks — the defect lived precisely in the plumbing
a mock replaces.

When the child's stdout was a pipe, any grandchild that outlived the
shell inherited the pipe's write end and held it open.  ``communicate()``
waits for EOF from *every* holder, so the tool blocked until that
grandchild died.  Launching a browser (``chromium --remote-debugging-port
… &``) meant blocking forever, which stalled the whole agent turn — and
the timeout that should have broken the stall was itself disabled
(see ``tests/unit/tool_calls/test_tool_timeout_enforced.py``).

Redirecting to temp files makes ``proc.wait()`` wait for the shell only.
"""

from __future__ import annotations

import sys
import time

import pytest

from qwenpaw.agents.tools.shell import execute_shell_command

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX pipe-inheritance path; Windows already uses temp files",
)


def _text(result) -> str:
    return result.content[0].text


class TestDetachedChildDoesNotBlock:
    @pytest.mark.asyncio
    async def test_returns_without_waiting_for_the_background_process(self):
        """The regression: this used to block for the grandchild's full
        lifetime (a browser: indefinitely)."""
        started = time.monotonic()

        result = await execute_shell_command(
            "(sleep 20 &) ; echo launched",
            timeout=30.0,
        )

        elapsed = time.monotonic() - started
        assert elapsed < 3.0, (
            f"took {elapsed:.1f}s — the call is still waiting on the "
            "background process's inherited stdout"
        )
        assert "launched" in _text(result)

    @pytest.mark.asyncio
    async def test_output_is_still_captured(self):
        """Temp-file redirection must not lose stdout/stderr."""
        result = await execute_shell_command(
            "echo to-out; echo to-err 1>&2",
            timeout=30.0,
        )

        text = _text(result)
        assert "to-out" in text
        assert "to-err" in text

    @pytest.mark.asyncio
    async def test_exit_code_still_propagates(self):
        result = await execute_shell_command("exit 3", timeout=30.0)

        assert "3" in _text(result)

    @pytest.mark.asyncio
    async def test_timeout_still_kills_a_foreground_hang(self):
        """The other half: a command that genuinely runs too long must be
        cut off rather than inherit the old wait-forever behaviour."""
        started = time.monotonic()

        result = await execute_shell_command("sleep 30", timeout=1.0)

        elapsed = time.monotonic() - started
        assert elapsed < 10.0, f"timeout did not fire (took {elapsed:.1f}s)"
        assert "timeout" in _text(result).lower()
