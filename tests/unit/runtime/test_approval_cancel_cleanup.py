# -*- coding: utf-8 -*-
"""/stop while an approval is pending must not leave an orphan.

``CancelledError`` is a BaseException, so the handler's ``except
Exception`` arm never saw it: the pending record stayed in the approval
service, kept showing in the UI, and blocked the next call for the same
tool through ``cancel_stale_pending_for_tool_call``.
"""
import asyncio
from types import SimpleNamespace

import pytest

from qwenpaw.runtime import tool_guard
from qwenpaw.security.tool_guard.approval import ApprovalDecision


class _Svc:
    def __init__(self, raise_exc):
        self._raise = raise_exc
        self.resolved = []
        self.pending = SimpleNamespace(request_id="req-abc123", severity="high")

    async def cancel_stale_pending_for_tool_call(self, *a, **k):
        return None

    async def create_pending(self, **kwargs):
        return self.pending

    async def wait_for_approval(self, request_id, timeout):
        raise self._raise

    async def resolve_request(self, request_id, decision, scope=None):
        self.resolved.append((request_id, decision))
        return None


def _run(svc, monkeypatch):
    monkeypatch.setattr(
        "qwenpaw.app.approvals.get_approval_service",
        lambda: svc,
    )
    monkeypatch.setattr(
        "qwenpaw.security.tool_guard.approval.format_findings_summary",
        lambda r: "summary",
    )
    return tool_guard._ask_user_approval(
        agent_id="a1",
        tool_name="Bash",
        input_data={},
        guard_result=SimpleNamespace(),
        request_context={"session_id": "s1", "tool_call_id": "tc1"},
    )


@pytest.mark.asyncio
async def test_cancellation_denies_pending_and_propagates(monkeypatch):
    svc = _Svc(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await _run(svc, monkeypatch)

    # the pending was denied rather than orphaned
    assert svc.resolved == [("req-abc123", ApprovalDecision.DENIED)]


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_mask_cancellation(monkeypatch):
    svc = _Svc(asyncio.CancelledError())

    async def boom(*a, **k):
        raise RuntimeError("service down")

    svc.resolve_request = boom

    # cancellation must still propagate even if the cleanup fails
    with pytest.raises(asyncio.CancelledError):
        await _run(svc, monkeypatch)


@pytest.mark.asyncio
async def test_ordinary_exception_still_denies_without_raising(monkeypatch):
    svc = _Svc(RuntimeError("wait crashed"))

    # a normal crash keeps the old behaviour: deny, return, don't raise
    result = await _run(svc, monkeypatch)

    assert result is not None
    assert svc.resolved == []  # denial happens via the returned decision
