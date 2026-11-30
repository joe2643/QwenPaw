# -*- coding: utf-8 -*-
"""A backend switch drops the models conversations chose for themselves.

A conversation can pick its own model on the built-in backend.  A third-party
backend ignores that choice, so it lies dormant, and it used to come back to
life when the agent returned to the built-in backend: the agent had been
moved to another model, and some conversations silently kept running on the
old one.  The choice belongs to the backend it was made under.
"""

# pylint: disable=protected-access,redefined-outer-name,unused-argument

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from qwenpaw.app import multi_agent_manager as mam
from qwenpaw.app.multi_agent_manager import MultiAgentManager, ReloadResult
from qwenpaw.config.config import AgentProfileConfig


def _workspace(started_backend: str, saved_backend: str) -> MagicMock:
    ws = MagicMock()
    ws.agent_id = "agent"
    # ``config`` follows agent.json: after the save both instances report
    # the new backend.  Only ``started_backend`` tells them apart.
    ws.config = AgentProfileConfig(
        id="agent",
        name="Agent",
        backend=saved_backend,
    )
    ws.started_backend = started_backend
    ws.config.running.light_context_config.strategy = "native"
    ws.start_history_retention = AsyncMock()
    ws.start = AsyncMock()
    ws.stop = AsyncMock()
    ws.set_manager = MagicMock()
    ws.set_task_tracker = MagicMock()
    ws.set_reusable_components = AsyncMock()
    ws.channel_manager = None
    ws.chat_manager.clear_session_models = AsyncMock(return_value=2)
    ws._service_manager.get_reusable_services.return_value = {}
    return ws


@pytest.fixture
def reload(monkeypatch):
    def run(old_backend: str, new_backend: str):
        mgr = MultiAgentManager()
        old = _workspace(old_backend, new_backend)
        new = _workspace(new_backend, new_backend)
        mgr.agents["agent"] = old
        mgr._create_workspace = lambda agent_id, workspace_dir: new
        profile = SimpleNamespace(workspace_dir="/tmp/ws/agent")
        monkeypatch.setattr(
            mam,
            "load_config",
            lambda: SimpleNamespace(
                agents=SimpleNamespace(profiles={"agent": profile}),
            ),
        )
        monkeypatch.setattr(mgr, "_graceful_stop_old_instance", AsyncMock())
        monkeypatch.setattr(
            mgr,
            "_mark_rejected_reusable_services_for_cleanup",
            MagicMock(),
        )
        return mgr, old, new

    return run


@pytest.mark.parametrize(
    ("old_backend", "new_backend"),
    [("agy", "qwenpaw"), ("qwenpaw", "agy"), ("agy", "codex")],
)
async def test_a_backend_switch_drops_the_conversations_own_models(
    reload,
    old_backend,
    new_backend,
):
    mgr, old, new = reload(old_backend, new_backend)

    assert await mgr.reload_agent("agent") is ReloadResult.RELOADED

    new.chat_manager.clear_session_models.assert_awaited_once_with()
    old.chat_manager.clear_session_models.assert_not_awaited()


async def test_a_reload_on_the_same_backend_keeps_them(reload):
    mgr, _old, new = reload("qwenpaw", "qwenpaw")

    assert await mgr.reload_agent("agent") is ReloadResult.RELOADED

    new.chat_manager.clear_session_models.assert_not_awaited()


async def test_a_failure_to_drop_them_does_not_fail_the_reload(reload):
    mgr, _old, new = reload("agy", "qwenpaw")
    new.chat_manager.clear_session_models.side_effect = OSError("disk")

    assert await mgr.reload_agent("agent") is ReloadResult.RELOADED
    assert mgr.agents["agent"] is new


async def test_an_instance_of_unknown_backend_changes_nothing(reload):
    mgr, old, new = reload("agy", "qwenpaw")
    old.started_backend = None

    assert await mgr.reload_agent("agent") is ReloadResult.RELOADED

    new.chat_manager.clear_session_models.assert_not_awaited()
