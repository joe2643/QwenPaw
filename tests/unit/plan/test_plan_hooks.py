# -*- coding: utf-8 -*-
"""Tests for the per-turn plan flag reset hook.

The interesting case is the regression these guard: without the hook,
``_plan_awaiting_user_confirm`` and friends are armed by ``create_plan``
and never cleared by anything in 2.0, so every later turn keeps rendering
the "present the plan and wait for confirmation" hint and the plan can
never start executing.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from qwenpaw.app.workspace.workspace_plugins import WorkspacePlugins
from qwenpaw.plan import broadcast
from qwenpaw.plan.hooks import PlanTurnResetHook
from qwenpaw.plan.mode import PlanMode
from qwenpaw.plan.models import SubTask
from qwenpaw.runtime.phases import Phase


@pytest.fixture(autouse=True)
def _clean_broadcast_state():
    # pylint: disable=protected-access
    broadcast._queues.clear()
    broadcast._live_plan_cache.clear()
    yield
    broadcast._queues.clear()
    broadcast._live_plan_cache.clear()


def _ctx(session_id: str = "s1", plan_enabled: bool = False):
    return SimpleNamespace(
        session_id=session_id,
        agent_config=SimpleNamespace(
            plan=SimpleNamespace(enabled=plan_enabled),
        ),
    )


async def _seeded_mode(session_id: str = "s1") -> PlanMode:
    """A PlanMode holding a freshly created + confirmation-armed plan."""
    mode = PlanMode()
    # pylint: disable=protected-access
    nb = mode._build_notebook(session_id)
    mode._notebooks[session_id] = nb
    await nb.create_plan(
        name="p",
        description="d",
        expected_outcome="e",
        subtasks=[
            SubTask(name="s0", description="d0", expected_outcome="e0"),
        ],
    )
    mode.arm_confirmation(nb, changed=True)
    return mode


class TestRegistration:
    def test_hook_is_registered_by_mode_setup(self) -> None:
        plugins = WorkspacePlugins()
        plugins.register_mode(PlanMode(), SimpleNamespace(plugins=plugins))

        hooks = plugins.hook_registry.hooks_for(Phase.PRE_AGENT_BUILD)
        assert "plan_mode_turn_reset" in [h.name for h in hooks]

    def test_phase_precedes_prompt_construction(self) -> None:
        """Lock the phase choice.

        ``AgentBuilder.build()`` renders the system prompt (and asks the
        plan contributor for its hint) between ``PRE_AGENT_BUILD`` and
        ``POST_AGENT_BUILD``.  Moving this hook to ``PRE_EXECUTE`` would
        make the reset land one phase too late and the confirmation turn
        would still see the stale hint.
        """
        assert PlanTurnResetHook.phase is Phase.PRE_AGENT_BUILD


class TestReset:
    @pytest.mark.asyncio
    async def test_clears_same_turn_flags(self) -> None:
        mode = await _seeded_mode()
        nb = mode.notebook(_ctx())
        # pylint: disable=protected-access
        assert nb._plan_awaiting_user_confirm is True
        assert nb._plan_just_mutated is True
        assert nb._plan_text_only_after_mutation is True

        await PlanTurnResetHook(mode).run(_ctx())

        assert nb._plan_awaiting_user_confirm is False
        assert nb._plan_just_mutated is False
        assert nb._plan_text_only_after_mutation is False

    @pytest.mark.asyncio
    async def test_unsticks_the_confirmation_hint(self) -> None:
        """The regression: the hint must move on after the user replies."""
        mode = await _seeded_mode()
        ctx = _ctx()

        stuck = mode.hint_for(ctx)
        assert "Do NOT execute any subtask until the user confirms" in stuck

        await PlanTurnResetHook(mode).run(ctx)
        after = mode.hint_for(ctx)

        assert after != stuck
        # Now the model is told to act on the user's confirmation.
        assert "IMMEDIATELY call 'update_subtask_state'" in after

    @pytest.mark.asyncio
    async def test_is_a_noop_without_a_notebook(self) -> None:
        mode = PlanMode()
        # Inactive: no notebook and the config flag is off, so the mode
        # gate short-circuits before ``begin_user_turn``.
        result = await PlanTurnResetHook(mode).run(_ctx())
        assert result.payload is None
        assert mode.notebook(_ctx()) is None

    @pytest.mark.asyncio
    async def test_other_sessions_are_untouched(self) -> None:
        mode = await _seeded_mode("s1")
        # pylint: disable=protected-access
        nb_other = mode._build_notebook("s2")
        mode._notebooks["s2"] = nb_other
        await nb_other.create_plan(
            name="other",
            description="d",
            expected_outcome="e",
            subtasks=[
                SubTask(name="x", description="d", expected_outcome="e"),
            ],
        )
        mode.arm_confirmation(nb_other, changed=True)

        await PlanTurnResetHook(mode).run(_ctx("s1"))

        assert mode.notebook(_ctx("s1"))._plan_awaiting_user_confirm is False
        assert nb_other._plan_awaiting_user_confirm is True
