# -*- coding: utf-8 -*-
"""Plan-mode runtime hooks.

The 1.x fork cleared the same-turn-only plan flags from inside
``react_agent`` at the top of every user turn.  2.0 has no plan-aware
agent, so the reset is expressed as a normal mode-gated hook instead.

Phase choice matters.  ``AgentBuilder.build()`` renders the system prompt
— and therefore asks :class:`~qwenpaw.plan.contributor.PlanPromptContributor`
for the plan hint — *during* the agent-build step, which sits between
``PRE_AGENT_BUILD`` and ``POST_AGENT_BUILD``.  Resetting at
``PRE_EXECUTE`` would run one phase too late: the turn in which the user
finally says "go ahead" would still be rendered with the previous turn's
"wait for confirmation" hint, and the plan would only unstick one turn
later.  ``PRE_AGENT_BUILD`` is the last point that still precedes prompt
construction.
"""
from __future__ import annotations

import logging

from ..modes.base import ModeGatedHook
from ..runtime.hooks import HookContext, HookResult
from ..runtime.phases import Phase

logger = logging.getLogger(__name__)


class PlanTurnResetHook(ModeGatedHook):
    """Clear the same-turn-only plan flags at the start of a user turn.

    Without this, ``_plan_awaiting_user_confirm`` /
    ``_plan_just_mutated`` / ``_plan_text_only_after_mutation`` stay set
    forever once ``create_plan`` arms them, so every subsequent turn is
    rendered with the "present the plan and wait for confirmation" hint
    and the plan can never start executing.
    """

    phase = Phase.PRE_AGENT_BUILD
    name = "plan_mode_turn_reset"
    # After coding_mode_project_dir (30) but still well before the agent
    # is built; nothing else in this phase reads the plan flags.
    priority = 40

    async def _run(self, ctx: HookContext) -> HookResult:
        try:
            self.owner_mode.begin_user_turn(ctx)
        except Exception:  # pragma: no cover - defensive
            logger.debug("plan turn reset failed", exc_info=True)
        return HookResult()


__all__ = ["PlanTurnResetHook"]
