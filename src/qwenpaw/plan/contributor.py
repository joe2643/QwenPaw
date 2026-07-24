# -*- coding: utf-8 -*-
"""Plan-mode prompt contributor.

In the 1.x fork the hint reached the model through
``PlanNotebook.get_current_hint()``, which AgentScope's ReAct agent called
on every iteration.  2.0 has no plan-aware agent, so the same text is now
delivered as a normal system-prompt fragment — the mechanism ``GoalMode``
and ``MissionMode`` already use.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..runtime.prompt_manager import SyncPromptContributor

if TYPE_CHECKING:
    from ..runtime.hooks import HookContext


class PlanPromptContributor(SyncPromptContributor):
    """Inject the current plan hint into the system prompt."""

    name = "plan-mode-hint"
    priority = 120

    def __init__(self, owner: Any) -> None:
        self._owner = owner

    def contribute_sync(self, ctx: "HookContext") -> str | None:
        """Return the plan hint when plan mode has something to say."""
        return self._owner.hint_for(ctx)


__all__ = ["PlanPromptContributor"]
