# -*- coding: utf-8 -*-
"""Plan mode for QwenPaw.

Restored after the AgentScope 2.0 merge silently dropped the package.
``agentscope.plan`` no longer exists upstream, so the data model and the
notebook are now owned here; everything else is a port of the fork's
original modules onto the 2.0 mode/runtime seams.
"""

from .hints import (
    SimplePlanToHint,
    check_plan_tool_gate,
    clear_plan_awaiting_user_confirm,
    set_plan_gate,
    should_skip_auto_continue,
)
from .models import Plan, SubTask
from .notebook import PlanNotebook

__all__ = [
    "Plan",
    "PlanNotebook",
    "SimplePlanToHint",
    "SubTask",
    "check_plan_tool_gate",
    "clear_plan_awaiting_user_confirm",
    "set_plan_gate",
    "should_skip_auto_continue",
]
