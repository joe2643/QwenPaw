# -*- coding: utf-8 -*-
"""Plan-to-hint generation and the plan tool gate.

.. warning:: Enforcement gap versus the 1.x fork

    The hint side of this module is fully wired (see
    ``plan/contributor.py``), but the two *enforcement* helpers below —
    :func:`check_plan_tool_gate` and :func:`should_skip_auto_continue` —
    have **no production caller in 2.0**.  In 1.x ``react_agent`` called
    the gate before every tool call, so "wait for confirmation" was a
    hard block.  Here it is only advisory: the model is *told* to wait,
    and nothing stops it from ignoring that.  Read each function's
    docstring before assuming plan mode enforces anything.

Ported from the pre-2.0 fork module of the same name.  Hint text and
notebook semantics are unchanged; the structural difference is that
``SimplePlanToHint`` no longer subclasses
``agentscope.plan._plan_notebook.DefaultPlanToHint`` —
AgentScope 2.x removed the whole ``agentscope.plan`` package, so the four
template attributes the base class used to supply (``hint_prefix``,
``hint_suffix`` and the default template strings) are declared here.

What the hints do:

1. Confirmation step — after creating a plan the agent must present it and
   wait for user approval before execution.
2. Scoped ``no_plan`` hint — only injected when the plan tool gate is armed
   (explicit ``/plan`` entry), so normal chat is unaffected.
3. Compact plan text — completed subtask outcomes are dropped from the hint
   so per-iteration context cost stays constant.
4. Abandoned subtasks are handled in every hint branch.
"""
from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import Plan

logger = logging.getLogger(__name__)

_DESC_LIMIT = 80
_PLAN_DESC_LIMIT = 200

# While ``_plan_awaiting_user_confirm`` is set (after ``create_plan`` /
# ``revise_current_plan`` ran), only these tools may run.
# ``check_plan_tool_gate`` hard-blocks everything else.
_PLAN_TOOLS_WHILE_AWAITING_USER_CONFIRM = frozenset(
    {
        "create_plan",
        "revise_current_plan",
        "finish_plan",
    },
)

# Tools owned by plan mode — used by callers that need to tell plan
# management apart from ordinary work tools.
PLAN_TOOL_NAMES = frozenset(
    {
        "create_plan",
        "revise_current_plan",
        "update_subtask_state",
        "finish_subtask",
        "view_subtasks",
        "finish_plan",
        "view_historical_plans",
    },
)

PLAN_MUTATION_TOOLS = ("create_plan", "revise_current_plan")


def set_plan_gate(
    plan_notebook: Any,
    enabled: bool = True,
) -> None:
    """Activate or deactivate the plan tool gate on *plan_notebook*."""
    if plan_notebook is not None:
        # pylint: disable-next=protected-access
        plan_notebook._plan_tool_gate = enabled


def clear_plan_awaiting_user_confirm(plan_notebook: Any) -> None:
    """Reset same-turn-only plan flags at the start of each user turn.

    Clears ``_plan_awaiting_user_confirm``, ``_plan_just_mutated`` and
    ``_plan_text_only_after_mutation`` so an interrupted last turn cannot
    leak into the next one.  They are re-armed when a new plan mutation
    runs.
    """
    if plan_notebook is None:
        return
    # pylint: disable=protected-access
    plan_notebook._plan_awaiting_user_confirm = False
    plan_notebook._plan_just_mutated = False
    plan_notebook._plan_text_only_after_mutation = False


def check_plan_tool_gate(plan_notebook: Any, tool_name: str) -> str | None:
    """Return an error string if *tool_name* must be blocked, else ``None``.

    - Post-mutation lock ``_plan_awaiting_user_confirm``: when set, only
      plan-management tools may run (checked before ``current_plan``).
    - Initial ``/plan`` gate ``_plan_tool_gate``: only ``create_plan`` until
      a plan exists.

    .. warning:: Currently has no production caller — see the module
        docstring.  1.x called this from ``react_agent`` before each tool
        call.  2.0 removed the ``pre_acting`` agent hook, but it *does*
        have a per-tool-call seam: ``FunctionTool.check_permissions``,
        which ``governance.PolicyGuardedTool`` and
        ``runtime.tool_guard.GuardedFunctionTool`` already override.
        Wiring the gate there is feasible but touches the shared
        permission path for **every** tool, so it is deliberately left
        for human review rather than bolted on — see
        ``memory/2026-07-25-plan-restore.md``.
    """
    if plan_notebook is None:
        return None

    if getattr(plan_notebook, "_plan_awaiting_user_confirm", False):
        if tool_name in _PLAN_TOOLS_WHILE_AWAITING_USER_CONFIRM:
            return None
        return (
            f"Tool '{tool_name}' is not available right now. "
            "A plan was just created or revised — present it to the user "
            "and wait for their confirmation (or edit/cancel) before "
            "calling any other tools. Only 'create_plan', "
            "'revise_current_plan', and 'finish_plan' are allowed until "
            "the user's next message."
        )

    if getattr(plan_notebook, "current_plan", None) is not None:
        if getattr(plan_notebook, "_plan_tool_gate", False):
            # pylint: disable-next=protected-access
            plan_notebook._plan_tool_gate = False
        return None

    gate = getattr(plan_notebook, "_plan_tool_gate", False)
    if not gate or tool_name == "create_plan":
        return None
    return (
        f"Tool '{tool_name}' is not available right now. "
        "You MUST call 'create_plan' first to define the plan and its "
        "subtasks. Decompose the user's request into a logical pipeline: "
        "each subtask needs a clear name, description, and measurable "
        "expected_outcome. Write plan text in the same language as the "
        "user's request."
    )


def should_skip_auto_continue(plan_notebook: Any) -> bool:
    """True when auto-continue must be suppressed for the current turn.

    .. warning:: Currently has no production caller, and unlike
        :func:`check_plan_tool_gate` there is nothing obvious to wire it
        to: 2.0 keeps ``AUTO_CONTINUE_MESSAGE_TAG`` only as a message tag
        for memory filtering, and no "should the agent auto-continue?"
        decision point survives in ``src/qwenpaw/``.  This helper may be
        an orphan of a 1.x loop that no longer exists — confirm before
        investing in re-wiring it.
    """
    if plan_notebook is None:
        return False

    if getattr(plan_notebook, "_plan_awaiting_user_confirm", False):
        return True

    if bool(getattr(plan_notebook, "_plan_just_mutated", False)):
        # pylint: disable-next=protected-access
        plan_notebook._plan_just_mutated = False
        return True

    if (
        bool(getattr(plan_notebook, "_plan_recently_finished", False))
        and not bool(getattr(plan_notebook, "_plan_tool_gate", False))
        and getattr(plan_notebook, "current_plan", None) is None
    ):
        return True

    return False


def _compact_plan_text(plan: "Plan") -> str:
    """Build a compact representation of *plan*.

    Done/abandoned subtasks show only status + name (no outcomes).
    The in-progress subtask shows full details.  Todo subtasks show a
    truncated description.
    """
    desc = plan.description
    if len(desc) > _PLAN_DESC_LIMIT:
        desc = desc[: _PLAN_DESC_LIMIT - 3] + "..."

    lines = [
        f"# {plan.name}",
        f"Description: {desc}",
        f"State: {plan.state}",
        "## Subtasks",
    ]
    for i, st in enumerate(plan.subtasks):
        if st.state in ("done", "abandoned"):
            lines.append(f"  {i}. [{st.state}] {st.name}")
        elif st.state == "in_progress":
            lines.append(f"  {i}. [in_progress] {st.name}")
            lines.append(f"     Desc: {st.description}")
            lines.append(f"     Expected: {st.expected_outcome}")
        else:
            d = st.description
            if len(d) > _DESC_LIMIT:
                d = d[: _DESC_LIMIT - 3] + "..."
            lines.append(f"  {i}. [todo] {st.name}")
            lines.append(f"     Desc: {d}")
    return "\n".join(lines)


def _count_states(plan: "Plan") -> tuple[int, int, int, int, int | None]:
    """Return ``(n_todo, n_in_progress, n_done, n_abandoned, ip_idx)``."""
    n_todo = n_ip = n_done = n_abn = 0
    ip_idx: int | None = None
    for idx, st in enumerate(plan.subtasks):
        if st.state == "todo":
            n_todo += 1
        elif st.state == "in_progress":
            n_ip += 1
            ip_idx = idx
        elif st.state == "done":
            n_done += 1
        elif st.state == "abandoned":
            n_abn += 1
    return n_todo, n_ip, n_done, n_abn, ip_idx


_LANG_BLOCK = (
    "Language consistency: write all plan-visible text (subtask names, "
    "descriptions, outcomes, summaries) in the same language as the user's "
    "recent messages.\n\n"
)


class SimplePlanToHint:
    """Plan hint generator with a user-confirmation step."""

    # Formerly inherited from DefaultPlanToHint.
    hint_prefix: str = "<system-hint>"
    hint_suffix: str = "</system-hint>"

    at_the_beginning: str = (
        "The current plan:\n```\n{plan}\n```\n"
        + _LANG_BLOCK
        + "Check the user's LATEST message:\n"
        "- If it is a confirmation (go ahead, start, yes, ok, confirm, "
        "begin, execute, proceed — in any language), IMMEDIATELY call "
        "'update_subtask_state' with subtask_idx=0 and "
        "state='in_progress', then begin executing it.\n"
        "- If the user asks to modify or change the plan in any way, "
        "call 'finish_plan' with state='abandoned' first, then call "
        "'create_plan' to build a completely new plan incorporating the "
        "user's changes. Do NOT use 'revise_current_plan' here.\n"
        "- If the user cancels, call 'finish_plan' with "
        "state='abandoned'.\n"
        "\n"
        "Only if the plan was JUST created and the user has NOT seen it, "
        "present this plan and ask the user to confirm, edit, or cancel. "
        "Do NOT execute any subtask until the user confirms.\n"
    )

    when_a_subtask_in_progress: str = (
        "The current plan:\n```\n{plan}\n```\n"
        + _LANG_BLOCK
        + "Subtask {subtask_idx} ('{subtask_name}') is in_progress.\n"
        "Execute this subtask:\n"
        "1. Each turn: short text + at least one tool call.\n"
        "2. When objective is met, call 'finish_subtask' with a concise "
        "outcome.\n"
        "3. If stuck after a few tries, call 'finish_subtask' with a "
        "partial outcome anyway.\n"
        "CRITICAL: Do NOT reply with text only — the ReAct loop stops "
        "without a tool call.\n"
    )

    when_no_subtask_in_progress: str = (
        "The current plan:\n```\n{plan}\n```\n"
        + _LANG_BLOCK
        + "The first {index} subtask(s) are finished and no subtask is "
        "currently in_progress.\n"
        "Call 'update_subtask_state' to mark the next todo subtask as "
        "'in_progress' and continue with tools for that subtask.\n"
        "CRITICAL: Include a tool call — text-only replies end the run.\n"
    )

    at_the_end: str = (
        "The current plan:\n```\n{plan}\n```\n"
        + _LANG_BLOCK
        + "All subtasks are complete. Call 'finish_plan' with "
        "state='done' and a concise outcome summary.\n"
        "CRITICAL: Include a 'finish_plan' tool call.\n"
    )

    no_plan: str | None = (
        "There is no active plan yet.\n"
        + _LANG_BLOCK
        + "Call 'create_plan' to decompose the user's request into a "
        "structured plan with subtasks. Each subtask needs: name, "
        "description, expected_outcome. Order by dependency.\n"
        "After 'create_plan' succeeds, present the plan and wait for "
        "user confirmation. Do not call any other tool after "
        "'create_plan' in the same turn.\n"
    )

    at_the_beginning_after_mutation: str = (
        "The current plan:\n```\n{plan}\n```\n"
        + _LANG_BLOCK
        + "This plan was JUST created or revised. Present the plan to "
        "the user and ask them to confirm, edit, or cancel.\n"
        "Do NOT call 'revise_current_plan' again — the user has not "
        "responded to the updated plan yet.\n"
        "Do NOT execute any subtask until the user confirms.\n"
    )

    recently_finished_guard: str | None = (
        "There is no active plan now.\n"
        + _LANG_BLOCK
        + "The previous plan was finished or cancelled. Do NOT continue "
        "old plan subtasks.\n"
        "Check the user's LATEST message:\n"
        "- If the user asked to modify, change, or redo the plan, call "
        "'create_plan' to build a new plan based on the user's changes.\n"
        "- Otherwise, answer the user's latest message directly without "
        "creating a plan.\n"
    )

    def __init__(self) -> None:
        self._bound_notebook: Any = None

    # ---------------------------------------------------------- selection
    def _hint_no_plan(self, nb: Any) -> str | None:
        """Select the hint when there is no active plan."""
        if nb is not None and getattr(nb, "_plan_tool_gate", False):
            return self.no_plan
        if nb is not None and getattr(nb, "_plan_recently_finished", False):
            return self.recently_finished_guard
        return None

    def _hint_with_plan(self, plan: "Plan", nb: Any) -> str | None:
        """Select the hint when a plan is active."""
        _, n_ip, n_done, n_abn, ip_idx = _count_states(plan)
        just_mutated = nb is not None and getattr(
            nb,
            "_plan_just_mutated",
            False,
        )

        if n_ip == 0 and n_done == 0 and n_abn == 0:
            tmpl = (
                self.at_the_beginning_after_mutation
                if just_mutated
                else self.at_the_beginning
            )
            return tmpl.format(plan=plan.to_markdown())

        if n_ip > 0 and ip_idx is not None:
            return self.when_a_subtask_in_progress.format(
                plan=_compact_plan_text(plan),
                subtask_idx=ip_idx,
                subtask_name=plan.subtasks[ip_idx].name,
            )

        if n_done + n_abn == len(plan.subtasks):
            return self.at_the_end.format(plan=_compact_plan_text(plan))

        if n_ip == 0 and (n_done + n_abn) > 0:
            return self.when_no_subtask_in_progress.format(
                plan=_compact_plan_text(plan),
                index=n_done + n_abn,
            )

        return None

    def __call__(self, plan: "Plan | None") -> str | None:
        nb = self._bound_notebook
        if nb is not None:
            nb = nb() if callable(nb) else nb

        hint = (
            self._hint_no_plan(nb)
            if plan is None
            else self._hint_with_plan(plan, nb)
        )

        if hint:
            return f"{self.hint_prefix}{hint}{self.hint_suffix}"
        return hint

    def bind_notebook(self, plan_notebook: Any) -> None:
        """Store a weak reference to the notebook for gate checks."""
        if plan_notebook is None:
            self._bound_notebook = None
        else:
            self._bound_notebook = weakref.ref(plan_notebook)


__all__ = [
    "PLAN_MUTATION_TOOLS",
    "PLAN_TOOL_NAMES",
    "SimplePlanToHint",
    "check_plan_tool_gate",
    "clear_plan_awaiting_user_confirm",
    "set_plan_gate",
    "should_skip_auto_continue",
]
