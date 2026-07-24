# -*- coding: utf-8 -*-
"""Plan-mode tool functions.

Deliberately **no** ``from __future__ import annotations`` in this module.
AgentScope 2.0 derives every tool's JSON schema from
``inspect.signature(func).parameters[...].annotation`` and feeds the raw
annotation straight into ``pydantic.create_model``.  With PEP-563 string
annotations enabled, ``list[SubTask]`` arrives as the *string*
``"list[SubTask]"``, which pydantic cannot resolve, and
``FunctionTool(...)`` raises::

    PydanticUserError: `_StructuredOutputDynamicClass` is not fully
    defined; you should define `SubTask` ...

Keeping real annotation objects here is what makes ``create_plan``
expose a typed ``subtasks`` array to the model.  The built-in tools under
``qwenpaw/agents/tools/`` follow the same rule.

Each factory closes over the owning :class:`~qwenpaw.plan.mode.PlanMode`
so the notebook is resolved per session at call time, mirroring
``modes/goal/tools.py``.
"""

import logging
from typing import Any, Callable, List, Literal, Optional

from .models import SubTask

logger = logging.getLogger(__name__)


def make_create_plan(owner: Any) -> Callable:
    """Build the ``create_plan`` tool function."""

    async def create_plan(
        name: str,
        description: str,
        expected_outcome: str,
        subtasks: List[SubTask],
    ) -> Any:
        """Create a plan by given name and sub-tasks.

        Args:
            name: The plan name, concise and under 10 words.
            description: What the plan must achieve, including its
                constraints and measurable targets.
            expected_outcome: The specific, concrete and measurable end
                state of the whole plan.
            subtasks: The sequential sub-tasks that make up the plan, each
                with a name, description and expected_outcome.
        """
        nb = owner.require_notebook()
        # pylint: disable-next=protected-access
        nb._plan_tool_gate = False
        before = nb.mutation_seq
        res = await nb.create_plan(
            name=name,
            description=description,
            expected_outcome=expected_outcome,
            subtasks=subtasks,
        )
        owner.arm_confirmation(nb, changed=nb.mutation_seq != before)
        return res

    return create_plan


def make_revise_current_plan(owner: Any) -> Callable:
    """Build the ``revise_current_plan`` tool function."""

    async def revise_current_plan(
        subtask_idx: int,
        action: Literal["add", "revise", "delete"],
        subtask: Optional[SubTask] = None,
    ) -> Any:
        """Revise the current plan by adding, revising or deleting a subtask.

        Args:
            subtask_idx: The index of the sub-task to act on, from 0.
            action: "add" inserts before the index, "revise" replaces the
                sub-task at the index, "delete" removes it.
            subtask: The sub-task payload, required for "add" and "revise".
        """
        nb = owner.require_notebook()
        before = nb.mutation_seq
        res = await nb.revise_current_plan(
            subtask_idx=subtask_idx,
            action=action,
            subtask=subtask,
        )
        owner.arm_confirmation(nb, changed=nb.mutation_seq != before)
        return res

    return revise_current_plan


def make_update_subtask_state(owner: Any) -> Callable:
    """Build the ``update_subtask_state`` tool function."""

    async def update_subtask_state(
        subtask_idx: int,
        state: Literal["todo", "in_progress", "abandoned"],
    ) -> Any:
        """Update the state of a subtask by given index and state.

        To mark a subtask as done call ``finish_subtask`` instead, so the
        concrete outcome gets recorded.

        Args:
            subtask_idx: The index of the subtask, starting from 0.
            state: The new state of the subtask.
        """
        return await owner.require_notebook().update_subtask_state(
            subtask_idx=subtask_idx,
            state=state,
        )

    return update_subtask_state


def make_finish_subtask(owner: Any) -> Callable:
    """Build the ``finish_subtask`` tool function."""

    async def finish_subtask(
        subtask_idx: int,
        subtask_outcome: str,
    ) -> Any:
        """Label the subtask as done by given index and outcome.

        Args:
            subtask_idx: The index of the sub-task, starting from 0.
            subtask_outcome: The concrete result — data, findings or file
                paths, not a description of the work performed.
        """
        return await owner.require_notebook().finish_subtask(
            subtask_idx=subtask_idx,
            subtask_outcome=subtask_outcome,
        )

    return finish_subtask


def make_view_subtasks(owner: Any) -> Callable:
    """Build the ``view_subtasks`` tool function."""

    async def view_subtasks(subtask_idx: List[int]) -> Any:
        """View the details of the sub-tasks by given indexes.

        Args:
            subtask_idx: The indexes to view, starting from 0.
        """
        return await owner.require_notebook().view_subtasks(
            subtask_idx=subtask_idx,
        )

    return view_subtasks


def make_finish_plan(owner: Any) -> Callable:
    """Build the ``finish_plan`` tool function."""

    async def finish_plan(
        state: Literal["done", "abandoned"],
        outcome: str,
    ) -> Any:
        """Finish the current plan, or abandon it with a reason.

        Confirm with the user before abandoning a plan.

        Args:
            state: "done" closes the plan, "abandoned" drops it.
            outcome: The specific outcome, or the reason for abandoning.
        """
        return await owner.require_notebook().finish_plan(
            state=state,
            outcome=outcome,
        )

    return finish_plan


def make_view_historical_plans(owner: Any) -> Callable:
    """Build the ``view_historical_plans`` tool function."""

    async def view_historical_plans() -> Any:
        """View the plans already finished or abandoned in this session."""
        return await owner.require_notebook().view_historical_plans()

    return view_historical_plans


PLAN_TOOL_FACTORIES = (
    (make_create_plan, "Create a plan by given name and sub-tasks."),
    (
        make_revise_current_plan,
        "Add, revise or delete a subtask of the current plan.",
    ),
    (make_update_subtask_state, "Update the state of a subtask by index."),
    (make_finish_subtask, "Mark a subtask done with its concrete outcome."),
    (make_view_subtasks, "View the details of subtasks by index."),
    (make_finish_plan, "Finish or abandon the current plan."),
    (
        make_view_historical_plans,
        "List plans already finished in this session.",
    ),
)


__all__ = [
    "PLAN_TOOL_FACTORIES",
    "make_create_plan",
    "make_finish_plan",
    "make_finish_subtask",
    "make_revise_current_plan",
    "make_update_subtask_state",
    "make_view_historical_plans",
    "make_view_subtasks",
]
