# -*- coding: utf-8 -*-
"""Plan / SubTask data models.

Vendored from ``agentscope.plan._plan_model`` (AgentScope 1.0.18) because
AgentScope 2.x removed the whole ``agentscope.plan`` package.  The field
layout is kept byte-compatible with the 1.x models so plan blobs written
by the pre-2.0 fork still load.

Only two things changed versus upstream:

* ``_get_timestamp`` is defined locally instead of importing the private
  ``agentscope._utils._common`` helper (that module is not part of the
  2.x public surface and may move again).
* Type hints use ``from __future__ import annotations`` so the models
  import cleanly on 3.10.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

import shortuuid
from pydantic import BaseModel, Field

TaskState = Literal["todo", "in_progress", "done", "abandoned"]


def _get_timestamp() -> str:
    """Return a ``YYYY-MM-DD HH:MM:SS.mmm`` timestamp.

    Mirrors ``agentscope._utils._common._get_timestamp`` so timestamps
    written before and after the 2.0 migration stay visually identical.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class SubTask(BaseModel):
    """One unit of work inside a :class:`Plan`."""

    name: str = Field(
        description=(
            "The subtask name, should be concise, descriptive and not "
            "exceed 10 words."
        ),
    )
    description: str = Field(
        description=(
            "The subtask description, including the constraints, target and "
            "outcome to be achieved. The description should be clear, "
            "specific and concise, and all the constraints, target and "
            "outcome should be specific and measurable."
        ),
    )
    expected_outcome: str = Field(
        description=(
            "The expected outcome of the subtask, which should be specific, "
            "concrete and measurable."
        ),
    )
    outcome: str | None = Field(
        description="The actual outcome of the subtask.",
        default=None,
    )
    state: TaskState = Field(
        description="The state of the subtask.",
        default="todo",
    )
    created_at: str = Field(
        description="The time the subtask was created.",
        default_factory=_get_timestamp,
    )
    finished_at: str | None = Field(
        description="The time the subtask was finished.",
        default=None,
    )

    def finish(self, outcome: str) -> None:
        """Mark the subtask ``done`` and record *outcome*."""
        self.state = "done"
        self.outcome = outcome
        self.finished_at = _get_timestamp()

    def to_markdown(self, detailed: bool = False) -> str:
        """Render the subtask as a Markdown checklist entry."""
        status_map = {
            "todo": "- [ ] ",
            "in_progress": "- [ ] [WIP]",
            "done": "- [x] ",
            "abandoned": "- [ ] [Abandoned]",
        }
        prefix = status_map[self.state]

        if not detailed:
            return f"{prefix}{self.name}"

        lines = [
            f"{prefix}{self.name}",
            f"\t- Created At: {self.created_at}",
            f"\t- Description: {self.description}",
            f"\t- Expected Outcome: {self.expected_outcome}",
            f"\t- State: {self.state}",
        ]
        if self.state == "done":
            lines.extend(
                [
                    f"\t- Finished At: {self.finished_at}",
                    f"\t- Actual Outcome: {self.outcome}",
                ],
            )
        return "\n".join(lines)


class Plan(BaseModel):
    """A named goal decomposed into an ordered list of subtasks."""

    id: str = Field(default_factory=shortuuid.uuid)
    name: str = Field(
        description=(
            "The plan name, should be concise, descriptive and not exceed "
            "10 words."
        ),
    )
    description: str = Field(
        description=(
            "The plan description, including the constraints, target and "
            "outcome to be achieved. The description should be clear, "
            "specific and concise, and all the constraints, target and "
            "outcome should be specific and measurable."
        ),
    )
    expected_outcome: str = Field(
        description=(
            "The expected outcome of the plan, which should be specific, "
            "concrete and measurable."
        ),
    )
    subtasks: list[SubTask] = Field(
        description="A list of subtasks that make up the plan.",
    )
    created_at: str = Field(
        description="The time the plan was created.",
        default_factory=_get_timestamp,
    )
    state: TaskState = Field(
        description="The state of the plan.",
        default="todo",
    )
    finished_at: str | None = Field(
        description="The time the plan was finished.",
        default=None,
    )
    outcome: str | None = Field(
        description="The actual outcome of the plan.",
        default=None,
    )

    def refresh_plan_state(self) -> str:
        """Sync the plan state with its subtasks.

        Only toggles between ``todo`` and ``in_progress``; terminal states
        are left untouched.  Returns a human-readable note when the state
        changed, otherwise an empty string.
        """
        if self.state in ("done", "abandoned"):
            return ""

        any_in_progress = any(
            st.state == "in_progress" for st in self.subtasks
        )

        if any_in_progress and self.state == "todo":
            self.state = "in_progress"
            return "The plan state has been updated to 'in_progress'."

        if not any_in_progress and self.state == "in_progress":
            self.state = "todo"
            return "The plan state has been updated to 'todo'."

        return ""

    def finish(
        self,
        state: Literal["done", "abandoned"],
        outcome: str,
    ) -> None:
        """Close the plan with a terminal *state* and an *outcome*."""
        self.state = state
        self.outcome = outcome
        self.finished_at = _get_timestamp()

    def to_markdown(self, detailed: bool = False) -> str:
        """Render the whole plan as Markdown."""
        subtasks_markdown = "\n".join(
            st.to_markdown(detailed=detailed) for st in self.subtasks
        )
        return "\n".join(
            [
                f"# {self.name}",
                f"**Description**: {self.description}",
                f"**Expected Outcome**: {self.expected_outcome}",
                f"**State**: {self.state}",
                f"**Created At**: {self.created_at}",
                "## Subtasks",
                subtasks_markdown,
            ],
        )


__all__ = ["Plan", "SubTask", "TaskState"]
