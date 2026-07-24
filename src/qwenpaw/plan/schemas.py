# -*- coding: utf-8 -*-
"""Pydantic response schemas for the plan API endpoints.

Ported from the pre-2.0 fork.  The only change is that ``plan_to_response``
now converts a :class:`qwenpaw.plan.models.Plan` instead of the removed
``agentscope.plan.Plan``; the wire format is byte-identical, so the
frontend contract is unchanged.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .models import Plan


class SubTaskResponse(BaseModel):
    """A single subtask in the plan response."""

    name: str
    description: str
    expected_outcome: str
    outcome: str | None = None
    state: Literal["todo", "in_progress", "done", "abandoned"] = "todo"
    created_at: str | None = None
    finished_at: str | None = None


class PlanStateResponse(BaseModel):
    """Top-level plan state returned by ``GET /plan/current``."""

    id: str
    name: str
    description: str
    expected_outcome: str
    state: Literal["todo", "in_progress", "done", "abandoned"] = "todo"
    subtasks: list[SubTaskResponse] = Field(default_factory=list)
    created_at: str | None = None
    finished_at: str | None = None
    outcome: str | None = None


class PlanConfigResponse(BaseModel):
    """Plan configuration returned/accepted by the config endpoints."""

    enabled: bool = False


def plan_to_response(plan: Plan) -> PlanStateResponse:
    """Convert a :class:`Plan` into a :class:`PlanStateResponse`."""
    subtasks = [
        SubTaskResponse(
            name=st.name,
            description=st.description,
            expected_outcome=st.expected_outcome,
            outcome=st.outcome,
            state=st.state,
            created_at=st.created_at,
            finished_at=st.finished_at,
        )
        for st in plan.subtasks
    ]
    return PlanStateResponse(
        id=plan.id,
        name=plan.name,
        description=plan.description,
        expected_outcome=plan.expected_outcome,
        state=plan.state,
        subtasks=subtasks,
        created_at=plan.created_at,
        finished_at=plan.finished_at,
        outcome=plan.outcome,
    )


__all__ = [
    "PlanConfigResponse",
    "PlanStateResponse",
    "SubTaskResponse",
    "plan_to_response",
]
