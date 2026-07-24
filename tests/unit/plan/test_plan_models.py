# -*- coding: utf-8 -*-
"""Round-trip and state-machine tests for the plan data models.

``qwenpaw.plan.models`` is vendored from AgentScope 1.0.18 because 2.x
deleted ``agentscope.plan``.  The wire format is a persisted contract (the
console reads it and old session blobs may still contain it), so the field
set and the ``model_dump`` → ``model_validate`` round trip are pinned here.
"""

from __future__ import annotations

import pytest

from qwenpaw.plan.models import Plan, SubTask
from qwenpaw.plan.schemas import (
    PlanStateResponse,
    plan_to_response,
)


def _subtask(name: str = "collect", **kw) -> SubTask:
    return SubTask(
        name=name,
        description=kw.pop("description", f"do {name}"),
        expected_outcome=kw.pop("expected_outcome", f"{name} done"),
        **kw,
    )


def _plan(n_subtasks: int = 2) -> Plan:
    return Plan(
        name="restore plan mode",
        description="port the deleted package onto 2.0",
        expected_outcome="plan endpoints answer again",
        subtasks=[_subtask(f"step{i}") for i in range(n_subtasks)],
    )


class TestSubTask:
    def test_defaults(self) -> None:
        st = _subtask()
        assert st.state == "todo"
        assert st.outcome is None
        assert st.finished_at is None
        assert st.created_at  # default_factory ran

    def test_finish_sets_terminal_fields(self) -> None:
        st = _subtask()
        st.finish("found 3 articles")
        assert st.state == "done"
        assert st.outcome == "found 3 articles"
        assert st.finished_at is not None

    @pytest.mark.parametrize(
        "state,marker",
        [
            ("todo", "- [ ] "),
            ("in_progress", "- [ ] [WIP]"),
            ("done", "- [x] "),
            ("abandoned", "- [ ] [Abandoned]"),
        ],
    )
    def test_markdown_status_markers(self, state: str, marker: str) -> None:
        st = _subtask(state=state)
        assert st.to_markdown().startswith(marker)

    def test_detailed_markdown_includes_outcome_only_when_done(self) -> None:
        st = _subtask()
        assert "Actual Outcome" not in st.to_markdown(detailed=True)
        st.finish("x")
        assert "Actual Outcome" in st.to_markdown(detailed=True)


class TestPlanRoundTrip:
    def test_model_dump_validate_round_trip(self) -> None:
        plan = _plan(3)
        plan.subtasks[0].finish("done a")
        plan.subtasks[1].state = "in_progress"
        plan.refresh_plan_state()

        restored = Plan.model_validate(plan.model_dump())

        assert restored.model_dump() == plan.model_dump()
        assert restored.id == plan.id
        assert restored.state == "in_progress"
        assert [s.state for s in restored.subtasks] == [
            "done",
            "in_progress",
            "todo",
        ]

    def test_field_set_matches_1x_contract(self) -> None:
        """Guard against silently dropping a field the console reads."""
        assert set(Plan.model_fields) == {
            "id",
            "name",
            "description",
            "expected_outcome",
            "subtasks",
            "created_at",
            "state",
            "finished_at",
            "outcome",
        }
        assert set(SubTask.model_fields) == {
            "name",
            "description",
            "expected_outcome",
            "outcome",
            "state",
            "created_at",
            "finished_at",
        }

    def test_ids_are_unique(self) -> None:
        assert _plan().id != _plan().id


class TestPlanStateMachine:
    def test_refresh_promotes_to_in_progress(self) -> None:
        plan = _plan()
        assert plan.state == "todo"
        plan.subtasks[0].state = "in_progress"
        msg = plan.refresh_plan_state()
        assert plan.state == "in_progress"
        assert "in_progress" in msg

    def test_refresh_demotes_back_to_todo(self) -> None:
        plan = _plan()
        plan.subtasks[0].state = "in_progress"
        plan.refresh_plan_state()
        plan.subtasks[0].state = "todo"
        plan.refresh_plan_state()
        assert plan.state == "todo"

    def test_refresh_is_noop_on_terminal_state(self) -> None:
        plan = _plan()
        plan.finish("done", "shipped")
        plan.subtasks[0].state = "in_progress"
        assert plan.refresh_plan_state() == ""
        assert plan.state == "done"

    def test_finish_records_outcome(self) -> None:
        plan = _plan()
        plan.finish("abandoned", "user cancelled")
        assert plan.state == "abandoned"
        assert plan.outcome == "user cancelled"
        assert plan.finished_at is not None


class TestPlanToResponse:
    def test_maps_every_field(self) -> None:
        plan = _plan(2)
        plan.subtasks[0].finish("outcome-a")

        resp = plan_to_response(plan)

        assert isinstance(resp, PlanStateResponse)
        assert resp.id == plan.id
        assert resp.name == plan.name
        assert resp.state == plan.state
        assert len(resp.subtasks) == 2
        assert resp.subtasks[0].outcome == "outcome-a"
        assert resp.subtasks[0].state == "done"
        assert resp.subtasks[1].state == "todo"

    def test_response_round_trips_through_json(self) -> None:
        """The SSE payload is ``model_dump()``; the API re-parses it."""
        plan = _plan(2)
        dumped = plan_to_response(plan).model_dump()
        assert PlanStateResponse(**dumped).model_dump() == dumped
