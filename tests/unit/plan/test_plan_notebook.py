# -*- coding: utf-8 -*-
"""Behavioural tests for ``PlanNotebook`` and the hint/gate helpers.

These pin the semantics that were previously supplied by
``agentscope.plan.PlanNotebook`` (sequential subtask ordering, single
in-progress subtask, auto-activation of the next subtask) plus the
fork-specific confirmation gate.
"""

from __future__ import annotations

import pytest

from qwenpaw.plan.hints import (
    SimplePlanToHint,
    check_plan_tool_gate,
    clear_plan_awaiting_user_confirm,
    set_plan_gate,
    should_skip_auto_continue,
)
from qwenpaw.plan.models import SubTask
from qwenpaw.plan.notebook import PlanNotebook


def _text(resp) -> str:
    block = resp.content[0]
    return block["text"] if isinstance(block, dict) else block.text


def _subtasks(n: int = 2) -> list[SubTask]:
    return [
        SubTask(
            name=f"step{i}",
            description=f"do step {i}",
            expected_outcome=f"step {i} done",
        )
        for i in range(n)
    ]


@pytest.fixture
def nb() -> PlanNotebook:
    hint = SimplePlanToHint()
    notebook = PlanNotebook(plan_to_hint=hint)
    hint.bind_notebook(notebook)
    return notebook


async def _create(nb: PlanNotebook, n: int = 2):
    return await nb.create_plan(
        name="demo",
        description="demo plan",
        expected_outcome="demo done",
        subtasks=_subtasks(n),
    )


class TestCreateAndRevise:
    @pytest.mark.asyncio
    async def test_create_plan(self, nb: PlanNotebook) -> None:
        resp = await _create(nb)
        assert "created successfully" in _text(resp)
        assert nb.current_plan is not None
        assert len(nb.current_plan.subtasks) == 2

    @pytest.mark.asyncio
    async def test_create_rejects_empty_subtasks(
        self,
        nb: PlanNotebook,
    ) -> None:
        resp = await nb.create_plan(
            name="x",
            description="x",
            expected_outcome="x",
            subtasks=[],
        )
        assert "at least one subtask" in _text(resp)
        assert nb.current_plan is None

    @pytest.mark.asyncio
    async def test_create_replaces_existing_plan(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb)
        resp = await nb.create_plan(
            name="second",
            description="d",
            expected_outcome="e",
            subtasks=_subtasks(1),
        )
        assert "is replaced by" in _text(resp)
        assert nb.current_plan.name == "second"

    @pytest.mark.asyncio
    async def test_revise_without_plan_errors(
        self,
        nb: PlanNotebook,
    ) -> None:
        resp = await nb.revise_current_plan(0, "delete")
        assert "create_plan() first" in _text(resp)

    @pytest.mark.asyncio
    async def test_revise_add_revise_delete(self, nb: PlanNotebook) -> None:
        await _create(nb, 2)
        extra = SubTask(
            name="inserted",
            description="d",
            expected_outcome="e",
        )

        assert "added successfully" in _text(
            await nb.revise_current_plan(0, "add", extra),
        )
        assert nb.current_plan.subtasks[0].name == "inserted"

        assert "revised successfully" in _text(
            await nb.revise_current_plan(
                1,
                "revise",
                SubTask(name="patched", description="d", expected_outcome="e"),
            ),
        )
        assert nb.current_plan.subtasks[1].name == "patched"

        assert "deleted successfully" in _text(
            await nb.revise_current_plan(0, "delete"),
        )
        assert len(nb.current_plan.subtasks) == 2

    @pytest.mark.asyncio
    async def test_revise_rejects_out_of_range(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 2)
        seq = nb.mutation_seq
        resp = await nb.revise_current_plan(9, "delete")
        assert "Invalid subtask_idx" in _text(resp)
        assert nb.mutation_seq == seq  # no mutation recorded

    @pytest.mark.asyncio
    async def test_revise_requires_subtask_for_add(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb)
        resp = await nb.revise_current_plan(0, "add", None)
        assert "must be provided" in _text(resp)


class TestSubtaskLifecycle:
    @pytest.mark.asyncio
    async def test_sequential_order_enforced(self, nb: PlanNotebook) -> None:
        await _create(nb, 3)
        resp = await nb.update_subtask_state(1, "in_progress")
        assert "is not done yet" in _text(resp)

    @pytest.mark.asyncio
    async def test_only_one_in_progress(self, nb: PlanNotebook) -> None:
        await _create(nb, 3)
        await nb.update_subtask_state(0, "in_progress")
        resp = await nb.update_subtask_state(0, "in_progress")
        assert "already 'in_progress'" in _text(resp)

    @pytest.mark.asyncio
    async def test_finish_subtask_activates_next(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 2)
        await nb.update_subtask_state(0, "in_progress")
        resp = await nb.finish_subtask(0, "concrete outcome")
        assert "next subtask named 'step1' is activated" in _text(resp)
        assert nb.current_plan.subtasks[0].state == "done"
        assert nb.current_plan.subtasks[1].state == "in_progress"

    @pytest.mark.asyncio
    async def test_finish_last_subtask_leaves_plan_open(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 1)
        await nb.update_subtask_state(0, "in_progress")
        await nb.finish_subtask(0, "outcome")
        assert nb.current_plan is not None
        assert nb.current_plan.state == "todo"

    @pytest.mark.asyncio
    async def test_finish_out_of_order_blocked(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 2)
        resp = await nb.finish_subtask(1, "outcome")
        assert "previous subtask" in _text(resp)

    @pytest.mark.asyncio
    async def test_abandoned_subtask_unblocks_successor(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 2)
        await nb.update_subtask_state(0, "abandoned")
        resp = await nb.update_subtask_state(1, "in_progress")
        assert "marked as 'in_progress'" in _text(resp)

    @pytest.mark.asyncio
    async def test_string_index_is_coerced(self, nb: PlanNotebook) -> None:
        await _create(nb, 2)
        resp = await nb.update_subtask_state("0", "in_progress")
        assert "marked as 'in_progress'" in _text(resp)

    @pytest.mark.asyncio
    async def test_view_subtasks_reports_invalid_index(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 2)
        out = _text(await nb.view_subtasks([0, 7]))
        assert "Subtask at index 0" in out
        assert "Invalid subtask_idx" in out


class TestFinishPlan:
    @pytest.mark.asyncio
    async def test_finish_moves_plan_to_history(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb)
        resp = await nb.finish_plan("done", "all good")
        assert "finished successfully as 'done'" in _text(resp)
        assert nb.current_plan is None
        assert len(nb.history) == 1
        assert nb._plan_recently_finished is True

    @pytest.mark.asyncio
    async def test_finish_without_plan(self, nb: PlanNotebook) -> None:
        assert "no plan to finish" in _text(
            await nb.finish_plan("done", "x"),
        )

    @pytest.mark.asyncio
    async def test_history_tool_lists_plan(self, nb: PlanNotebook) -> None:
        await _create(nb)
        await nb.finish_plan("abandoned", "cancelled")
        assert "Plan named 'demo'" in _text(await nb.view_historical_plans())


class TestChangeHooks:
    @pytest.mark.asyncio
    async def test_hook_fires_on_every_mutation(
        self,
        nb: PlanNotebook,
    ) -> None:
        seen: list[object] = []
        nb.register_plan_change_hook("t", lambda _nb, plan: seen.append(plan))

        await _create(nb, 2)
        await nb.update_subtask_state(0, "in_progress")
        await nb.finish_plan("done", "x")

        assert len(seen) == 3
        assert seen[-1] is None  # plan cleared on finish

    @pytest.mark.asyncio
    async def test_failing_hook_does_not_break_tool(
        self,
        nb: PlanNotebook,
    ) -> None:
        def _boom(_nb, _plan):
            raise RuntimeError("hook exploded")

        nb.register_plan_change_hook("boom", _boom)
        assert "created successfully" in _text(await _create(nb))

    @pytest.mark.asyncio
    async def test_async_hook_is_awaited(self, nb: PlanNotebook) -> None:
        seen: list[object] = []

        async def _hook(_nb, plan):
            seen.append(plan)

        nb.register_plan_change_hook("async", _hook)
        await _create(nb)
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_remove_hook(self, nb: PlanNotebook) -> None:
        seen: list[object] = []
        nb.register_plan_change_hook("t", lambda _n, p: seen.append(p))
        nb.remove_plan_change_hook("t")
        await _create(nb)
        assert seen == []


class TestStateDict:
    @pytest.mark.asyncio
    async def test_round_trip(self, nb: PlanNotebook) -> None:
        await _create(nb, 2)
        await nb.update_subtask_state(0, "in_progress")
        nb._plan_awaiting_user_confirm = True
        nb._plan_tool_gate = True

        state = nb.state_dict()

        restored = PlanNotebook()
        restored.load_state_dict(state)

        assert restored.current_plan is not None
        assert restored.current_plan.id == nb.current_plan.id
        assert restored.current_plan.subtasks[0].state == "in_progress"
        assert restored._plan_awaiting_user_confirm is True
        assert restored._plan_tool_gate is True
        # same-turn-only flags never survive
        assert restored._plan_just_mutated is False

    @pytest.mark.asyncio
    async def test_history_survives_round_trip(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb)
        await nb.finish_plan("done", "x")
        restored = PlanNotebook()
        restored.load_state_dict(nb.state_dict())
        assert len(restored.history) == 1
        assert restored.current_plan is None

    def test_load_tolerates_garbage(self) -> None:
        nb = PlanNotebook()
        nb.load_state_dict(None)
        nb.load_state_dict({"current_plan": {"nope": 1}})
        assert nb.current_plan is None


class TestGateAndHints:
    def test_gate_blocks_non_plan_tools_until_create(self) -> None:
        nb = PlanNotebook()
        set_plan_gate(nb, True)
        assert check_plan_tool_gate(nb, "create_plan") is None
        blocked = check_plan_tool_gate(nb, "execute_shell_command")
        assert blocked and "MUST call 'create_plan'" in blocked

    @pytest.mark.asyncio
    async def test_gate_clears_once_plan_exists(self) -> None:
        nb = PlanNotebook()
        set_plan_gate(nb, True)
        await _create(nb)
        assert check_plan_tool_gate(nb, "execute_shell_command") is None
        assert nb._plan_tool_gate is False

    def test_awaiting_confirm_allows_only_plan_management(self) -> None:
        nb = PlanNotebook()
        nb._plan_awaiting_user_confirm = True
        for allowed in ("create_plan", "revise_current_plan", "finish_plan"):
            assert check_plan_tool_gate(nb, allowed) is None
        blocked = check_plan_tool_gate(nb, "update_subtask_state")
        assert blocked and "wait for their confirmation" in blocked

    def test_clear_resets_same_turn_flags(self) -> None:
        nb = PlanNotebook()
        nb._plan_awaiting_user_confirm = True
        nb._plan_just_mutated = True
        nb._plan_text_only_after_mutation = True
        clear_plan_awaiting_user_confirm(nb)
        assert nb._plan_awaiting_user_confirm is False
        assert nb._plan_just_mutated is False
        assert nb._plan_text_only_after_mutation is False

    def test_none_notebook_is_inert(self) -> None:
        assert check_plan_tool_gate(None, "anything") is None
        assert should_skip_auto_continue(None) is False
        clear_plan_awaiting_user_confirm(None)  # must not raise

    def test_skip_auto_continue_while_awaiting(self) -> None:
        nb = PlanNotebook()
        nb._plan_awaiting_user_confirm = True
        assert should_skip_auto_continue(nb) is True

    def test_skip_auto_continue_consumes_just_mutated(self) -> None:
        nb = PlanNotebook()
        nb._plan_just_mutated = True
        assert should_skip_auto_continue(nb) is True
        assert should_skip_auto_continue(nb) is False

    def test_skip_auto_continue_after_finish(self) -> None:
        nb = PlanNotebook()
        nb._plan_recently_finished = True
        assert should_skip_auto_continue(nb) is True

    @pytest.mark.asyncio
    async def test_hint_none_without_gate_or_plan(self) -> None:
        hint = SimplePlanToHint()
        nb = PlanNotebook(plan_to_hint=hint)
        hint.bind_notebook(nb)
        assert await nb.get_current_hint() is None

    @pytest.mark.asyncio
    async def test_hint_asks_for_plan_when_gated(self) -> None:
        hint = SimplePlanToHint()
        nb = PlanNotebook(plan_to_hint=hint)
        hint.bind_notebook(nb)
        set_plan_gate(nb, True)
        text = await nb.get_current_hint()
        assert text and "create_plan" in text
        assert text.startswith("<system-hint>")

    @pytest.mark.asyncio
    async def test_hint_branches_follow_plan_progress(
        self,
        nb: PlanNotebook,
    ) -> None:
        await _create(nb, 2)

        nb._plan_just_mutated = True
        assert "JUST created or revised" in await nb.get_current_hint()

        nb._plan_just_mutated = False
        assert "Check the user's LATEST message" in (
            await nb.get_current_hint()
        )

        await nb.update_subtask_state(0, "in_progress")
        in_progress = await nb.get_current_hint()
        assert "Subtask 0 ('step0') is in_progress" in in_progress

        await nb.finish_subtask(0, "outcome")
        await nb.finish_subtask(1, "outcome")
        assert "Call 'finish_plan'" in await nb.get_current_hint()

    @pytest.mark.asyncio
    async def test_hint_guard_after_finish(self, nb: PlanNotebook) -> None:
        await _create(nb)
        await nb.finish_plan("done", "x")
        text = await nb.get_current_hint()
        assert text and "previous plan was finished" in text

    @pytest.mark.asyncio
    async def test_in_progress_hint_omits_finished_outcomes(
        self,
        nb: PlanNotebook,
    ) -> None:
        """Compact text keeps per-iteration context cost constant."""
        await _create(nb, 3)
        await nb.update_subtask_state(0, "in_progress")
        await nb.finish_subtask(0, "SECRET-OUTCOME-STRING")
        text = await nb.get_current_hint()
        assert "SECRET-OUTCOME-STRING" not in text
        assert "[done] step0" in text
