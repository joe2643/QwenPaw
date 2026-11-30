# -*- coding: utf-8 -*-
"""``PlanNotebook`` — the mutable plan container plus its agent tools.

AgentScope 2.x dropped ``agentscope.plan`` entirely, so the notebook the
pre-2.0 fork relied on no longer exists.  This is a trimmed re-implementation
that keeps the tool contract (names, argument names, validation semantics and
response wording) identical to AgentScope 1.0.18 while dropping the parts the
fork never used:

* the pluggable ``PlanStorageBase`` hierarchy → a plain in-memory list;
* ``recover_historical_plan`` → removed (never surfaced by the fork);
* ``StateModule`` inheritance → explicit ``state_dict`` /
  ``load_state_dict``, because ``agentscope.module.StateModule`` is gone
  in 2.x.

The confirmation-flow flags (``_plan_awaiting_user_confirm`` etc.) that the
fork used to monkey-patch onto the upstream object are now declared fields,
so the behaviour is discoverable instead of implicit.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Callable, Literal

from .models import Plan, SubTask

logger = logging.getLogger(__name__)

PlanChangeHook = Callable[["PlanNotebook", Plan | None], Any]


def _text_response(text: str) -> Any:
    """Build a single-text ``ToolResponse``.

    Imported lazily so this module stays importable without agentscope
    (the pure data path is exercised by unit tests that never build tools).
    """
    from agentscope.message import TextBlock
    from agentscope.tool import ToolResponse

    return ToolResponse(content=[TextBlock(type="text", text=text)])


class PlanNotebook:
    """Hold the active plan and expose the plan-management tools."""

    def __init__(
        self,
        plan_to_hint: Callable[[Plan | None], str | None] | None = None,
        max_history: int = 20,
    ) -> None:
        self.plan_to_hint = plan_to_hint
        self.current_plan: Plan | None = None
        self.history: list[Plan] = []
        self._max_history = max_history
        self._plan_change_hooks: "OrderedDict[str, PlanChangeHook]" = (
            OrderedDict()
        )
        # Incremented on every successful mutation.  Callers compare the
        # value before/after a tool call to tell "the plan really changed"
        # apart from "the tool returned a validation error".
        self.mutation_seq: int = 0

        # ── confirmation-flow flags (fork-specific) ──
        # Set right after create/revise: only plan-management tools may run
        # until the user answers.
        self._plan_awaiting_user_confirm: bool = False
        # True for exactly one reasoning pass after a plan mutation.
        self._plan_just_mutated: bool = False
        # Forces the post-mutation reasoning pass to be text-only.
        self._plan_text_only_after_mutation: bool = False
        # Set when ``/plan`` armed the gate but no plan exists yet.
        self._plan_tool_gate: bool = False
        # Set when a plan was just finished/abandoned.
        self._plan_recently_finished: bool = False

    # ------------------------------------------------------------ hooks
    def register_plan_change_hook(
        self,
        hook_name: str,
        hook: PlanChangeHook,
    ) -> None:
        """Register *hook*, called after every plan mutation."""
        self._plan_change_hooks[hook_name] = hook

    def remove_plan_change_hook(self, hook_name: str) -> None:
        """Drop a previously registered hook."""
        self._plan_change_hooks.pop(hook_name, None)

    async def _trigger_plan_change_hooks(self) -> None:
        """Run every change hook, swallowing individual failures."""
        import inspect

        self.mutation_seq += 1
        for name, hook in list(self._plan_change_hooks.items()):
            try:
                result = hook(self, self.current_plan)
                if inspect.isawaitable(result):
                    await result
            except Exception:  # pragma: no cover - defensive
                logger.debug(
                    "plan change hook %r failed",
                    name,
                    exc_info=True,
                )

    # ------------------------------------------------------------ helpers
    def _validate_current_plan(self) -> str | None:
        """Return an error string when no plan is active."""
        if self.current_plan is None:
            return (
                "The current plan is None, you need to create a plan by "
                "calling create_plan() first."
            )
        return None

    @staticmethod
    def _coerce_idx(subtask_idx: Any) -> int | None:
        """Best-effort ``int`` coercion mirroring upstream leniency."""
        if isinstance(subtask_idx, bool):
            return None
        if isinstance(subtask_idx, int):
            return subtask_idx
        if isinstance(subtask_idx, str):
            try:
                return int(subtask_idx)
            except ValueError:
                return None
        return None

    # ------------------------------------------------------------ tools
    async def create_plan(
        self,
        name: str,
        description: str,
        expected_outcome: str,
        subtasks: list[SubTask],
    ) -> Any:
        """Create a plan by given name and sub-tasks.

        Args:
            name (`str`):
                The plan name, should be concise, descriptive and not exceed
                10 words.
            description (`str`):
                The plan description, including the constraints, target and
                outcome to be achieved. The description should be clear,
                specific and concise, and all the constraints, target and
                outcome should be specific and measurable.
            expected_outcome (`str`):
                The expected outcome of the plan, which should be specific,
                concrete and measurable.
            subtasks (`list[SubTask]`):
                A list of sequential sub-tasks that make up the plan.
        """
        try:
            parsed = [SubTask.model_validate(st) for st in subtasks or []]
        except Exception as exc:
            return _text_response(f"Error: invalid subtasks — {exc}")

        if not parsed:
            return _text_response(
                "Error: a plan needs at least one subtask.",
            )

        plan = Plan(
            name=name,
            description=description,
            expected_outcome=expected_outcome,
            subtasks=parsed,
        )

        if self.current_plan is None:
            text = f"Plan '{name}' created successfully."
        else:
            text = (
                f"The current plan named '{self.current_plan.name}' is "
                f"replaced by the newly created plan named '{name}'."
            )

        self.current_plan = plan
        self._plan_recently_finished = False
        await self._trigger_plan_change_hooks()
        return _text_response(text)

    async def revise_current_plan(
        self,
        subtask_idx: int,
        action: Literal["add", "revise", "delete"],
        subtask: SubTask | None = None,
    ) -> Any:
        """Revise the current plan by adding, revising or deleting a subtask.

        Args:
            subtask_idx (`int`):
                The index of the sub-task to be revised, starting from 0.
            action (`Literal["add", "revise", "delete"]`):
                "add" inserts before the given index, "revise" replaces the
                sub-task at the index, "delete" removes it.
            subtask (`SubTask | None`, optional):
                The sub-task to be added or revised. Required for "add" and
                "revise".
        """
        err = self._validate_current_plan()
        if err:
            return _text_response(f"Error: {err}")

        idx = self._coerce_idx(subtask_idx)
        if idx is None:
            return _text_response(
                "Error: Invalid type for argument 'subtask_idx'. Expected "
                f"'int', but got '{type(subtask_idx)}'.",
            )

        if action not in ("add", "revise", "delete"):
            return _text_response(
                f"Error: Invalid action '{action}'. Must be one of 'add', "
                "'revise', 'delete'.",
            )

        if action in ("add", "revise") and subtask is None:
            return _text_response(
                f"Error: The subtask must be provided when action is "
                f"'{action}', but got None.",
            )

        plan = self.current_plan
        n = len(plan.subtasks)

        if action != "add" and not 0 <= idx < n:
            return _text_response(
                f"Error: Invalid subtask_idx '{idx}' for action '{action}'. "
                f"Must be between 0 and {n - 1}.",
            )
        if action == "add" and not 0 <= idx <= n:
            return _text_response(
                f"Error: Invalid subtask_idx '{idx}' for action 'add'. "
                f"Must be between 0 and {n}.",
            )

        parsed: SubTask | None = None
        if subtask is not None:
            try:
                parsed = SubTask.model_validate(subtask)
            except Exception as exc:
                return _text_response(f"Error: invalid subtask — {exc}")

        if action == "delete":
            removed = plan.subtasks.pop(idx)
            await self._trigger_plan_change_hooks()
            return _text_response(
                f"Subtask (named '{removed.name}') at index {idx} is "
                "deleted successfully.",
            )

        assert parsed is not None
        if action == "add":
            plan.subtasks.insert(idx, parsed)
            await self._trigger_plan_change_hooks()
            return _text_response(
                f"New subtask is added successfully at index {idx}.",
            )

        plan.subtasks[idx] = parsed
        await self._trigger_plan_change_hooks()
        return _text_response(
            f"Subtask at index {idx} is revised successfully.",
        )

    async def update_subtask_state(
        self,
        subtask_idx: int,
        state: Literal["todo", "in_progress", "abandoned"],
    ) -> Any:
        """Update the state of a subtask by given index and state.

        To mark a subtask as done you SHOULD call ``finish_subtask`` instead,
        with the specific outcome.

        Args:
            subtask_idx (`int`):
                The index of the subtask to be updated, starting from 0.
            state (`Literal["todo", "in_progress", "abandoned"]`):
                The new state of the subtask.
        """
        err = self._validate_current_plan()
        if err:
            return _text_response(f"Error: {err}")

        idx = self._coerce_idx(subtask_idx)
        if idx is None:
            return _text_response(
                "Invalid type for argument 'subtask_idx'. Expected 'int', "
                f"but got '{type(subtask_idx)}'.",
            )

        plan = self.current_plan
        n = len(plan.subtasks)
        if not 0 <= idx < n:
            return _text_response(
                f"Invalid subtask_idx '{idx}'. Must be between 0 and {n - 1}.",
            )

        if state not in ("todo", "in_progress", "abandoned"):
            return _text_response(
                f"Invalid state '{state}'. Must be one of 'todo', "
                "'in_progress', 'abandoned'.",
            )

        if state == "in_progress":
            for i, st in enumerate(plan.subtasks):
                if i < idx and st.state not in ("done", "abandoned"):
                    return _text_response(
                        f"Subtask (at index {i}) named '{st.name}' is not "
                        "done yet. You should finish the previous subtasks "
                        "first.",
                    )
                if st.state == "in_progress":
                    return _text_response(
                        f"Subtask (at index {i}) named '{st.name}' is "
                        "already 'in_progress'. You should finish it first "
                        "before starting another subtask.",
                    )

        plan.subtasks[idx].state = state
        suffix = plan.refresh_plan_state()

        await self._trigger_plan_change_hooks()
        return _text_response(
            f"Subtask at index {idx}, named '{plan.subtasks[idx].name}' is "
            f"marked as '{state}' successfully. " + suffix,
        )

    async def finish_subtask(
        self,
        subtask_idx: int,
        subtask_outcome: str,
    ) -> Any:
        """Label the subtask as done by given index and outcome.

        Args:
            subtask_idx (`int`):
                The index of the sub-task to be marked as done, from 0.
            subtask_outcome (`str`):
                The specific outcome of the sub-task — concrete data,
                information or file paths, not a description of what you did.
        """
        err = self._validate_current_plan()
        if err:
            return _text_response(f"Error: {err}")

        idx = self._coerce_idx(subtask_idx)
        if idx is None:
            return _text_response(
                "Invalid type for argument 'subtask_idx'. Expected 'int', "
                f"but got '{type(subtask_idx)}'.",
            )

        plan = self.current_plan
        n = len(plan.subtasks)
        if not 0 <= idx < n:
            return _text_response(
                f"Invalid subtask_idx '{idx}'. Must be between 0 and {n - 1}.",
            )

        for i, st in enumerate(plan.subtasks[:idx]):
            if st.state not in ("done", "abandoned"):
                return _text_response(
                    f"Cannot finish subtask at index {idx} because the "
                    f"previous subtask (at index {i}) named '{st.name}' is "
                    "not done yet. You should finish the previous subtasks "
                    "first.",
                )

        plan.subtasks[idx].finish(subtask_outcome)

        if idx + 1 < n:
            plan.subtasks[idx + 1].state = "in_progress"
            plan.refresh_plan_state()
            nxt = plan.subtasks[idx + 1]
            await self._trigger_plan_change_hooks()
            return _text_response(
                f"Subtask (at index {idx}) named '{plan.subtasks[idx].name}' "
                f"is marked as done successfully. The next subtask named "
                f"'{nxt.name}' is activated.",
            )

        plan.refresh_plan_state()
        await self._trigger_plan_change_hooks()
        return _text_response(
            f"Subtask (at index {idx}) named '{plan.subtasks[idx].name}' is "
            "marked as done successfully. ",
        )

    async def view_subtasks(self, subtask_idx: list[int]) -> Any:
        """View the details of the sub-tasks by given indexes.

        Args:
            subtask_idx (`list[int]`):
                The indexes of the sub-tasks to be viewed, starting from 0.
        """
        err = self._validate_current_plan()
        if err:
            return _text_response(f"Error: {err}")

        plan = self.current_plan
        n = len(plan.subtasks)
        chunks: list[str] = []
        invalid: list[Any] = []

        for raw in subtask_idx or []:
            idx = self._coerce_idx(raw)
            if idx is None or not 0 <= idx < n:
                invalid.append(raw)
                continue
            chunks.append(
                f"Subtask at index {idx}:\n```\n"
                f"{plan.subtasks[idx].to_markdown(detailed=True)}\n```\n",
            )

        if invalid:
            chunks.append(
                f"Invalid subtask_idx '{invalid}'. Must be between 0 and "
                f"{n - 1}.",
            )

        return _text_response("\n".join(chunks))

    async def finish_plan(
        self,
        state: Literal["done", "abandoned"],
        outcome: str,
    ) -> Any:
        """Finish or abandon the current plan.

        Args:
            state (`Literal["done", "abandoned"]`):
                "done" closes the plan with *outcome*; "abandoned" records
                *outcome* as the reason for dropping it.
            outcome (`str`):
                The specific outcome, or the reason for abandoning.
        """
        if self.current_plan is None:
            return _text_response("There is no plan to finish.")

        if state not in ("done", "abandoned"):
            return _text_response(
                f"Invalid state '{state}'. Must be 'done' or 'abandoned'.",
            )

        self.current_plan.finish(state, outcome)
        self.history.append(self.current_plan)
        if len(self.history) > self._max_history:
            self.history = self.history[-self._max_history :]

        self.current_plan = None
        self._plan_recently_finished = True
        self._plan_awaiting_user_confirm = False
        self._plan_tool_gate = False
        await self._trigger_plan_change_hooks()
        return _text_response(
            f"The current plan is finished successfully as '{state}'.",
        )

    async def view_historical_plans(self) -> Any:
        """View the plans finished or abandoned earlier in this session."""
        if not self.history:
            return _text_response("There is no historical plan yet.")
        return _text_response(
            "\n".join(
                f"Plan named '{p.name}':\n"
                f"- ID: {p.id}\n"
                f"- Created at: {p.created_at}\n"
                f"- Description: {p.description}\n"
                f"- State: {p.state}\n"
                for p in self.history
            ),
        )

    # ------------------------------------------------------------ hint
    async def get_current_hint(self) -> str | None:
        """Return the system hint for the current plan, if any."""
        if self.plan_to_hint is None:
            return None
        return self.plan_to_hint(self.current_plan)

    # ------------------------------------------------------------ state
    def state_dict(self) -> dict[str, Any]:
        """Serialise the notebook to a JSON-safe dict."""
        return {
            "current_plan": (
                self.current_plan.model_dump()
                if self.current_plan is not None
                else None
            ),
            "history": [p.model_dump() for p in self.history],
            "awaiting_user_confirm": self._plan_awaiting_user_confirm,
            "tool_gate": self._plan_tool_gate,
            "recently_finished": self._plan_recently_finished,
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        """Restore the notebook from :meth:`state_dict` output."""
        if not isinstance(state, dict):
            return

        raw_plan = state.get("current_plan")
        if raw_plan:
            try:
                self.current_plan = Plan.model_validate(raw_plan)
            except Exception:
                logger.debug("Failed to restore current_plan", exc_info=True)
                self.current_plan = None
        else:
            self.current_plan = None

        history: list[Plan] = []
        for raw in state.get("history") or []:
            try:
                history.append(Plan.model_validate(raw))
            except Exception:
                logger.debug("Skipped unparseable historical plan")
        self.history = history

        self._plan_awaiting_user_confirm = bool(
            state.get("awaiting_user_confirm"),
        )
        self._plan_tool_gate = bool(state.get("tool_gate"))
        self._plan_recently_finished = bool(state.get("recently_finished"))
        # Same-turn-only flags never survive a reload.
        self._plan_just_mutated = False
        self._plan_text_only_after_mutation = False


__all__ = ["PlanNotebook", "PlanChangeHook"]
