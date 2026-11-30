# -*- coding: utf-8 -*-
"""``PlanMode`` — the AgentScope-2.0 mount point for plan mode.

The pre-2.0 fork wired plan mode straight into ``app/runner/runner.py``:
it built an ``agentscope.plan.PlanNotebook``, handed it to the agent
constructor, patched gate flags onto the notebook and hooked plan changes
to the SSE broadcaster.  None of those seams exist in 2.0 — the runner was
replaced by ``runtime/`` and modes now register themselves declaratively
through :class:`~qwenpaw.modes.base.AgentMode`.

This module therefore re-expresses the same feature as a normal mode:

* ``commands()``            → ``/plan``
* ``tools()``               → the seven plan-management tools,
                              ``requires_modes=("plan",)``
* ``prompt_contributors()`` → the hint injected each turn
* ``is_active()``           → drives tool selection

Notebooks are held per session in memory, mirroring how ``GoalMode`` keeps
``GoalSession`` objects.  See ``memory/2026-07-25-plan-restore.md`` for the
persistence gap this creates versus the 1.x implementation.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

from ..modes.base import AgentMode
from ..app.agent_context import (
    get_current_agent_id,
    get_current_session_id,
)
from .broadcast import broadcast_plan_update
from .hints import SimplePlanToHint, clear_plan_awaiting_user_confirm
from .notebook import PlanNotebook
from .schemas import plan_to_response

if TYPE_CHECKING:
    from agentscope.message import Msg

    from ..runtime.hooks import HookBase, HookContext
    from ..runtime.prompt_manager import PromptContributor
    from ..runtime.slash_command_registry import CommandSpec
    from ..runtime.tool_registry import ToolDescriptor

logger = logging.getLogger(__name__)

PLAN_HELP_TEXT = "Plan mode — decompose a task, confirm, then execute"

_USAGE = (
    "Usage: /plan <description>\n"
    "Example: /plan migrate the auth module to the new API\n"
    "\n"
    "The agent will draft a plan, show it to you, and wait for your "
    "confirmation before executing anything."
)


class PlanMode(AgentMode):
    """Bundle the plan tools, hint contributor and ``/plan`` command."""

    name = "plan"

    def __init__(self) -> None:
        self._notebooks: dict[str, PlanNotebook] = {}

    # ------------------------------------------------------------ session
    @staticmethod
    def _session_key(ctx: Any = None) -> str:
        """Resolve the notebook key for the current request."""
        if ctx is not None:
            key = getattr(ctx, "session_id", None)
            if isinstance(ctx, dict):
                key = ctx.get("session_id")
            if key:
                return str(key)
        return get_current_session_id() or "default"

    def notebook(
        self,
        ctx: Any = None,
        *,
        create: bool = False,
    ) -> PlanNotebook | None:
        """Return (optionally creating) the notebook for this session."""
        key = self._session_key(ctx)
        nb = self._notebooks.get(key)
        if nb is None and create:
            nb = self._build_notebook(key)
            self._notebooks[key] = nb
        return nb

    def _build_notebook(self, session_key: str) -> PlanNotebook:
        """Construct a notebook wired to the SSE broadcaster."""
        hint_gen = SimplePlanToHint()
        nb = PlanNotebook(plan_to_hint=hint_gen)
        hint_gen.bind_notebook(nb)

        agent_id = get_current_agent_id()

        def _on_plan_change(
            notebook: PlanNotebook,
            plan: Any,
        ) -> None:
            self._track_mutation(notebook, plan)
            payload = {
                "type": "plan_update",
                "plan": (
                    plan_to_response(plan).model_dump()
                    if plan is not None
                    else None
                ),
            }
            broadcast_plan_update(
                agent_id,
                payload,
                session_id=session_key,
            )

        nb.register_plan_change_hook("qwenpaw_sse", _on_plan_change)
        return nb

    @staticmethod
    def _track_mutation(nb: PlanNotebook, plan: Any) -> None:
        """Maintain the just-mutated / recently-finished edge flags.

        Ported from ``runner.py::_on_plan_change`` in the 1.x fork.  The
        confirmation lock itself lives in :func:`_arm_confirmation`, which
        the mutating tool wrappers call — this hook only tracks the
        had-plan / plan-id edges the hint selector reads.
        """
        # pylint: disable=protected-access
        if getattr(nb, "_loading_from_state", False):
            nb._qp_had_plan = plan is not None
            nb._qp_prev_plan_id = plan.id if plan is not None else None
            return

        had_plan = getattr(nb, "_qp_had_plan", False)
        prev_id = getattr(nb, "_qp_prev_plan_id", None)

        if plan is not None:
            if not had_plan or plan.id != prev_id:
                nb._plan_just_mutated = True
            nb._qp_prev_plan_id = plan.id
        else:
            if had_plan:
                nb._plan_recently_finished = True
                nb._plan_awaiting_user_confirm = False
            nb._qp_prev_plan_id = None
        nb._qp_had_plan = plan is not None

    async def on_conversation_reset(self, ctx: "HookContext") -> None:
        """Drop every notebook on ``/new`` and ``/clear``."""
        agent_id = get_current_agent_id()
        for key in list(self._notebooks):
            self._notebooks.pop(key, None)
            try:
                broadcast_plan_update(
                    agent_id,
                    {"type": "plan_update", "plan": None},
                    session_id=key,
                )
            except Exception:  # pragma: no cover - defensive
                logger.debug("plan clear broadcast failed", exc_info=True)

    def is_active(self, ctx: "HookContext") -> bool:
        """Plan mode is active when a notebook exists for this session.

        Config-level ``plan.enabled`` also activates it, so the tools are
        available without typing ``/plan`` when an operator opted in.
        """
        cfg = getattr(ctx, "agent_config", None)
        plan_cfg = getattr(cfg, "plan", None)
        if plan_cfg is not None and getattr(plan_cfg, "enabled", False):
            return True
        return self.notebook(ctx) is not None

    # ------------------------------------------------------------ hooks
    def hooks(self) -> list["HookBase"]:
        """Register the per-turn flag reset.

        See :mod:`qwenpaw.plan.hooks` for why this must land in
        ``PRE_AGENT_BUILD`` rather than ``PRE_EXECUTE``.
        """
        from .hooks import PlanTurnResetHook

        return [PlanTurnResetHook(self)]

    # ------------------------------------------------------------ commands
    def commands(self) -> list["CommandSpec"]:
        from ..runtime.slash_command_registry import CommandSpec

        return [
            CommandSpec(
                name="plan",
                handler=self._plan_handler,
                category="builtin",
                help_text=PLAN_HELP_TEXT,
                metadata={"builtin": True},
            ),
        ]

    async def _plan_handler(
        self,
        ctx: Any,
        args: str,
    ) -> Optional["Msg"]:
        """Handle ``/plan [description]``.

        With a description: arm the gate and let the agent run so it calls
        ``create_plan`` first.  Without: return a status/usage message and
        skip the agent.
        """
        text = (args or "").strip()
        if not text:
            return _info_msg(self._status_text(ctx))

        nb = self.notebook(ctx, create=True)
        # Arm the gate only when no plan is running yet; a live plan means
        # the user is refining an existing one.
        if nb.current_plan is None:
            nb._plan_tool_gate = True  # pylint: disable=protected-access
        nb._plan_recently_finished = False  # pylint: disable=protected-access

        logger.info("Plan mode: gate armed, desc=%s", text[:60])
        _rewrite_user_msg(ctx, text)
        return None

    def _status_text(self, ctx: Any) -> str:
        """Render ``/plan`` with no arguments."""
        nb = self.notebook(ctx)
        if nb is None or nb.current_plan is None:
            return _USAGE
        return (
            "Current plan:\n```\n"
            f"{nb.current_plan.to_markdown()}\n```\n\n" + _USAGE
        )

    # ------------------------------------------------------------ tools
    def tools(self) -> list["ToolDescriptor"]:
        from ..runtime.tool_registry import ToolDescriptor
        from .tools import PLAN_TOOL_FACTORIES

        descriptors: list["ToolDescriptor"] = []
        for factory, desc in PLAN_TOOL_FACTORIES:
            func = factory(self)
            descriptors.append(
                ToolDescriptor(
                    name=func.__name__,
                    func=func,
                    requires_modes=("plan",),
                    async_execution=True,
                    description=desc,
                ),
            )
        return descriptors

    def require_notebook(self) -> PlanNotebook:
        """Return the current session's notebook, creating one on demand."""
        nb = self.notebook(create=True)
        if nb is None:  # pragma: no cover - create=True always yields one
            raise RuntimeError("plan notebook could not be created")
        return nb

    @staticmethod
    def arm_confirmation(nb: PlanNotebook, *, changed: bool) -> None:
        """Lock the notebook into "waiting for the user" after a mutation.

        ``changed`` is derived from ``PlanNotebook.mutation_seq`` so a tool
        call that only returned a validation error does not arm the gate.

        In the 1.x fork this lock was applied by ``react_agent`` *before*
        ``create_plan`` / ``revise_current_plan`` ran (a pre-lock, to win
        the race against sibling ``tool_use`` blocks in the same assistant
        message).  2.0 exposes no equivalent pre-tool hook, so the lock is
        applied immediately after the mutation instead — see the restore
        report for the consequences.
        """
        if not changed:
            return
        # pylint: disable=protected-access
        nb._plan_just_mutated = True
        nb._plan_awaiting_user_confirm = True
        nb._plan_text_only_after_mutation = True

    # ------------------------------------------------------------ prompt
    def prompt_contributors(self) -> list["PromptContributor"]:
        from .contributor import PlanPromptContributor

        return [PlanPromptContributor(owner=self)]

    def hint_for(self, ctx: Any) -> str | None:
        """Return the plan hint for this turn, or ``None``."""
        nb = self.notebook(ctx)
        if nb is None or nb.plan_to_hint is None:
            return None
        return nb.plan_to_hint(nb.current_plan)

    def begin_user_turn(self, ctx: Any) -> None:
        """Clear same-turn-only flags at the start of a user turn."""
        nb = self.notebook(ctx)
        if nb is not None:
            clear_plan_awaiting_user_confirm(nb)


def _info_msg(text: str) -> "Msg":
    """Wrap *text* into a system ``Msg`` for direct display."""
    from agentscope.message import Msg, TextBlock

    return Msg(
        name="system",
        content=[TextBlock(type="text", text=text)],
        role="system",
    )


def _rewrite_user_msg(ctx: Any, text: str) -> None:
    """Replace the last user message with *text* (drops the slash prefix)."""
    from agentscope.message import Msg, TextBlock

    msgs = getattr(ctx, "input_msgs", None)
    if not msgs:
        return
    last = msgs[-1]
    if not isinstance(last, Msg):
        return
    last.content = [TextBlock(type="text", text=text)]


__all__ = ["PlanMode", "PLAN_HELP_TEXT"]
