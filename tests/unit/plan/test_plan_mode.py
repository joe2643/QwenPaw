# -*- coding: utf-8 -*-
"""Integration tests for ``PlanMode`` on the 2.0 mode/tool seams.

The most valuable assertion here is that every plan tool survives
``FunctionTool`` construction: AgentScope 2.0 builds the JSON schema from
live annotation objects, so a stray ``from __future__ import annotations``
in ``qwenpaw/plan/tools.py`` silently breaks ``create_plan`` (pydantic
cannot resolve the string ``"list[SubTask]"``).  That regression is not
visible from the pure notebook tests.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qwenpaw.app.workspace.workspace_plugins import WorkspacePlugins
from qwenpaw.plan import broadcast
from qwenpaw.plan.mode import PlanMode

PLAN_TOOLS = {
    "create_plan",
    "revise_current_plan",
    "update_subtask_state",
    "finish_subtask",
    "view_subtasks",
    "finish_plan",
    "view_historical_plans",
}


@pytest.fixture(autouse=True)
def _clean_broadcast_state():
    # pylint: disable=protected-access
    broadcast._queues.clear()
    broadcast._live_plan_cache.clear()
    yield
    broadcast._queues.clear()
    broadcast._live_plan_cache.clear()


def _ctx(session_id: str = "s1", plan_enabled: bool = False):
    return SimpleNamespace(
        session_id=session_id,
        agent_config=SimpleNamespace(
            plan=SimpleNamespace(enabled=plan_enabled),
        ),
    )


def _tool_map(mode: PlanMode) -> dict:
    return {d.name: d for d in mode.tools()}


def _text(resp) -> str:
    block = resp.content[0]
    return block["text"] if isinstance(block, dict) else block.text


def _msg_text(msg) -> str:
    """Read the first text block of a ``Msg`` (2.0 uses pydantic blocks)."""
    block = msg.content[0]
    return block["text"] if isinstance(block, dict) else block.text


class TestRegistration:
    def test_registers_into_workspace_plugins(self) -> None:
        plugins = WorkspacePlugins()
        workspace = SimpleNamespace(plugins=plugins)
        plugins.register_mode(PlanMode(), workspace)

        assert [m.name for m in plugins.modes] == ["plan"]
        assert set(plugins.tool_registry.names()) == PLAN_TOOLS
        assert [c.name for c in plugins.prompt_manager._contributors] == [
            "plan-mode-hint",
        ]

    def test_tools_are_mode_gated(self) -> None:
        plugins = WorkspacePlugins()
        plugins.register_mode(PlanMode(), SimpleNamespace(plugins=plugins))

        off = plugins.tool_registry.filter(active_modes=set())
        on = plugins.tool_registry.filter(active_modes={"plan"})

        assert off == []
        assert {d.name for d in on} == PLAN_TOOLS

    def test_is_active_follows_config_flag(self) -> None:
        mode = PlanMode()
        assert mode.is_active(_ctx(plan_enabled=False)) is False
        assert mode.is_active(_ctx(plan_enabled=True)) is True

    @pytest.mark.asyncio
    async def test_is_active_after_slash_plan(self) -> None:
        mode = PlanMode()
        ctx = _ctx()
        assert mode.is_active(ctx) is False
        await mode._plan_handler(ctx, "do the thing")
        assert mode.is_active(ctx) is True


class TestToolSchemas:
    """Guards the annotation contract AgentScope 2.0 depends on."""

    @pytest.mark.asyncio
    async def test_every_tool_builds_a_schema(self) -> None:
        from agentscope.tool import FunctionTool, Toolkit

        mode = PlanMode()
        toolkit = Toolkit(
            tools=[FunctionTool(d.func) for d in mode.tools()],
        )
        schemas = await toolkit.get_tool_schemas()

        assert {s["function"]["name"] for s in schemas} == PLAN_TOOLS

    @pytest.mark.asyncio
    async def test_create_plan_exposes_typed_subtasks(self) -> None:
        from agentscope.tool import FunctionTool, Toolkit

        mode = PlanMode()
        toolkit = Toolkit(
            tools=[FunctionTool(d.func) for d in mode.tools()],
        )
        schemas = await toolkit.get_tool_schemas()
        create = next(
            s for s in schemas if s["function"]["name"] == "create_plan"
        )
        params = create["function"]["parameters"]

        assert params["properties"]["subtasks"]["type"] == "array"
        assert "SubTask" in params["$defs"]
        assert set(params["$defs"]["SubTask"]["required"]) == {
            "name",
            "description",
            "expected_outcome",
        }

    @pytest.mark.asyncio
    async def test_tools_execute_through_the_toolkit(self) -> None:
        """End-to-end: the model-facing call path, not the raw method."""
        from agentscope.message import ToolCallBlock
        from agentscope.state import AgentState
        from agentscope.tool import FunctionTool, Toolkit

        mode = PlanMode()
        toolkit = Toolkit(
            tools=[FunctionTool(d.func) for d in mode.tools()],
        )
        state = AgentState()

        async def call(tool_name: str, **kwargs) -> str:
            block = ToolCallBlock(
                type="tool_call",
                id="call-1",
                name=tool_name,
                input=json.dumps(kwargs),
            )
            last = None
            async for chunk in toolkit.call_tool(block, state):
                last = chunk
            return _text(last)

        out = await call(
            "create_plan",
            name="ship it",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d0",
                    "expected_outcome": "e0",
                },
                {
                    "name": "s1",
                    "description": "d1",
                    "expected_outcome": "e1",
                },
            ],
        )
        assert "created successfully" in out
        assert len(mode.notebook().current_plan.subtasks) == 2

        mode.begin_user_turn(None)
        assert "in_progress" in await call(
            "update_subtask_state",
            subtask_idx=0,
            state="in_progress",
        )
        assert "done successfully" in await call(
            "finish_subtask",
            subtask_idx=0,
            subtask_outcome="concrete result",
        )
        assert "finished successfully" in await call(
            "finish_plan",
            state="done",
            outcome="all good",
        )
        assert mode.notebook().current_plan is None


class TestConfirmationGate:
    @pytest.mark.asyncio
    async def test_create_arms_the_confirmation_lock(self) -> None:
        mode = PlanMode()
        create = _tool_map(mode)["create_plan"].func

        await create(
            name="p",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )

        nb = mode.notebook()
        assert nb._plan_awaiting_user_confirm is True
        assert nb._plan_just_mutated is True
        assert nb._plan_tool_gate is False

    @pytest.mark.asyncio
    async def test_failed_revise_does_not_arm_the_lock(self) -> None:
        mode = PlanMode()
        tools = _tool_map(mode)
        await tools["create_plan"].func(
            name="p",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )
        mode.begin_user_turn(None)

        out = await tools["revise_current_plan"].func(
            subtask_idx=42,
            action="delete",
        )

        assert "Invalid subtask_idx" in _text(out)
        assert mode.notebook()._plan_awaiting_user_confirm is False

    @pytest.mark.asyncio
    async def test_begin_user_turn_clears_the_lock(self) -> None:
        mode = PlanMode()
        await _tool_map(mode)["create_plan"].func(
            name="p",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )
        mode.begin_user_turn(None)
        assert mode.notebook()._plan_awaiting_user_confirm is False


class TestSlashCommand:
    @pytest.mark.asyncio
    async def test_bare_plan_returns_usage_and_skips_agent(self) -> None:
        mode = PlanMode()
        msg = await mode._plan_handler(_ctx(), "")
        assert msg is not None
        assert "Usage: /plan" in _msg_text(msg)

    @pytest.mark.asyncio
    async def test_plan_with_text_arms_gate_and_rewrites_msg(self) -> None:
        from agentscope.message import Msg, TextBlock

        mode = PlanMode()
        user = Msg(
            name="user",
            content=[TextBlock(type="text", text="/plan build a thing")],
            role="user",
        )
        ctx = _ctx()
        ctx.input_msgs = [user]

        result = await mode._plan_handler(ctx, "build a thing")

        assert result is None  # agent must still run
        assert _msg_text(user) == "build a thing"
        assert mode.notebook(ctx)._plan_tool_gate is True

    @pytest.mark.asyncio
    async def test_bare_plan_shows_running_plan(self) -> None:
        mode = PlanMode()
        ctx = _ctx()
        nb = mode.notebook(ctx, create=True)
        await nb.create_plan(
            name="running plan",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )
        msg = await mode._plan_handler(ctx, "")
        assert "running plan" in _msg_text(msg)


class TestBroadcastWiring:
    @pytest.mark.asyncio
    async def test_mutations_reach_the_live_cache(self) -> None:
        mode = PlanMode()
        ctx = _ctx("sess-A")
        nb = mode.notebook(ctx, create=True)

        await nb.create_plan(
            name="broadcast me",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )

        found, payload = broadcast.get_live_plan("default", "sess-A")
        assert found is True
        assert payload["name"] == "broadcast me"

    @pytest.mark.asyncio
    async def test_finish_broadcasts_null(self) -> None:
        mode = PlanMode()
        ctx = _ctx("sess-A")
        nb = mode.notebook(ctx, create=True)
        await nb.create_plan(
            name="p",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )
        await nb.finish_plan("done", "ok")

        assert broadcast.get_live_plan("default", "sess-A") == (True, None)

    @pytest.mark.asyncio
    async def test_conversation_reset_drops_notebooks(self) -> None:
        mode = PlanMode()
        ctx = _ctx("sess-A")
        nb = mode.notebook(ctx, create=True)
        await nb.create_plan(
            name="p",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )

        await mode.on_conversation_reset(ctx)

        assert mode.notebook(ctx) is None
        assert broadcast.get_live_plan("default", "sess-A") == (True, None)

    @pytest.mark.asyncio
    async def test_command_handler_clear_awaits_plan_mode_reset(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from qwenpaw.agents.command_handler import CommandHandler

        mode = PlanMode()
        ctx = _ctx("sess-clear")
        nb = mode.notebook(ctx, create=True)
        await nb.create_plan(
            name="p",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )

        agent = MagicMock()
        agent.state = SimpleNamespace(
            context=[],
            summary="",
            session_id="sess-clear",
            middle_context={},
        )
        agent.memory_manager = None
        prompt_ctx = SimpleNamespace(
            session_id="sess-clear",
            workspace=SimpleNamespace(
                plugins=SimpleNamespace(modes=[mode]),
            ),
            agent=agent,
        )
        handler = CommandHandler(
            agent_name="QwenPaw",
            agent=agent,
            prompt_context=prompt_ctx,
        )

        with caplog.at_level(
            logging.WARNING,
            logger="qwenpaw.agents.command_handler",
        ):
            await handler.handle_command("/clear")

        reset_warnings = [
            r for r in caplog.records if "reset raised" in r.getMessage()
        ]
        assert not reset_warnings, (
            f"CommandHandler /clear raised while awaiting PlanMode reset: "
            f"{reset_warnings[0].exc_info[1]!r}"
            if reset_warnings and reset_warnings[0].exc_info
            else f"unexpected warning: {reset_warnings}"
        )
        assert mode.notebook(ctx) is None
        assert broadcast.get_live_plan("default", "sess-clear") == (True, None)

    @pytest.mark.asyncio
    async def test_sessions_are_isolated(self) -> None:
        mode = PlanMode()
        nb_a = mode.notebook(_ctx("A"), create=True)
        await nb_a.create_plan(
            name="plan-A",
            description="d",
            expected_outcome="e",
            subtasks=[
                {
                    "name": "s0",
                    "description": "d",
                    "expected_outcome": "e",
                },
            ],
        )

        assert mode.notebook(_ctx("B")) is None
        assert mode.notebook(_ctx("A")).current_plan.name == "plan-A"


class TestHintContributor:
    @pytest.mark.asyncio
    async def test_contributor_returns_hint_when_gated(self) -> None:
        from qwenpaw.plan.contributor import PlanPromptContributor

        mode = PlanMode()
        ctx = _ctx()
        await mode._plan_handler(ctx, "do the thing")

        text = PlanPromptContributor(owner=mode).contribute_sync(ctx)
        assert text and "create_plan" in text

    def test_contributor_silent_without_notebook(self) -> None:
        from qwenpaw.plan.contributor import PlanPromptContributor

        mode = PlanMode()
        assert PlanPromptContributor(owner=mode).contribute_sync(_ctx()) is None


class TestSessionKeyAgreement:
    """The tool path and the hint path must resolve the same notebook.

    Tools run without a ``HookContext``, so ``require_notebook()`` falls
    back to the ``current_session_id`` ContextVar that
    ``ContextVarsSetupHook`` publishes at ``PRE_DISPATCH``.  The hint
    contributor resolves from ``ctx.session_id`` instead.  If the two
    disagreed, ``create_plan`` would write into one notebook while the
    prompt rendered another — a silent split brain.
    """

    @pytest.mark.asyncio
    async def test_tool_and_ctx_resolve_the_same_notebook(self) -> None:
        from qwenpaw.app.agent_context import set_current_session_id

        mode = PlanMode()
        ctx = _ctx("sess-xyz")
        set_current_session_id("sess-xyz")
        try:
            # The tool path: no ctx available.
            nb_tool = mode.require_notebook()
            await nb_tool.create_plan(
                name="shared",
                description="d",
                expected_outcome="e",
                subtasks=[
                    {
                        "name": "s0",
                        "description": "d",
                        "expected_outcome": "e",
                    },
                ],
            )
            # The prompt path: resolves from ctx.
            nb_ctx = mode.notebook(ctx)
        finally:
            set_current_session_id("")

        assert nb_ctx is nb_tool
        assert nb_ctx.current_plan.name == "shared"

    @pytest.mark.asyncio
    async def test_blank_session_id_collapses_to_the_same_default(
        self,
    ) -> None:
        """An empty session id must not fork into two notebooks."""
        from qwenpaw.app.agent_context import set_current_session_id

        mode = PlanMode()
        set_current_session_id("")
        try:
            nb_tool = mode.require_notebook()
            nb_ctx = mode.notebook(_ctx(""))
        finally:
            set_current_session_id("")

        assert nb_ctx is nb_tool
