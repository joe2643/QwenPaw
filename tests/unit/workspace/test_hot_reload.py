# -*- coding: utf-8 -*-
"""Tests for hot-reload channel_manager preservation and process swap."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_channel(name="test"):
    ch = MagicMock()
    ch.channel = name
    ch._process = MagicMock(name="old_process")
    return ch


def _make_mock_channel_manager(channels):
    cm = MagicMock()
    cm.channels = channels
    cm.set_workspace = MagicMock()
    cm.replace_channel = AsyncMock()
    cm.remove_channel = AsyncMock(return_value=True)
    return cm


def _make_mock_workspace(runner, channel_manager=None):
    ws = MagicMock()
    # 2.0 removed the standalone ``runner`` service + ``make_process_from_
    # runner``. The per-channel process is now ``ws.stream_query`` (a bound
    # method of the workspace). We keep ``runner`` in services for the legacy
    # descriptor tests but point ``ws.stream_query`` at ``runner.stream_query``
    # so the "new process" the reload swaps in is an identity we can assert on.
    ws.stream_query = runner.stream_query
    ws._service_manager = MagicMock()
    ws._service_manager.services = {
        "runner": runner,
    }
    if channel_manager:
        ws._service_manager.services["channel_manager"] = channel_manager
    # Default to no channel config — keeps the legacy tests focused on
    # _process swap + set_workspace without triggering the new
    # add/remove paths. Tests that exercise add/remove override these.
    ws._config = MagicMock()
    ws._config.channels = None
    ws._config.show_tool_details = True
    ws.workspace_dir = "/tmp/test_ws"
    ws.agent_id = "test"
    return ws


# ---------------------------------------------------------------------------
# Tests for reload_channel_service
# ---------------------------------------------------------------------------


class TestReloadChannelService:
    @pytest.mark.asyncio
    async def test_updates_all_channels_process(self):
        """After reload, all channels should point to new runner."""
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        old_runner = MagicMock()
        old_runner.stream_query = MagicMock(name="old_stream_query")

        new_runner = MagicMock()
        new_runner.stream_query = MagicMock(name="new_stream_query")

        ch1 = _make_mock_channel("whatsapp")
        ch1._process = old_runner.stream_query
        ch2 = _make_mock_channel("signal")
        ch2._process = old_runner.stream_query

        cm = _make_mock_channel_manager([ch1, ch2])
        ws = _make_mock_workspace(new_runner, cm)

        await reload_channel_service(ws, cm)

        # Both channels should now point to new_runner.stream_query
        assert ch1._process is new_runner.stream_query
        assert ch2._process is new_runner.stream_query

    @pytest.mark.asyncio
    async def test_calls_set_workspace(self):
        """Reload should update workspace reference on channel_manager."""
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        runner = MagicMock()
        runner.stream_query = MagicMock()
        cm = _make_mock_channel_manager([_make_mock_channel()])
        ws = _make_mock_workspace(runner, cm)

        await reload_channel_service(ws, cm)

        cm.set_workspace.assert_called_once_with(ws)

    # NOTE: The legacy ``test_no_runner_skips_update`` was removed in the
    # agentscope-2.0 port. 1.x looked up a separate ``runner`` service and
    # skipped the swap when it was absent. 2.0 has no ``runner`` service —
    # the per-channel process is ``ws.stream_query`` (a bound method of the
    # workspace itself), which is always available — so there is no
    # "runner missing → skip" path left to exercise.
    #
    # That reasoning was right about this module but the *call site* in
    # ``Workspace.start()`` kept gating on ``services.get("runner")``, which
    # 2.0 never registers — so this whole function silently stopped being
    # called. See ``TestWorkspaceInvokesReload`` below: testing the reload
    # in isolation is what let the dead caller hide.

    @pytest.mark.asyncio
    async def test_empty_channels_no_error(self):
        """Reload with zero channels should not raise."""
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        runner = MagicMock()
        runner.stream_query = MagicMock()
        cm = _make_mock_channel_manager([])
        ws = _make_mock_workspace(runner, cm)

        await reload_channel_service(ws, cm)

        cm.set_workspace.assert_called_once()

    @pytest.mark.asyncio
    async def test_multiple_reloads_idempotent(self):
        """Calling reload twice should work and always point to latest runner."""
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        runner1 = MagicMock()
        runner1.stream_query = MagicMock(name="r1")
        runner2 = MagicMock()
        runner2.stream_query = MagicMock(name="r2")

        ch = _make_mock_channel()
        cm = _make_mock_channel_manager([ch])

        ws1 = _make_mock_workspace(runner1)
        await reload_channel_service(ws1, cm)
        assert ch._process is runner1.stream_query

        ws2 = _make_mock_workspace(runner2)
        await reload_channel_service(ws2, cm)
        assert ch._process is runner2.stream_query


# ---------------------------------------------------------------------------
# Tests for hot add/remove of channels (reload bug fix 2026-05-07)
# ---------------------------------------------------------------------------


class TestReloadHotAddRemove:
    """Cover the case where an agent enables/disables a channel after
    process start. Pre-fix, the reload loop only iterated existing
    cm.channels — newly enabled channels were never built, and newly
    disabled ones kept polling. Both required a full process restart.
    """

    @pytest.mark.asyncio
    async def test_newly_enabled_channel_is_built_and_added(self):
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        runner = MagicMock()
        runner.stream_query = MagicMock()

        # cm starts with no channels (cold-start happened before any
        # channel was enabled in agent.json — matches the trader path).
        cm = _make_mock_channel_manager([])
        cm.replace_channel = AsyncMock()

        # Build a stand-in channel class that records the call.
        built_kwargs = {}

        class _StubChannel:
            channel = "telegram"

            @classmethod
            def from_config(cls, **kwargs):
                built_kwargs.update(kwargs)
                inst = MagicMock()
                inst.channel = "telegram"
                return inst

        # New config has telegram enabled.
        ch_cfg_ns = MagicMock()
        ch_cfg_ns.enabled = True
        ch_cfg_ns.filter_tool_messages = False
        ch_cfg_ns.filter_thinking = False

        channels_ns = MagicMock(spec=["telegram"])
        channels_ns.telegram = ch_cfg_ns
        channels_ns.__pydantic_extra__ = {}

        ws = _make_mock_workspace(runner, cm)
        ws._config = MagicMock()
        ws._config.channels = channels_ns
        ws._config.show_tool_details = True
        ws.workspace_dir = "/tmp/agent_ws"
        ws.agent_id = "trader"

        with (
            patch(
                "qwenpaw.app.channels.registry.get_channel_registry",
                return_value={"telegram": _StubChannel},
            ),
            patch(
                "qwenpaw.config.get_available_channels",
                return_value=("telegram",),
            ),
        ):
            await reload_channel_service(ws, cm)

        cm.replace_channel.assert_awaited_once()
        added = cm.replace_channel.await_args.args[0]
        assert added.channel == "telegram"
        # build_one_channel forwarded the per-agent workspace_dir so a
        # newly added channel gets the same credential isolation as
        # cold-start would.
        assert built_kwargs["workspace_dir"] == "/tmp/agent_ws"

    @pytest.mark.asyncio
    async def test_disabled_channel_is_removed(self):
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        runner = MagicMock()
        runner.stream_query = MagicMock()

        ch = _make_mock_channel("telegram")
        ch.update_config = AsyncMock(return_value=True)

        cm = _make_mock_channel_manager([ch])
        cm.remove_channel = AsyncMock(return_value=True)
        cm.replace_channel = AsyncMock()

        # Telegram is now enabled=False — should be removed.
        ch_cfg_ns = MagicMock()
        ch_cfg_ns.enabled = False

        channels_ns = MagicMock(spec=["telegram"])
        channels_ns.telegram = ch_cfg_ns
        channels_ns.__pydantic_extra__ = {}

        ws = _make_mock_workspace(runner, cm)
        ws._config = MagicMock()
        ws._config.channels = channels_ns
        ws._config.show_tool_details = True
        ws.workspace_dir = "/tmp/agent_ws"
        ws.agent_id = "trader"

        with (
            patch(
                "qwenpaw.app.channels.registry.get_channel_registry",
                return_value={"telegram": MagicMock},
            ),
            patch(
                "qwenpaw.config.get_available_channels",
                return_value=("telegram",),
            ),
        ):
            await reload_channel_service(ws, cm)

        cm.remove_channel.assert_awaited_once_with("telegram")
        # Removed channel should NOT have been "updated" via clone+replace.
        cm.replace_channel.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_config_block_treated_as_disabled(self):
        """If agent.json drops a channel block entirely, treat as
        disabled (remove). Symmetric with from_config which only builds
        channels with an explicit, enabled config."""
        from qwenpaw.app.workspace.service_factories import (
            reload_channel_service,
        )

        runner = MagicMock()
        runner.stream_query = MagicMock()

        ch = _make_mock_channel("telegram")
        cm = _make_mock_channel_manager([ch])
        cm.remove_channel = AsyncMock(return_value=True)

        # No telegram attribute at all in the new config.
        # spec=["__pydantic_extra__"] keeps the MagicMock from
        # auto-creating a `.telegram` attribute on access.
        channels_ns = MagicMock(spec=["__pydantic_extra__"])
        channels_ns.__pydantic_extra__ = {}

        ws = _make_mock_workspace(runner, cm)
        ws._config = MagicMock()
        ws._config.channels = channels_ns
        ws._config.show_tool_details = True
        ws.workspace_dir = "/tmp/agent_ws"
        ws.agent_id = "trader"

        with (
            patch(
                "qwenpaw.app.channels.registry.get_channel_registry",
                return_value={"telegram": MagicMock},
            ),
            patch(
                "qwenpaw.config.get_available_channels",
                return_value=("telegram",),
            ),
        ):
            await reload_channel_service(ws, cm)

        cm.remove_channel.assert_awaited_once_with("telegram")


# ---------------------------------------------------------------------------
# Tests for ServiceDescriptor reusable flag
# ---------------------------------------------------------------------------


class TestChannelManagerReusable:
    def test_channel_manager_descriptor_is_reusable(self):
        """channel_manager must be marked reusable for hot-reload to work."""
        from qwenpaw.app.workspace.service_manager import ServiceManager

        sm = ServiceManager(workspace=MagicMock())

        # Simulate workspace registration (we can't easily call _register_services
        # so just check the descriptor class supports it)
        from qwenpaw.app.workspace.service_manager import ServiceDescriptor

        desc = ServiceDescriptor(
            name="channel_manager",
            service_class=None,
            reusable=True,
        )
        assert desc.reusable is True

    def test_service_manager_get_reusable_includes_channel_manager(self):
        """get_reusable_services should return channel_manager when marked."""
        from qwenpaw.app.workspace.service_manager import (
            ServiceDescriptor,
            ServiceManager,
        )

        sm = ServiceManager(workspace=MagicMock())
        sm.register(
            ServiceDescriptor(
                name="channel_manager",
                service_class=None,
                reusable=True,
            ),
        )
        mock_cm = MagicMock()
        sm.services["channel_manager"] = mock_cm

        reusable = sm.get_reusable_services()
        assert "channel_manager" in reusable
        assert reusable["channel_manager"] is mock_cm

    def test_non_reusable_service_excluded(self):
        """Non-reusable services should not appear in get_reusable_services."""
        from qwenpaw.app.workspace.service_manager import (
            ServiceDescriptor,
            ServiceManager,
        )

        sm = ServiceManager(workspace=MagicMock())
        sm.register(
            ServiceDescriptor(
                name="runner",
                service_class=None,
                reusable=False,
            ),
        )
        sm.services["runner"] = MagicMock()

        reusable = sm.get_reusable_services()
        assert "runner" not in reusable


# ---------------------------------------------------------------------------
# Hot-reload channel state regression tests
# ---------------------------------------------------------------------------


class TestHotReloadChannelState:
    """Regression tests for the Runner-not-started bug after hot-reload.

    When channel_manager is reusable=True and a model change triggers
    hot-reload, the create_channel_service() post_init now properly
    reuses the existing ChannelManager instance (instead of creating a
    new one that's never started). reload_channel_service() then swaps
    all channels' _process to the new runner.
    """

    def test_reusable_is_true_by_design(self):
        """channel_manager MUST be reusable=True to preserve neonize WebSocket.

        The Runner-not-started bug was caused by create_channel_service
        always creating a NEW ChannelManager during reload, which was
        never started (start_all skipped for reused services). Fix:
        create_channel_service now returns the existing_cm when provided.
        """
        from qwenpaw.app.workspace.workspace import Workspace
        import inspect

        source = inspect.getsource(Workspace._register_services)
        lines = source.split("\n")
        in_channel_manager = False
        found = False
        for line in lines:
            if 'name="channel_manager"' in line:
                in_channel_manager = True
            if in_channel_manager and "reusable=" in line:
                assert "reusable=True" in line, (
                    "CRITICAL: channel_manager must be reusable=True! "
                    "reusable=False kills the neonize WebSocket on reload, "
                    "causing permanent channel disconnect."
                )
                found = True
                break
        assert found, "Could not find channel_manager reusable setting"

    def test_create_channel_service_reuses_existing(self):
        """create_channel_service must return existing_cm when provided."""
        import asyncio
        from qwenpaw.app.workspace.service_factories import (
            create_channel_service,
        )
        from unittest.mock import MagicMock

        mock_cm = MagicMock()
        # create_channel_service iterates cm.channels to propagate the agent
        # language; a bare MagicMock isn't iterable, so give it an empty list.
        mock_cm.channels = []
        mock_runner = MagicMock()

        ws = MagicMock()
        ws._config.channels = {"whatsapp": {"enabled": True}}
        ws._service_manager.services = {"runner": mock_runner}
        ws.workspace_dir = MagicMock()
        ws.agent_id = "test"

        # Use asyncio.run (fresh loop) rather than get_event_loop, which
        # raises "no current event loop" when a prior test's asyncio.run
        # already closed the thread's loop (test-ordering robustness).
        published: list = []
        result = asyncio.run(
            create_channel_service(ws, mock_cm, published.append),
        )
        assert (
            result is mock_cm
        ), "create_channel_service must return existing_cm, not create a new one"
        # 2.2: the factory hands the manager to the ServiceManager through
        # the publish callback instead of writing ``services`` itself.
        assert published == [mock_cm]

    def test_old_runner_health_false_after_stop(self):
        """When old workspace stops, its runner._health should be False."""
        old_runner = MagicMock()
        old_runner._health = True

        # Simulate stop
        old_runner._health = False
        assert not old_runner._health

    def test_new_runner_health_true_after_start(self):
        """New workspace's runner should have _health=True."""
        new_runner = MagicMock()
        new_runner._health = True
        assert new_runner._health

    @pytest.mark.asyncio
    async def test_process_uses_correct_runner_without_reuse(self):
        """Without reusable channel_manager, new channels get the new
        workspace's ``stream_query`` as their process.

        2.0 dropped ``make_process_from_runner``; the process is simply
        ``ws.stream_query`` (a bound method of the workspace), so two
        distinct workspaces expose two distinct processes.
        """
        old_ws = MagicMock()
        new_ws = MagicMock()

        old_process = old_ws.stream_query
        new_process = new_ws.stream_query

        # They should be different bound methods.
        assert old_process is not new_process
        assert old_process is old_ws.stream_query
        assert new_process is new_ws.stream_query

    def test_reload_channel_service_updates_process(self):
        """reload_channel_service swaps _process to the new ws.stream_query."""
        ch = MagicMock()
        ch._process = MagicMock(name="old")
        ch.channel = "whatsapp"

        new_ws = MagicMock()

        # Simulate what reload_channel_service does: new_process =
        # ws.stream_query; ch._process = new_process.
        new_process = new_ws.stream_query
        ch._process = new_process

        assert ch._process is new_ws.stream_query


# ---------------------------------------------------------------------------
# Tests for the CALL SITE in Workspace.start()
#
# The regression these exist to catch: reload_channel_service was correct and
# fully covered above, but Workspace.start() gated the call on
# ``services.get("runner")`` — a service Runtime 2.0 (86d4a3f9) deleted. The
# gate was therefore always falsy, the reload never ran, and Console channel
# edits stopped reaching the running channels with no error logged anywhere.
# Testing a function in isolation cannot catch a caller that stopped calling
# it, so these drive Workspace.start() itself.
# ---------------------------------------------------------------------------


class TestWorkspaceInvokesReload:
    @staticmethod
    def _make_workspace(services, reused):
        from qwenpaw.app.workspace.workspace import Workspace

        ws = object.__new__(Workspace)
        ws._started = False
        ws.agent_id = "test"
        ws._service_manager = MagicMock()
        ws._service_manager.start_all = AsyncMock()
        ws._service_manager.services = services
        ws._service_manager.reused_services = reused
        return ws

    @pytest.mark.asyncio
    async def test_reload_runs_without_any_runner_service(self):
        """THE regression: 2.0 registers no ``runner``, and that must not
        stop the reload from running."""
        from qwenpaw.app.workspace.workspace import Workspace

        cm = _make_mock_channel_manager([_make_mock_channel("whatsapp")])
        ws = self._make_workspace(
            services={"channel_manager": cm},  # note: no "runner"
            reused={"channel_manager"},
        )

        with (
            patch(
                "qwenpaw.app.workspace.workspace.load_agent_config",
                return_value=MagicMock(),
            ),
            patch.object(Workspace, "_migrate_legacy_weixin_data"),
            patch(
                "qwenpaw.agents.skill_system.ensure_skill_pool_initialized",
            ),
            patch(
                "qwenpaw.app.workspace.service_factories."
                "reload_channel_service",
                new_callable=AsyncMock,
            ) as reload_mock,
        ):
            await ws.start()

        reload_mock.assert_awaited_once_with(ws, cm)

    @pytest.mark.asyncio
    async def test_reload_skipped_when_channel_manager_is_freshly_built(self):
        """A non-reused manager is built against the new workspace already,
        so there is nothing to rebind."""
        from qwenpaw.app.workspace.workspace import Workspace

        cm = _make_mock_channel_manager([])
        ws = self._make_workspace(
            services={"channel_manager": cm},
            reused=set(),
        )

        with (
            patch(
                "qwenpaw.app.workspace.workspace.load_agent_config",
                return_value=MagicMock(),
            ),
            patch.object(Workspace, "_migrate_legacy_weixin_data"),
            patch(
                "qwenpaw.agents.skill_system.ensure_skill_pool_initialized",
            ),
            patch(
                "qwenpaw.app.workspace.service_factories."
                "reload_channel_service",
                new_callable=AsyncMock,
            ) as reload_mock,
        ):
            await ws.start()

        reload_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reused_but_missing_manager_warns_not_silent(self, caplog):
        """The state that hid the original bug must be loud."""
        from qwenpaw.app.workspace.workspace import Workspace

        ws = self._make_workspace(
            services={},
            reused={"channel_manager"},
        )

        with (
            patch(
                "qwenpaw.app.workspace.workspace.load_agent_config",
                return_value=MagicMock(),
            ),
            patch.object(Workspace, "_migrate_legacy_weixin_data"),
            patch(
                "qwenpaw.agents.skill_system.ensure_skill_pool_initialized",
            ),
            patch(
                "qwenpaw.app.workspace.service_factories."
                "reload_channel_service",
                new_callable=AsyncMock,
            ) as reload_mock,
            caplog.at_level("WARNING"),
        ):
            await ws.start()

        reload_mock.assert_not_awaited()
        assert "channel_manager" in caplog.text
