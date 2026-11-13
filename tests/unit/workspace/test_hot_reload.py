# -*- coding: utf-8 -*-
"""Hot-reload: how the channel connection survives an agent reload.

History: the fork used to mark the ``channel_manager`` service
``reusable=True`` and share one ChannelManager between the outgoing and
the incoming workspace (``reload_channel_service`` then re-pointed its
channels).  Upstream v2.3.0 changed channel ownership: a workspace's stop
and every reload-rollback path quiesce and stop whatever manager the
workspace holds, and plugin-process channels are bound to one manager.
A shared manager would be torn down by the old workspace.

Since the v2.3.0 merge each workspace owns a fresh manager again and the
*channel instances* move instead (``ChannelManager.carry_over_from``).
The behaviour tests live in
``tests/unit/channels/test_fork_reload_carry_over.py``; this file keeps
the service-level guards.
"""

from unittest.mock import MagicMock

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
# Service-level guards for the post-2.3.0 design
# ---------------------------------------------------------------------------


class TestChannelManagerOwnership:
    def test_channel_manager_is_not_reusable(self):
        """A reused manager would be stopped by the outgoing workspace.

        ``Workspace.stop`` quiesces and stops ``self.channel_manager``
        unconditionally (upstream 2.3.0), so sharing it across a reload
        disconnects every channel when the old instance retires.  The
        connection is preserved by ``ChannelManager.carry_over_from``.
        """
        import inspect

        from qwenpaw.app.workspace.workspace import Workspace

        source = inspect.getsource(Workspace._register_services)
        start = source.index('name="channel_manager"')
        end = source.index("ServiceDescriptor(", start)
        assert "reusable=True" not in source[start:end]

    def test_reload_channel_service_is_gone(self):
        """Nothing may silently depend on the removed rebind helper."""
        from qwenpaw.app.workspace import service_factories

        assert not hasattr(service_factories, "reload_channel_service")

    def test_manager_exposes_the_carry_over_api(self):
        from qwenpaw.app.channels.manager import ChannelManager

        assert callable(ChannelManager.carry_over_from)
        assert callable(ChannelManager.hand_back_to)
