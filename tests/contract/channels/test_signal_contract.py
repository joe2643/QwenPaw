# -*- coding: utf-8 -*-
"""
Signal Channel Contract Test

Ensures SignalChannel satisfies all BaseChannel contracts.
When BaseChannel changes, this test validates SignalChannel still complies.

The instance is disabled, so no ``signal-cli`` subprocess is spawned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from tests.contract.channels import ChannelContractTest

if TYPE_CHECKING:
    from qwenpaw.app.channels.base import BaseChannel


class TestSignalChannelContract(ChannelContractTest):
    """
    Contract tests for SignalChannel.

    This validates that SignalChannel properly implements all BaseChannel
    abstract methods and maintains interface compatibility.
    """

    def create_instance(self) -> "BaseChannel":
        """Provide a SignalChannel instance for contract testing."""
        from qwenpaw.app.channels.signal.channel import SignalChannel

        process = AsyncMock()

        return SignalChannel(
            process=process,
            enabled=False,
            account="+15550000000",
        )
