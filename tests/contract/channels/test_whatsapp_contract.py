# -*- coding: utf-8 -*-
"""
WhatsApp Channel Contract Test

Ensures WhatsAppChannel satisfies all BaseChannel contracts.
When BaseChannel changes, this test validates WhatsAppChannel still complies.

Runs without the optional ``neonize`` dependency (declared under
``[project.optional-dependencies] whatsapp``): the channel module guards
that import behind ``NEONIZE_AVAILABLE`` and the instance below is
disabled, so nothing here reaches the WhatsApp runtime.  A module-scope
``pytest.importorskip`` is not allowed — the contract-coverage checker
treats a skippable contract module as missing coverage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from tests.contract.channels import ChannelContractTest

if TYPE_CHECKING:
    from qwenpaw.app.channels.base import BaseChannel


class TestWhatsAppChannelContract(ChannelContractTest):
    """
    Contract tests for WhatsAppChannel.

    This validates that WhatsAppChannel properly implements all BaseChannel
    abstract methods and maintains interface compatibility.
    """

    def create_instance(self) -> "BaseChannel":
        """Provide a WhatsAppChannel instance for contract testing."""
        from qwenpaw.app.channels.whatsapp.channel import WhatsAppChannel

        process = AsyncMock()

        return WhatsAppChannel(
            process=process,
            enabled=False,
            auth_dir="",
            send_read_receipts=False,
            text_chunk_limit=4096,
            self_chat_mode=False,
            ack_reaction_thinking="",
            ack_reaction_done="",
            ack_reaction_error="",
            show_tool_details=False,
            filter_tool_messages=True,
        )
