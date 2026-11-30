# -*- coding: utf-8 -*-
"""Signal sticker tools must be registered and channel-gated (Runtime 2.0)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qwenpaw.agents.tools import signal_sticker as st
from qwenpaw.app.workspace.local_workspace import _channel_allows
from qwenpaw.runtime.tool_registry import get_builtin_tool_funcs

SIGNAL_TOOLS = (
    "signal_prepare_sticker_webp",
    "signal_list_sticker_packs",
    "signal_preview_sticker",
    "signal_install_sticker_pack",
    "signal_create_sticker_pack",
    "signal_add_stickers_to_pack",
    "signal_send_sticker",
)


@pytest.mark.parametrize("name", SIGNAL_TOOLS)
def test_signal_tool_has_descriptor_and_is_collected(name: str) -> None:
    fn = getattr(st, name)
    desc = getattr(fn, "_tool_descriptor", None)
    assert desc is not None, f"{name} lost its @tool_descriptor"
    assert desc.name == name
    assert desc.enabled_by_default is False
    assert desc.governance.tool_type
    assert desc.metadata.get("requires_channels") == ("signal", "console")
    assert fn in get_builtin_tool_funcs()


def _cfg(allow_cross: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        running=SimpleNamespace(allow_cross_channel_signal_tools=allow_cross),
    )


def test_channel_gate_allows_signal_and_console() -> None:
    desc = st.signal_send_sticker._tool_descriptor
    assert _channel_allows(desc, _cfg(), {"channel": "signal"})
    assert _channel_allows(desc, _cfg(), {"channel": "console"})
    assert _channel_allows(desc, _cfg(), {"channel": ""})


def test_channel_gate_hides_on_other_channels_unless_opted_in() -> None:
    desc = st.signal_send_sticker._tool_descriptor
    assert not _channel_allows(desc, _cfg(), {"channel": "whatsapp"})
    assert _channel_allows(desc, _cfg(True), {"channel": "whatsapp"})


def test_channel_gate_ignores_untagged_tools_and_missing_context() -> None:
    plain = SimpleNamespace(metadata={})
    assert _channel_allows(plain, _cfg(), {"channel": "whatsapp"})
    desc = st.signal_send_sticker._tool_descriptor
    assert _channel_allows(desc, _cfg(), None)
