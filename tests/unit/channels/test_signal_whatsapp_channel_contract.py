# -*- coding: utf-8 -*-
"""Signal and WhatsApp must honour the same BaseChannel contract as the
rest of the channels.

Both are newer than the framework hooks they need, so they were missing
three overrides that nearly every other channel implements:

* ``health_check``           17/19 channels — the console health endpoint
                             reported a blanket "healthy" from the base
                             class even with the transport down.
* ``from_env``               17/19 channels — ``ChannelManager.from_env``
                             could not bring them up without an agent.json.
* ``to_handle_from_target``  needed for cron / proactive delivery: the
                             base default returns ``user_id``, which for a
                             group session addresses the *sender*, so a
                             scheduled group message lands in a DM instead.
"""

# pylint: disable=protected-access

import pytest

from qwenpaw.app.channels.signal.channel import SignalChannel
from qwenpaw.app.channels.whatsapp.channel import WhatsAppChannel


async def _noop_process(_request):
    if False:  # pragma: no cover - never yields; just a valid async gen
        yield None


def _signal(**overrides):
    kwargs = {"process": _noop_process, "enabled": True, "account": "+1555"}
    kwargs.update(overrides)
    return SignalChannel(**kwargs)


def _whatsapp(**overrides):
    kwargs = {"process": _noop_process, "enabled": True}
    kwargs.update(overrides)
    return WhatsAppChannel(**kwargs)


# ---------------------------------------------------------------------------
# to_handle_from_target — must mirror resolve_session_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "session_id,expected",
    [
        ("signal:group:Ab9==", "Ab9=="),
        ("signal:+85212345678", "+85212345678"),
    ],
)
def test_signal_target_recovers_send_handle(session_id, expected):
    assert (
        _signal().to_handle_from_target(user_id="UID", session_id=session_id)
        == expected
    )


@pytest.mark.parametrize(
    "session_id,expected",
    [
        ("whatsapp:group:1203@g.us", "1203@g.us"),
        ("whatsapp:8521@s.whatsapp.net", "8521@s.whatsapp.net"),
    ],
)
def test_whatsapp_target_recovers_send_handle(session_id, expected):
    assert (
        _whatsapp().to_handle_from_target(user_id="UID", session_id=session_id)
        == expected
    )


def test_group_target_is_not_the_sender():
    """The regression that motivated the override.

    Falling back to ``user_id`` for a group session sends a scheduled
    group message to whoever last spoke, as a DM.
    """
    sig = _signal().to_handle_from_target(
        user_id="+85299999999",
        session_id="signal:group:Ab9==",
    )
    wa = _whatsapp().to_handle_from_target(
        user_id="8529@s.whatsapp.net",
        session_id="whatsapp:group:1203@g.us",
    )
    assert sig == "Ab9==" and wa == "1203@g.us"


@pytest.mark.parametrize("channel", [_signal, _whatsapp])
def test_unprefixed_session_falls_back_to_user_id(channel):
    """A session id from another channel must not be mangled."""
    assert (
        channel().to_handle_from_target(user_id="UID", session_id="console:x")
        == "UID"
    )


# ---------------------------------------------------------------------------
# health_check — must reflect the transport, not just "loaded"
# ---------------------------------------------------------------------------


async def test_signal_health_reports_disabled():
    health = await _signal(enabled=False).health_check()
    assert health["status"] == "disabled"
    assert health["channel"] == "signal"


async def test_signal_health_unhealthy_without_account():
    health = await _signal(account="").health_check()
    assert health["status"] == "unhealthy"


async def test_signal_health_unhealthy_when_subprocess_down():
    """signal-cli not connected must not report healthy."""
    channel = _signal()
    health = await channel.health_check()
    assert health["status"] == "unhealthy"
    assert "not connected" in health["detail"]


async def test_signal_health_healthy_when_connected(monkeypatch):
    channel = _signal()
    monkeypatch.setattr(type(channel.client), "connected", property(lambda _: True))
    health = await channel.health_check()
    assert health["status"] == "healthy"


async def test_whatsapp_health_reports_disabled():
    health = await _whatsapp(enabled=False).health_check()
    assert health["status"] == "disabled"
    assert health["channel"] == "whatsapp"


async def test_whatsapp_health_unhealthy_without_client():
    health = await _whatsapp().health_check()
    assert health["status"] == "unhealthy"


async def test_whatsapp_health_trusts_socket_over_flag():
    """The zombie state: ``_connected`` stuck True but the socket is dead.

    Reporting healthy here is what made a forced logout look fine while
    every inbound message was silently dropped.
    """

    class _DeadClient:
        is_connected = False

    channel = _whatsapp()
    channel._client = _DeadClient()
    channel._connected = True
    health = await channel.health_check()
    assert health["status"] == "unhealthy"


async def test_whatsapp_health_healthy_when_socket_live():
    class _LiveClient:
        is_connected = True

    channel = _whatsapp()
    channel._client = _LiveClient()
    channel._connected = True
    health = await channel.health_check()
    assert health["status"] == "healthy"


# ---------------------------------------------------------------------------
# from_env
# ---------------------------------------------------------------------------


def test_signal_from_env(monkeypatch):
    monkeypatch.setenv("SIGNAL_CHANNEL_ENABLED", "1")
    monkeypatch.setenv("SIGNAL_ACCOUNT", "+85200000001")
    monkeypatch.setenv("SIGNAL_ALLOW_FROM", "+123, +456")
    monkeypatch.setenv("SIGNAL_REQUIRE_MENTION", "1")

    channel = SignalChannel.from_env(process=_noop_process)

    assert channel.enabled is True
    assert channel._account == "+85200000001"
    assert channel.allow_from == {"+123", "+456"}
    assert channel.require_mention is True


def test_whatsapp_from_env(monkeypatch):
    monkeypatch.setenv("WHATSAPP_CHANNEL_ENABLED", "1")
    monkeypatch.setenv("WHATSAPP_GROUPS", "1203@g.us, 1204@g.us")
    monkeypatch.setenv("WHATSAPP_ALLOW_FROM", "+789")

    channel = WhatsAppChannel.from_env(process=_noop_process)

    assert channel.enabled is True
    assert channel._groups == ["1203@g.us", "1204@g.us"]
    assert channel.allow_from == {"+789"}


@pytest.mark.parametrize(
    "cls,enabled_var",
    [
        (SignalChannel, "SIGNAL_CHANNEL_ENABLED"),
        (WhatsAppChannel, "WHATSAPP_CHANNEL_ENABLED"),
    ],
)
def test_from_env_defaults_to_disabled(cls, enabled_var, monkeypatch):
    """No env set must not silently enable a channel."""
    monkeypatch.delenv(enabled_var, raising=False)
    assert cls.from_env(process=_noop_process).enabled is False
