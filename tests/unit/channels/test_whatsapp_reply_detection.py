# -*- coding: utf-8 -*-
"""Reply-to-bot detection must survive an unresolved bot LID.

WhatsApp groups address participants by LID. When the bot's own LID
never resolved at connect (``lid=`` empty in the device row), the
JID-based reply match fails, so a reply to the bot is treated as
un-mentioned and ignored. Matching the reply's quoted stanza id against
the ids the bot actually sent is LID-independent and fixes this.
"""
from collections import deque
from types import SimpleNamespace


class _Ctx:
    """Minimal contextInfo stand-in."""

    def __init__(self, stanza_id="", participant=""):
        self.stanzaId = stanza_id
        self.participant = participant
        self.mentionedJID = []

    def HasField(self, name):  # noqa: N802 - mirrors protobuf API
        return name == "quotedMessage" and False


class _Msg:
    def __init__(self, ctx):
        self._ctx = ctx
        self.extendedTextMessage = SimpleNamespace(contextInfo=ctx)

    def HasField(self, name):  # noqa: N802
        return name == "extendedTextMessage"


def _make_channel():
    from qwenpaw.app.channels.whatsapp.channel import WhatsAppChannel

    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch._my_jid = SimpleNamespace(User="817000000001")
    ch._bot_phone = "817000000001"
    ch._bot_lid = ""  # never resolved — the failing condition
    ch._lid_cache = {}
    ch._sent_msg_ids = deque(maxlen=1000)
    # Disable the DB refresh side effect in the unit test.
    ch._refresh_bot_lid_sync = lambda: None
    return ch


def test_reply_to_bot_matched_by_sent_id_even_without_lid():
    ch = _make_channel()
    ch._sent_msg_ids.append("MSG_ABC")  # bot sent this
    msg = _Msg(_Ctx(stanza_id="MSG_ABC", participant="somebody@lid"))
    assert ch._is_bot_mentioned(msg, "多謝") is True


def test_reply_to_other_message_not_matched():
    ch = _make_channel()
    ch._sent_msg_ids.append("MSG_ABC")
    # reply quotes a message the bot did NOT send, and participant is
    # not the bot
    msg = _Msg(_Ctx(stanza_id="OTHER_MSG", participant="someone@lid"))
    assert ch._is_bot_mentioned(msg, "隨便講") is False


def test_reply_jid_fallback_still_works_when_lid_known():
    ch = _make_channel()
    ch._bot_lid = "100000000000003"
    msg = _Msg(
        _Ctx(stanza_id="X", participant="100000000000003:3@lid"),
    )
    assert ch._is_bot_mentioned(msg, "reply") is True


def test_remember_sent_id_from_response_object():
    ch = _make_channel()
    ch._remember_sent_id(SimpleNamespace(ID="MSG_NEW"))
    assert "MSG_NEW" in ch._sent_msg_ids


def test_remember_sent_id_ignores_missing_id():
    ch = _make_channel()
    ch._remember_sent_id(SimpleNamespace())
    ch._remember_sent_id(None)
    assert len(ch._sent_msg_ids) == 0
