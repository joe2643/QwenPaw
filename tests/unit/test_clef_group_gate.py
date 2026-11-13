# -*- coding: utf-8 -*-
"""Unit and live-endpoint tests for Cloudflare Clef group-reply gate."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

from qwenpaw.app.channels.clef_group_gate import (
    evaluate_group_message_with_clef,
)


def test_clef_gate_disabled_and_short_ack_filters():
    dec_disabled = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363@g.us",
            sender="+85200000002",
            body="BotA 幫手睇下",
            enabled=False,
        )
    )
    assert dec_disabled.should_reply is False
    assert dec_disabled.reason == "disabled"

    dec_empty = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363@g.us",
            sender="+85200000002",
            body="   ",
            enabled=True,
        )
    )
    assert dec_empty.should_reply is False
    assert dec_empty.reason == "empty_body"

    dec_ack = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363@g.us",
            sender="+85200000002",
            body="ok",
            enabled=True,
        )
    )
    assert dec_ack.should_reply is False
    assert dec_ack.reason == "short_ack"


def test_clef_gate_threshold_decision():
    def fake_post(url, api_key, payload, timeout_s):
        assert payload["model"] == "clef-flash"
        assert "should_reply" in payload["questions"]
        text = payload["state"]["current_message"]["text"]
        noul = 0.89 if "docker" in text else 0.12
        return {
            "model": "clef-flash",
            "answers": {"should_reply": {"type": "noul", "noul": noul}},
        }

    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=fake_post,
    ):
        yes = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363@g.us",
                sender="+85200000002",
                body="點解 docker container 出唔到網？",
                recent_history=[{"sender": "Bob", "body": "早晨"}],
                enabled=True,
                threshold=0.65,
            )
        )
        assert yes.should_reply is True
        assert abs(yes.score - 0.89) < 1e-6

        no = asyncio.run(
            evaluate_group_message_with_clef(
                channel="signal",
                group_id="grp1",
                sender="uuid:123",
                body="今晚去邊度食飯？",
                enabled=True,
                threshold=0.65,
            )
        )
        assert no.should_reply is False
        assert abs(no.score - 0.12) < 1e-6


def test_clef_gate_auto_reaction():
    def fake_post(url, api_key, payload, timeout_s):
        assert "should_react" in payload["questions"]
        assert "reaction_emoji" in payload["questions"]
        criteria = payload["questions"]["reaction_emoji"]["criteria"]
        assert len(criteria) >= 30
        assert "🫠" in criteria and "💸" in criteria and "🫡" in criteria
        return {
            "model": "clef-flash",
            "answers": {
                "should_reply": {"type": "noul", "noul": 0.15},
                "should_react": {"type": "noul", "noul": 0.85},
                "reaction_emoji": {
                    "type": "choice",
                    "choice": "🫠",
                    "confidence": 0.68,
                    "probabilities": {"🫠": 0.68, "💀": 0.12},
                },
            },
        }

    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=fake_post,
    ):
        dec = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363@g.us",
                sender="+85200000002",
                body="個合約11月尾完，但現在連環境都未開到",
                enabled=True,
            )
        )
        assert dec.should_reply is False
        assert dec.reaction == "🫠"
        assert abs(dec.react_score - 0.85) < 1e-6



def test_clef_gate_graceful_error_fallback():
    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=RuntimeError("connection refused"),
    ):
        dec = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363@g.us",
                sender="+85200000002",
                body="BotA幫手睇下",
                enabled=True,
            )
        )
        assert dec.should_reply is False
        assert dec.reason == "error"


def test_clef_gate_peer_bot_bare_url_and_question_detection():
    from qwenpaw.app.channels.clef_group_gate import _is_genuine_question

    # Peer bot sender is short-circuited without hitting System One
    dec_peer = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363@g.us",
            sender="+819000000001",
            body="你想試 i2i 定 text2img？",
            enabled=True,
        )
    )
    assert dec_peer.should_reply is False
    assert dec_peer.reaction is None
    assert dec_peer.reason == "peer_bot"

    # Bare URL with query string '?' is skipped without misclassifying as question
    dec_url = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363@g.us",
            sender="+85200000002",
            body="https://www.amazon.co.jp/dp/B0HBVDGX6X?tag=foo&th=1",
            enabled=True,
        )
    )
    assert dec_url.should_reply is False
    assert dec_url.reaction is None
    assert dec_url.reason == "bare_url"

    assert _is_genuine_question("https://x.com/foo/status/1?a=b") is False
    assert _is_genuine_question("無錯 只係睇名唔知邊度黎，個bridge好似冇咩用") is False
    assert _is_genuine_question("今日TOHO大井町有冇ゴジラDolby場？") is True


def test_clef_gate_gemini_fallback_and_back_to_back_reactions():
    calls = []

    def fake_post(url, api_key, payload, timeout_s):
        calls.append(payload["model"])
        if payload["model"] == "gemini-decision-1" and len(calls) == 1:
            raise RuntimeError("429 quota exceeded")
        return {
            "model": payload["model"],
            "answers": {
                "should_reply": {"type": "noul", "noul": 0.08},
                "should_react": {"type": "noul", "noul": 0.88},
                "reaction_emoji": {
                    "type": "choice",
                    "choice": "😂",
                    "confidence": 0.75,
                    "probabilities": {"😂": 0.75},
                },
            },
        }

    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=fake_post,
    ):
        # 1st call: gemini-decision-1 fails -> automatically falls back to clef-flash and reacts
        d1 = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="react-grp@g.us",
                sender="+85200000002",
                body="笑死我喇",
                model="gemini-decision-1",
            )
        )
        assert d1.model == "clef-flash"
        assert d1.reaction == "😂"

        # 2nd call right away in same group: no cooldown, still allowed to react
        d2 = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="react-grp@g.us",
                sender="+85200000002",
                body="仲有呢句都好好笑",
                model="clef-flash",
            )
        )
        assert d2.should_reply is False
        assert d2.reaction == "😂"

