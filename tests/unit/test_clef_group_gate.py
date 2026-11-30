# -*- coding: utf-8 -*-
"""Unit and live-endpoint tests for Cloudflare Clef group-reply gate."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import qwenpaw.app.channels.clef_group_gate as clef_gate
from qwenpaw.app.channels.clef_group_gate import (
    evaluate_group_message_with_clef,
    record_clef_group_turn,
)


@pytest.fixture(autouse=True)
def _isolate_clef_state(monkeypatch, tmp_path):
    """Ensure tests do not leak rolling state or pick up host ~/.qwenpaw config."""
    monkeypatch.setenv(
        "QWENPAW_CLEF_LOCAL_CONFIG",
        str(tmp_path / "nonexistent.local.json"),
    )
    for var in (
        "QWENPAW_CLEF_OWNER_IDS",
        "QWENPAW_CLEF_PEER_BOTS",
        "QWENPAW_CLEF_BOT_NAME",
        "QWENPAW_CLEF_ASSISTANT_LABEL",
        "QWENPAW_CLEF_BOT_ALIASES",
        "QWENPAW_CLEF_OTHER_BOT_NAMES",
    ):
        monkeypatch.delenv(var, raising=False)
    clef_gate._ROLLING_GROUP_TURNS.clear()
    clef_gate._LAST_BOT_REPLY_META.clear()
    yield
    clef_gate._ROLLING_GROUP_TURNS.clear()
    clef_gate._LAST_BOT_REPLY_META.clear()


def test_clef_gate_disabled_and_short_ack_filters():
    dec_disabled = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363000000000001@g.us",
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
            group_id="120363000000000001@g.us",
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
            group_id="120363000000000001@g.us",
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
                group_id="120363000000000001@g.us",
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
                group_id="120363000000000001@g.us",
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
                group_id="120363000000000001@g.us",
                sender="+85200000002",
                body="BotA幫手睇下",
                enabled=True,
            )
        )
        assert dec.should_reply is False
        assert dec.reason == "error"


def test_clef_gate_peer_bot_bare_url_and_question_detection(monkeypatch):
    from qwenpaw.app.channels.clef_group_gate import _is_genuine_question

    monkeypatch.setenv("QWENPAW_CLEF_PEER_BOTS", "+819000000001")

    # Peer bot sender is short-circuited without hitting System One
    dec_peer = asyncio.run(
        evaluate_group_message_with_clef(
            channel="whatsapp",
            group_id="120363000000000001@g.us",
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
            group_id="120363000000000001@g.us",
            sender="+85200000002",
            body="https://www.amazon.co.jp/dp/B0HBVDGX6X?tag=foo&th=1",
            enabled=True,
        )
    )
    assert dec_url.should_reply is False
    assert dec_url.reaction is None
    assert dec_url.reason == "bare_url"

    assert _is_genuine_question("https://x.com/foo/status/1?a=b") is False
    assert (
        _is_genuine_question("無錯 只係睇名唔知邊度黎，個bridge好似冇咩用")
        is False
    )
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


def test_clef_gate_neutral_defaults_without_local_config():
    """Without local config or env vars, defaults are neutral and never crash."""
    assert clef_gate.OWNER_IDENTIFIERS == set()
    assert clef_gate.DEFAULT_PEER_BOT_IDENTIFIERS == set()
    assert clef_gate._is_owner_sender("+85200000001") is False
    assert clef_gate._is_peer_bot("+819000000001") is False

    captured = {}

    def fake_post(url, api_key, payload, timeout_s):
        captured["payload"] = payload
        return {
            "model": payload["model"],
            "answers": {"should_reply": {"type": "noul", "noul": 0.1}},
        }

    record_clef_group_turn(
        "whatsapp",
        "120363000000000001@g.us",
        "assistant",
        "Hello from assistant",
        role="assistant",
    )

    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=fake_post,
    ):
        dec = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363000000000001@g.us",
                sender="+85200000001",
                body="Alice asked a question about pytest",
                enabled=True,
            )
        )

    assert dec.should_reply is False
    state = captured["payload"]["state"]
    assert state["bot_name"] == "AI Assistant"
    assert state["bot_aliases"] == []
    assert state["other_bots_in_group"] == []
    assert state["session_signals"]["current_sender_is_owner"] is False
    assert state["session_signals"]["calls_bot_by_name"] is False
    assert state["session_signals"]["mentions_other_bot_or_host"] is False
    assert state["recent_messages"][0]["sender"] == "Assistant (assistant)"
    assert "[owner]" not in state["current_message"]["sender"]


def test_clef_gate_env_identity_config(monkeypatch):
    """Owner IDs, peer bots, bot aliases, and other bot names load from env vars."""
    monkeypatch.setenv(
        "QWENPAW_CLEF_OWNER_IDS",
        "+85200000001,10000000000001@lid",
    )
    monkeypatch.setenv("QWENPAW_CLEF_PEER_BOTS", "+819000000001,818000000002")
    monkeypatch.setenv("QWENPAW_CLEF_BOT_NAME", "NovaBot")
    monkeypatch.setenv("QWENPAW_CLEF_BOT_ALIASES", "Nova,NovaBot,CrabAI")
    monkeypatch.setenv("QWENPAW_CLEF_OTHER_BOT_NAMES", "PeerAlpha,PeerBeta")

    assert clef_gate._is_owner_sender("+85200000001") is True
    assert clef_gate._is_owner_sender("85200000001") is True
    assert clef_gate._is_owner_sender("10000000000001@lid") is True
    assert clef_gate._is_owner_sender("+85200000002") is False

    assert clef_gate._is_peer_bot("+819000000001") is True
    assert clef_gate._is_peer_bot("818000000002") is True
    assert clef_gate._is_peer_bot("+85200000002") is False

    captured = {}

    def fake_post(url, api_key, payload, timeout_s):
        captured["payload"] = payload
        return {
            "model": payload["model"],
            "answers": {"should_reply": {"type": "noul", "noul": 0.9}},
        }

    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=fake_post,
    ):
        dec = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363000000000001@g.us",
                sender="+85200000001",
                body="Nova check PeerAlpha status please",
                enabled=True,
            )
        )

    assert dec.should_reply is True
    state = captured["payload"]["state"]
    assert state["bot_name"] == "NovaBot"
    assert state["bot_aliases"] == ["Nova", "NovaBot", "CrabAI"]
    assert state["current_message"]["sender"] == "+85200000001 [owner]"
    assert state["session_signals"]["current_sender_is_owner"] is True
    assert state["session_signals"]["calls_bot_by_name"] is True
    assert state["session_signals"]["mentions_other_bot_or_host"] is True


def test_clef_gate_local_json_config_matches_legacy_behavior(
    monkeypatch,
    tmp_path,
):
    """Local JSON config reproduces full legacy owner/peer/persona/prompt behavior."""
    cfg_path = tmp_path / "clef_group_gate.local.json"
    cfg_data = {
        "owner_identifiers": [
            "+85200000001",
            "85200000001",
            "10000000000001@lid",
        ],
        "peer_bot_identifiers": ["819000000001", "818000000002"],
        "bot_name": "Alpha (TestBot / PersonaX)",
        "assistant_speaker_label": "Alpha (TestBot, assistant)",
        "bot_aliases": ["Alpha", "TestBot", "PersonaX"],
        "bot_call_pattern": r"alpha|testbot|personax",
        "other_bot_name_pattern": r"\bpeerone\b|peertwo|hostbox",
        "other_bots_in_group": [
            "PeerOne (+819000000001, host: hostbox)",
            "PeerTwo (+818000000002)",
        ],
        "reaction_emoji_criteria_overrides": {
            "🦀": "Signature TestBot crab mark: teasing the bot.",
        },
        "prompt_overrides": {
            "should_reply_instructions": "Custom reply instructions for Alpha.",
            "should_reply_true": "Custom true criteria for Alpha.",
            "should_reply_false": "Custom false criteria mentioning PeerOne/hostbox.",
            "should_react_true": "Custom react true criteria.",
        },
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    monkeypatch.setenv("QWENPAW_CLEF_LOCAL_CONFIG", str(cfg_path))

    # Peer bot short-circuit works from local JSON without calling System One
    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=AssertionError("peer_bot should short-circuit"),
    ):
        dec_peer = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363000000000001@g.us",
                sender="+818000000002",
                body="Peer bot message?",
                enabled=True,
            )
        )
    assert dec_peer.should_reply is False
    assert dec_peer.reason == "peer_bot"

    # Record both assistant and peer bot turns into rolling window
    record_clef_group_turn(
        "whatsapp",
        "120363000000000001@g.us",
        "assistant",
        "Previous assistant reply",
        role="assistant",
    )
    record_clef_group_turn(
        "whatsapp",
        "120363000000000001@g.us",
        "+819000000001",
        "Peer bot reply",
        role="user",
    )

    captured = {}

    def fake_post(url, api_key, payload, timeout_s):
        captured["payload"] = payload
        return {
            "model": payload["model"],
            "answers": {"should_reply": {"type": "noul", "noul": 0.92}},
        }

    with patch(
        "qwenpaw.app.channels.clef_group_gate._post_systemone_sync",
        side_effect=fake_post,
    ):
        dec = asyncio.run(
            evaluate_group_message_with_clef(
                channel="whatsapp",
                group_id="120363000000000001@g.us",
                sender="10000000000001@lid",
                body="Alpha check hostbox please",
                enabled=True,
            )
        )

    assert dec.should_reply is True
    state = captured["payload"]["state"]
    questions = captured["payload"]["questions"]
    assert state["bot_name"] == "Alpha (TestBot / PersonaX)"
    assert state["bot_aliases"] == ["Alpha", "TestBot", "PersonaX"]
    assert state["other_bots_in_group"] == [
        "PeerOne (+819000000001, host: hostbox)",
        "PeerTwo (+818000000002)",
    ]
    assert state["current_message"]["sender"] == "10000000000001@lid [owner]"
    assert state["recent_messages"][0]["sender"] == "Alpha (TestBot, assistant)"
    assert state["recent_messages"][1]["role"] == "other_bot"
    assert state["recent_messages"][1]["sender"] == "+819000000001 [other_bot]"
    assert state["session_signals"]["current_sender_is_owner"] is True
    assert state["session_signals"]["calls_bot_by_name"] is True
    assert state["session_signals"]["mentions_other_bot_or_host"] is True
    assert state["session_signals"]["last_turn_was_other_bot"] is True
    assert (
        questions["should_reply"]["instructions"]
        == "Custom reply instructions for Alpha."
    )
    assert (
        questions["should_reply"]["criteria"]["true"]
        == "Custom true criteria for Alpha."
    )
    assert (
        questions["should_reply"]["criteria"]["false"]
        == "Custom false criteria mentioning PeerOne/hostbox."
    )
    assert (
        questions["should_react"]["criteria"]["true"]
        == "Custom react true criteria."
    )
    assert (
        questions["reaction_emoji"]["criteria"]["🦀"]
        == "Signature TestBot crab mark: teasing the bot."
    )


def test_clef_gate_default_home_local_json_and_malformed_json_no_crash(
    monkeypatch,
    tmp_path,
):
    """Default ~/.qwenpaw/clef_group_gate.local.json is loaded and bad JSON never crashes."""
    monkeypatch.delenv("QWENPAW_CLEF_LOCAL_CONFIG", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    cfg_dir = tmp_path / ".qwenpaw"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "clef_group_gate.local.json"

    # Valid default home config
    cfg_file.write_text(
        json.dumps({"owner_identifiers": ["+85200000009"]}),
        encoding="utf-8",
    )
    assert clef_gate._is_owner_sender("+85200000009") is True

    # Malformed JSON falls back cleanly without crashing
    cfg_file.write_text("{not valid json", encoding="utf-8")
    assert clef_gate._is_owner_sender("+85200000009") is False


def test_clef_gate_example_json_schema_loads_cleanly(monkeypatch):
    """Shipped clef_group_gate.local.example.json is valid and loads cleanly."""
    example_path = (
        Path(clef_gate.__file__).resolve().parent
        / "clef_group_gate.local.example.json"
    )
    assert example_path.is_file()
    monkeypatch.setenv("QWENPAW_CLEF_LOCAL_CONFIG", str(example_path))
    assert clef_gate._is_owner_sender("+85200000001") is True
    assert clef_gate._is_peer_bot("+819000000001") is True
    assert clef_gate._bot_name() == "Assistant (ExampleBot)"
    assert clef_gate._assistant_speaker_label() == "ExampleBot (assistant)"

