# -*- coding: utf-8 -*-
"""collect_unpersisted reads only the part of the chat log newer than the
session save.

The log only grows, by appends stamped with the time they were written, and
every turn rebuilds the agent, which reconciles the log again. Reading the
whole file each time made a long WhatsApp group (a 2.6 GB log) wait 16-27 s
before every first model call, with the event loop blocked for every session.
"""
import json
import os
from datetime import datetime, timezone

from agentscope.message import Msg, TextBlock

from qwenpaw.agents import chat_log


def _write_log(workspace, session_id, stamped_texts, tail_newline=True):
    path = chat_log.chat_log_path(workspace, session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "ts": ts,
                "marks": [],
                "msg": chat_log._serialise_msg(
                    Msg(
                        name="user",
                        role="user",
                        content=[TextBlock(type="text", text=text)],
                    ),
                ),
            },
            ensure_ascii=False,
        )
        for ts, text in stamped_texts
    ]
    body = "\n".join(lines) + ("\n" if tail_newline else "")
    path.write_text(body, encoding="utf-8")


def _session_saved_at(tmp_path, iso):
    session_json = tmp_path / "session.json"
    session_json.write_text("{}", encoding="utf-8")
    stamp = datetime.fromisoformat(iso).timestamp()
    os.utime(session_json, (stamp, stamp))
    return session_json


def _texts(msgs):
    return [m.content[0].text for m in msgs]


def _iso(second):
    return datetime(2026, 10, 16, 12, 0, second, tzinfo=timezone.utc).isoformat()


def test_parses_only_the_entries_after_the_session_save(tmp_path, monkeypatch):
    old = [(_iso(s), f"old {s}") for s in range(1, 6)]
    new = [(_iso(s), f"new {s}") for s in range(20, 22)]
    _write_log(tmp_path, "s1", old + new)
    session_json = _session_saved_at(tmp_path, _iso(10))

    decoded = []
    real_loads = json.loads

    def counting_loads(text, *args, **kwargs):
        decoded.append(text)
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(chat_log.json, "loads", counting_loads)
    lost = chat_log.collect_unpersisted(tmp_path, "s1", session_json, set())

    assert _texts(lost) == ["new 20", "new 21"]
    # The two new entries, plus the first older one that ends the scan.
    assert len(decoded) == 3


def test_reads_lines_longer_than_a_read_chunk_and_an_unterminated_tail(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(chat_log, "_TAIL_CHUNK_BYTES", 7)
    stamped = [
        (_iso(1), "old"),
        (_iso(20), "a much longer new entry " * 20),
        (_iso(21), "last"),
    ]
    _write_log(tmp_path, "s2", stamped, tail_newline=False)
    session_json = _session_saved_at(tmp_path, _iso(10))

    lost = chat_log.collect_unpersisted(tmp_path, "s2", session_json, set())

    assert _texts(lost) == [stamped[1][1], "last"]


def test_without_a_session_save_everything_is_read(tmp_path):
    _write_log(tmp_path, "s3", [(_iso(1), "one"), (_iso(2), "two")])

    lost = chat_log.collect_unpersisted(tmp_path, "s3", None, {"unused"})

    assert _texts(lost) == ["one", "two"]
