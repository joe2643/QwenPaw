# -*- coding: utf-8 -*-
"""The chat log index gives the same messages as reading the whole log."""
import json
import os

from agentscope.message import Msg, TextBlock

from qwenpaw.agents import chat_log
from qwenpaw.agents import chat_log_index
from qwenpaw.agents.chat_log_index import ChatLogIndex, get_chat_log_index
from qwenpaw.constant import QWENPAW_CLIENT_MESSAGE_ID_KEY


def _text(text):
    return TextBlock(type="text", text=text)


def _msg(mid, role, *texts):
    return Msg(
        id=mid,
        name=role,
        role=role,
        content=[_text(text) for text in texts],
    ).to_dict()


def _append(workspace, *dicts, marks=None):
    chat_log.append_serialised(str(workspace), "s", list(dicts), marks=marks)


def _path(workspace):
    return chat_log.chat_log_path(str(workspace), "s")


def _full(workspace):
    return [
        entry["msg"]
        for entry in chat_log.merge_entries(
            chat_log.read_log(str(workspace), "s"),
        )
    ]


def _texts(data):
    return [block["text"] for block in data["content"]]


def test_index_matches_full_read_with_split_messages(tmp_path):
    reply = _msg("r1", "assistant", "a")
    _append(tmp_path, _msg("u1", "user", "hi"), reply)
    # A later line of the same message carries only its new block.
    more = _msg("r1", "assistant", "b")
    _append(tmp_path, _msg("u2", "user", "again"), more)

    index = get_chat_log_index(_path(tmp_path))

    assert index.keys() == ["u1", "r1", "u2"]
    read = index.read(index.keys())
    full = {data["id"]: data for data in _full(tmp_path)}
    assert {key: _texts(data) for key, data in read.items()} == {
        key: _texts(data) for key, data in full.items()
    }
    assert _texts(read["r1"]) == ["a", "b"]
    assert "u2" in index and "missing" not in index
    assert index.size("r1") > index.size("u1") > index.size("missing") == 0
    assert [index.is_user(key) for key in index.keys()] == [True, False, True]


def test_index_reads_only_what_was_appended(tmp_path):
    _append(tmp_path, _msg("u1", "user", "hi"))
    index = ChatLogIndex(_path(tmp_path))
    index.refresh()
    scanned = index._scanned
    assert scanned == os.path.getsize(_path(tmp_path))

    _append(tmp_path, _msg("r1", "assistant", "a"))
    seen = []
    original = index._index_line
    index._index_line = lambda raw, offset: (
        seen.append(offset),
        original(raw, offset),
    )[1]
    index.refresh()

    assert seen == [scanned]
    assert index.view().keys() == ["u1", "r1"]


def test_index_starts_over_when_the_file_is_replaced(tmp_path):
    _append(tmp_path, _msg("u1", "user", "hi"), _msg("r1", "assistant", "a"))
    index = get_chat_log_index(_path(tmp_path))
    assert index.keys() == ["u1", "r1"]

    replacement = tmp_path / "new.jsonl"
    replacement.write_text(
        json.dumps({"ts": "t", "marks": [], "msg": _msg("x1", "user", "x")})
        + "\n",
        encoding="utf-8",
    )
    os.replace(replacement, _path(tmp_path))

    assert get_chat_log_index(_path(tmp_path)).keys() == ["x1"]


def test_index_starts_over_when_the_file_is_rewritten_in_place(tmp_path):
    """Same inode, and already longer than before by the next read."""
    _append(tmp_path, _msg("u1", "user", "hi"), _msg("r1", "assistant", "a"))
    index = get_chat_log_index(_path(tmp_path))
    assert index.keys() == ["u1", "r1"]

    lines = [
        json.dumps({"ts": "t", "marks": [], "msg": _msg(mid, "user", "x" * 99)})
        for mid in ("n0", "n1", "n2")
    ]
    with _path(tmp_path).open("r+", encoding="utf-8") as f:
        f.truncate(0)
        f.write("\n".join(lines) + "\n")

    index = get_chat_log_index(_path(tmp_path))
    assert index.keys() == ["n0", "n1", "n2"]
    assert set(index.read(["n0", "n2"])) == {"n0", "n2"}


def test_a_deleted_log_is_forgotten(tmp_path):
    _append(tmp_path, _msg("u1", "user", "hi"))
    assert get_chat_log_index(_path(tmp_path)).keys() == ["u1"]
    os.remove(_path(tmp_path))
    assert get_chat_log_index(_path(tmp_path)) is None

    _append(tmp_path, _msg("x1", "user", "new"))
    assert get_chat_log_index(_path(tmp_path)).keys() == ["x1"]


def test_index_waits_for_a_line_still_being_written(tmp_path):
    _append(tmp_path, _msg("u1", "user", "hi"))
    line = json.dumps({"ts": "t", "marks": [], "msg": _msg("r1", "assistant", "a")})
    with _path(tmp_path).open("a", encoding="utf-8") as f:
        f.write(line[:20])

    index = get_chat_log_index(_path(tmp_path))
    assert index.keys() == ["u1"]

    with _path(tmp_path).open("a", encoding="utf-8") as f:
        f.write(line[20:] + "\n")
    assert get_chat_log_index(_path(tmp_path)).keys() == ["u1", "r1"]


def test_index_skips_hints_and_keeps_messages_without_id_apart(tmp_path):
    no_id = {"name": "user", "role": "user", "content": "plain"}
    _append(tmp_path, _msg("h1", "user", "nudge"), marks=["hint"])
    _append(tmp_path, dict(no_id), dict(no_id))
    with _path(tmp_path).open("a", encoding="utf-8") as f:
        f.write("not json\n\n")
    _append(tmp_path, _msg("u1", "user", "hi"))

    index = get_chat_log_index(_path(tmp_path))

    keys = index.keys()
    assert len(keys) == 3 and keys[2] == "u1"
    assert keys[0] != keys[1]
    assert len(index.read(keys)) == len(_full(tmp_path)) == 3


def test_no_index_without_messages(tmp_path):
    assert get_chat_log_index(_path(tmp_path)) is None
    _path(tmp_path).parent.mkdir(parents=True)
    _path(tmp_path).write_text("", encoding="utf-8")
    assert get_chat_log_index(_path(tmp_path)) is None


def test_a_view_is_not_disturbed_by_a_later_rewrite(tmp_path):
    """A request holds its view while another request's refresh finds the
    file rewritten and starts the index over."""
    _append(tmp_path, _msg("u1", "user", "hi"), _msg("r1", "assistant", "a"))
    view = get_chat_log_index(_path(tmp_path))

    with _path(tmp_path).open("r+", encoding="utf-8") as f:
        f.truncate(0)
    _append(tmp_path, _msg("n1", "user", "new"))
    assert get_chat_log_index(_path(tmp_path)).keys() == ["n1"]

    assert view.keys() == ["u1", "r1"]
    assert view.size("r1") > 0 and view.is_user("u1")
    # Its messages are gone from the file; reading them fails softly.
    assert "r1" not in view.read(["r1"])


def test_index_knows_the_client_ids_of_user_messages(tmp_path):
    sent = _msg("u1", "user", "hi")
    sent["metadata"] = {QWENPAW_CLIENT_MESSAGE_ID_KEY: "client-1"}
    _append(tmp_path, sent, _msg("r1", "assistant", "a"))

    view = get_chat_log_index(_path(tmp_path))

    assert view.has_client_message("client-1")
    assert not view.has_client_message("client-2")


def test_a_malformed_line_is_skipped_without_indexing_others_twice(tmp_path):
    """``marks`` that is not a list used to raise mid-scan: the lines before
    it were indexed, the position was not saved, and every retry indexed
    them again."""
    _append(tmp_path, _msg("u1", "user", "hi"))
    with _path(tmp_path).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": "t", "marks": 5, "msg": {"id": "bad"}}))
        f.write("\n")
    _append(tmp_path, _msg("r1", "assistant", "a"))

    for _ in range(3):
        view = get_chat_log_index(_path(tmp_path))

    assert view.keys() == ["u1", "r1"]
    assert view.size("u1") < 1000


def test_a_failed_scan_starts_over(tmp_path, monkeypatch):
    _append(tmp_path, _msg("u1", "user", "hi"), _msg("r1", "assistant", "a"))
    index = ChatLogIndex(_path(tmp_path))
    original = index._index_line
    calls = []

    def failing(raw, offset):
        calls.append(offset)
        if len(calls) == 2:
            raise MemoryError("out of memory")
        return original(raw, offset)

    index._index_line = failing
    index.refresh()
    assert index.view().keys() == []

    index.refresh()
    assert index.view().keys() == ["u1", "r1"]
    assert len(index._line_offset) == 2


def test_cache_is_bounded_by_messages_held(tmp_path, monkeypatch):
    """Many small chats must not push out the index of a long one."""
    monkeypatch.setattr(chat_log_index, "_MAX_CACHED_MESSAGES", 12)
    chat_log_index._indexes.clear()

    def log(name, count):
        chat_log.append_serialised(
            str(tmp_path),
            name,
            [_msg(f"{name}-{i}", "user", "x") for i in range(count)],
        )
        return chat_log.chat_log_path(str(tmp_path), name)

    long_chat = log("long", 8)
    get_chat_log_index(long_chat)
    for i in range(3):
        get_chat_log_index(log(f"small{i}", 1))
    assert str(long_chat) in chat_log_index._indexes

    get_chat_log_index(log("big", 6))
    assert str(long_chat) not in chat_log_index._indexes
    assert len(chat_log_index._indexes) >= 1
    chat_log_index._indexes.clear()
