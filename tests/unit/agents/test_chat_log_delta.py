# -*- coding: utf-8 -*-
"""The chat log appends only the new or changed blocks of each message, and
its readers merge them back.

Re-appending a whole message whenever its block count changed, keyed by id
alone, rewrote every message of a same-id group (a reply resumed after a
mid-turn user message, a compaction-split boundary message) on every flush:
one WhatsApp group's log reached 2.6 GB, 97% of it repeated copies.
"""
import json
import os
import types
from copy import deepcopy
from datetime import datetime, timezone

from agentscope.message import (
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)

from qwenpaw.agents import chat_log
from qwenpaw.agents.react_agent import QwenPawAgent


def _call(cid):
    return ToolCallBlock(type="tool_call", id=cid, name="date", input="{}")


def _result(cid, text="ok"):
    return ToolResultBlock(
        type="tool_result",
        id=cid,
        name="date",
        output=[TextBlock(type="text", text=text)],
    )


def _text(text):
    return TextBlock(type="text", text=text)


def _reply(rid, *blocks):
    return Msg(id=rid, name="bot", role="assistant", content=list(blocks))


def _user(text):
    return Msg(name="user", role="user", content=[_text(text)])


class _Agent:
    """Just enough of QwenPawAgent to run its chat-log flush."""

    def __init__(self, workspace, context):
        self._request_context = {"session_id": "s", "user_id": ""}
        self._workspace_dir = str(workspace)
        self.state = types.SimpleNamespace(context=context)
        for name in (
            "_flush_context_to_log",
            "_mark_context_logged",
            "_log_tracker",
        ):
            setattr(
                self,
                name,
                types.MethodType(getattr(QwenPawAgent, name), self),
            )


def _lines(workspace):
    return chat_log.read_log(workspace, "s")


def _ui_texts(workspace):
    merged = chat_log.merge_entries(_lines(workspace))
    out = []
    for entry in merged:
        msg = entry["msg"]
        parts = []
        for block in msg["content"]:
            if block["type"] == "text":
                parts.append(block["text"])
            elif block["type"] == "tool_call":
                parts.append(f"call:{block['id']}:{block['state']}")
            elif block["type"] == "tool_result":
                parts.append(f"result:{block['id']}")
        out.append((msg["role"], parts))
    return out


def test_a_growing_reply_appends_only_its_new_blocks(tmp_path):
    reply = _reply("r1", _text("looking"))
    agent = _Agent(tmp_path, [_user("hi"), reply])
    agent._flush_context_to_log()

    reply.content.extend([_call("c1"), _result("c1")])
    agent._flush_context_to_log()
    agent._flush_context_to_log()

    lines = _lines(tmp_path)
    assert len(lines) == 3
    assert [b["type"] for b in lines[2]["msg"]["content"]] == [
        "tool_call",
        "tool_result",
    ]
    assert _ui_texts(tmp_path) == [
        ("user", ["hi"]),
        ("assistant", ["looking", "call:c1:pending", "result:c1"]),
    ]


def test_same_id_messages_do_not_rewrite_each_other(tmp_path):
    # A reply that resumed after a mid-turn user message: two context
    # messages share the reply id.
    first = _reply("r1", _text("part one"), _call("c1"), _result("c1"))
    second = _reply("r1", _text("part two"))
    agent = _Agent(tmp_path, [_user("go"), first, _user("also"), second])

    for _ in range(5):
        agent._flush_context_to_log()

    assert len(_lines(tmp_path)) == 4
    assert _ui_texts(tmp_path) == [
        ("user", ["go"]),
        ("assistant", ["part one", "call:c1:pending", "result:c1", "part two"]),
        ("user", ["also"]),
    ]


def test_context_trimming_never_removes_logged_blocks(tmp_path):
    reply = _reply("r1", _text("a"), _call("c1"), _result("c1"), _text("b"))
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()

    # Compaction keeps only the tail of the boundary message (a deep copy
    # with the same ids).
    tail = deepcopy(reply)
    tail.content = tail.content[3:]
    agent.state.context = [tail]
    agent._flush_context_to_log()

    assert len(_lines(tmp_path)) == 1
    assert _ui_texts(tmp_path) == [
        ("assistant", ["a", "call:c1:pending", "result:c1", "b"]),
    ]


def test_a_changed_block_is_rewritten_in_place(tmp_path):
    call = _call("c1")
    reply = _reply("r1", _text("a"), call)
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()

    call.state = "finished"
    reply.content.append(_result("c1"))
    agent._flush_context_to_log()

    last = _lines(tmp_path)[-1]["msg"]["content"]
    assert [b["type"] for b in last] == ["tool_call", "tool_result"]
    assert _ui_texts(tmp_path) == [
        ("assistant", ["a", "call:c1:finished", "result:c1"]),
    ]


def test_restored_context_is_not_rewritten(tmp_path):
    reply = _reply("r1", _text("old"))
    agent = _Agent(tmp_path, [_user("hi"), reply])
    agent._mark_context_logged()
    agent._flush_context_to_log()
    assert not chat_log.chat_log_path(tmp_path, "s").exists()

    reply.content.append(_text("new"))
    agent._flush_context_to_log()

    lines = _lines(tmp_path)
    assert len(lines) == 1
    assert [b["text"] for b in lines[0]["msg"]["content"]] == ["new"]


def test_a_restored_tool_call_that_finishes_is_rewritten(tmp_path):
    call = _call("c1")
    reply = _reply("r1", _text("asking"), call)
    agent = _Agent(tmp_path, [reply])
    agent._mark_context_logged()

    call.state = "finished"
    reply.content.append(_result("c1"))
    agent._flush_context_to_log()

    written = _lines(tmp_path)[0]["msg"]["content"]
    assert [b["type"] for b in written] == ["tool_call", "tool_result"]
    assert written[0]["state"] == "finished"


def test_a_call_finishing_in_the_first_part_of_a_resumed_reply(tmp_path):
    # The call sits in the first part; its result lands in the part after
    # the mid-turn user message, and the first part does not grow.
    call = _call("c1")
    first = _reply("r1", _text("part one"), call)
    second = _reply("r1", _text("part two"))
    agent = _Agent(tmp_path, [first, _user("also"), second])
    agent._flush_context_to_log()

    call.state = "finished"
    agent._flush_context_to_log()

    assert _ui_texts(tmp_path) == [
        ("assistant", ["part one", "call:c1:finished", "part two"]),
        ("user", ["also"]),
    ]


def test_blocks_without_ids_keep_their_positions(tmp_path):
    reply = types.SimpleNamespace(
        id="r1",
        name="bot",
        role="assistant",
        content=[{"type": "text", "text": "first"}],
    )
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()
    reply.content = reply.content + [{"type": "text", "text": "second"}]
    agent._flush_context_to_log()

    assert _ui_texts(tmp_path) == [("assistant", ["first", "second"])]


def test_old_whole_copies_of_same_id_messages_merge(tmp_path):
    # The previous writer alternated whole copies of two messages sharing
    # an id; the reader used to show only whichever came last.
    path = chat_log.chat_log_path(tmp_path, "s")
    path.parent.mkdir(parents=True)
    first = chat_log._serialise_msg(_reply("r1", _text("one"), _text("two")))
    second = chat_log._serialise_msg(_reply("r1", _text("three")))
    with path.open("w", encoding="utf-8") as f:
        for data in [first, second, first, second]:
            f.write(json.dumps({"ts": "t", "marks": [], "msg": data}) + "\n")

    assert _ui_texts(tmp_path) == [("assistant", ["one", "two", "three"])]


def test_recovery_merges_a_message_logged_in_parts(tmp_path):
    reply = _reply("r1", _text("before"))
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()
    session_json = tmp_path / "session.json"
    session_json.write_text("{}", encoding="utf-8")
    saved = datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp()
    os.utime(session_json, (saved, saved))

    reply.content.append(_text("after"))
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", session_json, set())
    assert len(lost) == 1
    assert [b.text for b in lost[0].content] == ["before", "after"]


def test_recovery_keeps_a_resumed_reply_in_conversation_order(tmp_path):
    # Killed after a reply resumed around a mid-turn user message: the
    # model must get back part one, the user message, then part two.
    first = _reply("r1", _text("part one"))
    agent = _Agent(tmp_path, [_user("go"), first])
    agent._flush_context_to_log()
    second = _reply("r1", _text("part two"))
    agent.state.context += [_user("also"), second]
    agent._flush_context_to_log()
    second.content.append(_text("more"))
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())

    assert [(m.role, [b.text for b in m.content]) for m in lost] == [
        ("user", ["go"]),
        ("assistant", ["part one"]),
        ("user", ["also"]),
        ("assistant", ["part two", "more"]),
    ]
    # The chat history still shows the reply as one message.
    assert _ui_texts(tmp_path) == [
        ("user", ["go"]),
        ("assistant", ["part one", "part two", "more"]),
        ("user", ["also"]),
    ]


def test_a_resumed_reply_keeps_its_part_after_the_first_is_trimmed(tmp_path):
    first = _reply("r1", _text("part one"))
    second = _reply("r1", _text("part two"))
    also = _user("also")
    agent = _Agent(tmp_path, [_user("go"), first, also, second])
    agent._flush_context_to_log()

    # Compaction drops the first part; the second keeps growing.
    agent.state.context = [also, second]
    second.content.append(_text("more"))
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [(m.role, [b.text for b in m.content]) for m in lost] == [
        ("user", ["go"]),
        ("assistant", ["part one"]),
        ("user", ["also"]),
        ("assistant", ["part two", "more"]),
    ]


def _bare_reply(rid, *texts):
    return types.SimpleNamespace(
        id=rid,
        name="bot",
        role="assistant",
        content=[{"type": "text", "text": t} for t in texts],
    )


def test_blocks_without_ids_stay_apart_across_same_id_parts(tmp_path):
    first, second = _bare_reply("r1", "one"), _bare_reply("r1", "two")
    agent = _Agent(tmp_path, [first, _user("also"), second])
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["one"],
        ["also"],
        ["two"],
    ]
    assert _ui_texts(tmp_path)[0] == ("assistant", ["one", "two"])


def test_an_in_place_edit_is_caught_without_growth(tmp_path):
    # Tool-input coercion replaces a logged call's input in place.
    call = _call("c1")
    reply = _reply("r1", _text("a"), call)
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()

    call.input = '{"x": 1}'
    agent._flush_context_to_log()

    merged = chat_log.merge_entries(_lines(tmp_path))
    assert merged[0]["msg"]["content"][1]["input"] == '{"x": 1}'


def test_bare_blocks_keep_their_part_after_the_first_is_trimmed(tmp_path):
    first, second = _bare_reply("r1", "one"), _bare_reply("r1", "two")
    also = _user("also")
    agent = _Agent(tmp_path, [first, also, second])
    agent._flush_context_to_log()

    agent.state.context = [also, second]
    second.content = second.content + [{"type": "text", "text": "more"}]
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["one"],
        ["also"],
        ["two", "more"],
    ]


def test_a_block_changing_back_is_logged_again(tmp_path):
    call = _call("c1")
    reply = _reply("r1", call)
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()
    for value in ['{"x": 1}', "{}"]:
        call.input = value
        agent._flush_context_to_log()

    merged = chat_log.merge_entries(_lines(tmp_path))
    assert merged[0]["msg"]["content"][0]["input"] == "{}"


def test_two_versions_of_one_block_do_not_take_turns(tmp_path):
    # A deep copy of a reply part whose call then finished in one copy.
    reply = _reply("r1", _call("c1"))
    copy = deepcopy(reply)
    copy.content[0].state = "finished"
    agent = _Agent(tmp_path, [reply, _user("x"), copy])
    for _ in range(4):
        agent._flush_context_to_log()

    lines = _lines(tmp_path)
    assert len(lines) == 3
    merged = chat_log.merge_entries(lines)
    assert merged[0]["msg"]["content"][0]["state"] == "finished"


def test_bare_parts_starting_alike_stay_apart(tmp_path):
    first = _bare_reply("r1", "same", "one")
    second = _bare_reply("r1", "same", "two")
    agent = _Agent(tmp_path, [first, _user("also"), second])
    agent._flush_context_to_log()
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["same", "one"],
        ["also"],
        ["same", "two"],
    ]


def test_a_plain_text_message_edited_in_place_stays_one_message(tmp_path):
    note = types.SimpleNamespace(
        id="u1",
        name="user",
        role="user",
        content="hello",
    )
    agent = _Agent(tmp_path, [note])
    agent._flush_context_to_log()
    note.content = "guidance\n\nhello"
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [m.get_text_content() for m in lost] == ["guidance\n\nhello"]


def test_a_later_part_sharing_a_block_keeps_its_own_part(tmp_path):
    shared = _text("shared")
    first = _reply("r1", shared)
    second = _reply("r1", deepcopy(shared), _text("two"))
    agent = _Agent(tmp_path, [first, _user("also"), second])
    agent._flush_context_to_log()
    second.content.append(_text("more"))
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["shared"],
        ["also"],
        ["shared", "two", "more"],
    ]


def test_a_full_copy_keeps_one_part_across_flushes(tmp_path):
    first = _reply("r1", _text("one"))
    agent = _Agent(tmp_path, [first, _user("also"), deepcopy(first)])
    agent._flush_context_to_log()
    copy = agent.state.context[2]
    copy.content.append(_text("a"))
    agent._flush_context_to_log()
    copy.content.append(_text("b"))
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["one"],
        ["also"],
        ["one", "a", "b"],
    ]


def test_old_lines_keep_a_resumed_reply_apart_in_recovery(tmp_path):
    # The previous writer: no part field, whole copies, a group's messages
    # in context order within one write.
    path = chat_log.chat_log_path(tmp_path, "s")
    path.parent.mkdir(parents=True)
    first = chat_log._serialise_msg(_reply("r1", _text("part one")))
    user = chat_log._serialise_msg(_user("also"))
    second = chat_log._serialise_msg(_reply("r1", _text("part two")))
    batches = [("t1", [first, user, second]), ("t2", [first, second])]
    with path.open("w", encoding="utf-8") as f:
        for ts, msgs in batches:
            for data in msgs:
                f.write(json.dumps({"ts": ts, "marks": [], "msg": data}) + "\n")

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["part one"],
        ["also"],
        ["part two"],
    ]


def test_trimming_bare_blocks_keeps_the_logged_history(tmp_path):
    reply = _bare_reply("r1", "a", "b", "c")
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()
    reply.content = reply.content[2:]
    agent._flush_context_to_log()

    assert len(_lines(tmp_path)) == 1
    assert _ui_texts(tmp_path) == [("assistant", ["a", "b", "c"])]


def test_bare_blocks_keep_their_place_beside_blocks_with_ids(tmp_path):
    reply = types.SimpleNamespace(
        id="r1",
        name="bot",
        role="assistant",
        content=[
            {"type": "text", "text": "looking"},
            {"type": "tool_call", "id": "c1", "state": "pending"},
        ],
    )
    agent = _Agent(tmp_path, [reply])
    agent._flush_context_to_log()
    reply.content = reply.content + [{"type": "text", "text": "done"}]
    agent._flush_context_to_log()

    assert _ui_texts(tmp_path) == [
        ("assistant", ["looking", "call:c1:pending", "done"]),
    ]


def test_a_copy_of_a_later_part_keeps_that_part(tmp_path):
    shared = _text("shared")
    first = _reply("r1", shared)
    second = _reply("r1", deepcopy(shared))
    also = _user("also")
    agent = _Agent(tmp_path, [first, also, second])
    agent._flush_context_to_log()

    # Compaction drops the first part and deep-copies the second.
    copy = deepcopy(second)
    agent.state.context = [also, copy]
    copy.content.append(_text("more"))
    agent._flush_context_to_log()

    lost = chat_log.collect_unpersisted(tmp_path, "s", None, set())
    assert [[b.text for b in m.content] for m in lost] == [
        ["shared"],
        ["also"],
        ["shared", "more"],
    ]


def test_ui_history_reads_merged_messages(tmp_path):
    from qwenpaw.agents.chat_log_index import get_chat_log_index
    from qwenpaw.app.chats.history_page import read_whole_history

    reply = _reply("r1", _text("a"))
    agent = _Agent(tmp_path, [_user("hi"), reply])
    agent._flush_context_to_log()
    reply.content.append(_text("b"))
    agent._flush_context_to_log()

    messages = read_whole_history(
        get_chat_log_index(chat_log.chat_log_path(str(tmp_path), "s")),
        [],
    )
    assert len(messages) == 2
