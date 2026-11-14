# -*- coding: utf-8 -*-
"""A chat's history read a page at a time equals the whole history."""
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agentscope.message import Msg, TextBlock
from fastapi import HTTPException

from qwenpaw.agents import chat_log
from qwenpaw.agents.chat_log_index import get_chat_log_index
from qwenpaw.app.chats import history_page
from qwenpaw.app.chats.api import get_chat, get_chat_status
from qwenpaw.app.chats.history_page import (
    build_history_page,
    known_client_message_ids,
    read_whole_history,
)
from qwenpaw.app.chats.models import ChatSpec
from qwenpaw.app.chats.utils import agentscope_msg_to_message
from qwenpaw.app.chats.utils import _is_scroll_memory_placeholder
from qwenpaw.constant import (
    QWENPAW_CLIENT_MESSAGE_ID_KEY,
    QWENPAW_MESSAGE_TAG_KEY,
    SCROLL_MEMORY_MESSAGE_TAG,
    SYNTHETIC_USER_MESSAGE_TAGS,
)
from qwenpaw.utils.tool_call_extra import TOOL_CALL_EXTRAS_METADATA_KEY


def _msg(mid, role, *texts, **kwargs):
    return Msg(
        id=mid,
        name=role,
        role=role,
        content=[TextBlock(type="text", text=text) for text in texts],
        **kwargs,
    )


def _placeholder(mid="ph"):
    return _msg(
        mid,
        "user",
        "[context compressed]",
        metadata={QWENPAW_MESSAGE_TAG_KEY: SCROLL_MEMORY_MESSAGE_TAG},
    )


def _log(workspace, msgs, parts=None):
    chat_log.append_serialised(
        str(workspace),
        "s",
        [msg.to_dict() for msg in msgs],
        parts=parts,
    )


def _index(workspace):
    return get_chat_log_index(chat_log.chat_log_path(str(workspace), "s"))


def _turns(count, replies=1):
    """``count`` turns: a user message, then ``replies`` assistant ones."""
    msgs = []
    for turn in range(count):
        msgs.append(_msg(f"u{turn}", "user", f"question {turn}"))
        for reply in range(replies):
            msgs.append(_msg(f"r{turn}.{reply}", "assistant", f"a {turn}"))
    return msgs


def _walk(index, session, limit):
    """Every page from the newest back to the oldest."""
    pages = [build_history_page(index, session, limit)]
    while pages[-1].has_more:
        pages.append(
            build_history_page(
                index,
                session,
                limit,
                before=pages[-1].oldest_cursor,
            ),
        )
        assert pages[-1].msgs, "an empty page said there is more"
    return pages


def _ids(msgs):
    return [msg.id for msg in msgs]


def _reference_history(workspace, session):
    """The history as the endpoint built it before paging: parse the whole
    log, then splice the session context in by message id."""
    log = [
        Msg.from_dict(entry["msg"])
        for entry in chat_log.merge_entries(
            chat_log.read_log(str(workspace), "s"),
        )
    ]
    session_ids = {
        msg.id for msg in session if not _is_scroll_memory_placeholder(msg)
    }
    anchors = [i for i, msg in enumerate(log) if msg.id in session_ids]
    if not anchors:
        return log
    held = {msg.id for msg in session}
    unsaved = [msg for msg in log[anchors[-1] + 1 :] if msg.id not in held]
    return [*log[: anchors[0]], *session, *unsaved]


def test_pages_join_into_the_whole_log(tmp_path):
    msgs = _turns(25, replies=2)
    _log(tmp_path, msgs)

    pages = _walk(_index(tmp_path), [], limit=7)

    assert len(pages) > 3
    joined = [msg for page in reversed(pages) for msg in page.msgs]
    assert _ids(joined) == _ids(msgs)
    assert all(page.msgs[0].role == "user" for page in pages)
    assert [page.has_more for page in pages] == [True] * (len(pages) - 1) + [
        False,
    ]


@pytest.mark.parametrize("seed", range(8))
def test_pages_match_the_full_merge_with_a_session(tmp_path, seed):
    """Random logs and session windows: same messages, same order."""
    rng = random.Random(seed)
    msgs = _turns(rng.randint(5, 40), replies=rng.randint(1, 3))
    # Written over several flushes, some messages growing in a later line.
    for start in range(0, len(msgs), 5):
        _log(tmp_path, msgs[start : start + 5])
    grown = rng.sample(msgs, k=min(4, len(msgs)))
    _log(tmp_path, [_msg(msg.id, msg.role, "more") for msg in grown])
    # The session holds a window of the log, behind a compaction
    # placeholder, plus one message that never reached the log.
    first = rng.randrange(0, len(msgs))
    last = rng.randrange(first, len(msgs))
    session = [
        _placeholder(),
        *msgs[first : last + 1],
        _msg("only-in-session", "assistant", "x"),
    ]
    full = _reference_history(tmp_path, session)
    whole = read_whole_history(_index(tmp_path), session)
    assert _ids(whole) == _ids(full)

    pages = _walk(_index(tmp_path), session, limit=rng.randint(1, 9))

    joined = [msg for page in reversed(pages) for msg in page.msgs]
    assert _ids(joined) == _ids(full)
    assert [msg.get_text_content() for msg in joined] == [
        msg.get_text_content() for msg in full
    ]
    cursors = [page.oldest_cursor for page in pages if page.has_more]
    assert "ph" not in cursors and None not in cursors


def test_a_reply_resumed_after_a_user_message_stays_on_one_page(tmp_path):
    """Both parts share an id; a page cut between them would show the
    reply twice."""
    session = [
        *_turns(3),
        _msg("u-a", "user", "start"),
        _msg("reply", "assistant", "part one"),
        _msg("u-b", "user", "one more thing"),
        _msg("reply", "assistant", "part two"),
    ]

    page = build_history_page(None, session, limit=2)

    assert _ids(page.msgs) == ["u-a", "reply", "u-b", "reply"]
    older = build_history_page(None, session, 2, before=page.oldest_cursor)
    assert _ids(older.msgs) == ["u2", "r2.0"]


def test_unknown_cursors(tmp_path):
    _log(tmp_path, _turns(10))
    index = _index(tmp_path)

    # Not the same as the beginning of the history, where the cursor exists.
    nothing = build_history_page(index, [], limit=4, before="gone")
    assert nothing.msgs == [] and nothing.cursor_found is False
    oldest = build_history_page(index, [], limit=4, before="u0")
    assert oldest.msgs == [] and oldest.cursor_found is True
    assert oldest.has_more is False


def test_byte_budget_ends_a_page_early(tmp_path, monkeypatch):
    _log(tmp_path, _turns(10))
    monkeypatch.setattr(history_page, "PAGE_BYTE_BUDGET", 1)

    page = build_history_page(_index(tmp_path), [], limit=100)

    # One message fits the budget; a turn cannot be split, so the page is
    # that message's whole turn.
    assert _ids(page.msgs) == ["u9", "r9.0"]
    assert page.has_more is True


def test_a_page_over_budget_starts_at_a_later_turn(tmp_path, monkeypatch):
    """Going back to the start of a big turn would break the budget; the
    page begins at the next turn instead."""
    msgs = [
        _msg("ask", "user", "q"),
        *(_msg(f"big{i}", "assistant", "x" * 20000) for i in range(6)),
        *_turns(3),
    ]
    _log(tmp_path, msgs)
    monkeypatch.setattr(history_page, "PAGE_BYTE_BUDGET", 12000)

    pages = _walk(_index(tmp_path), [], limit=8)

    assert _ids(pages[0].msgs) == ["u0", "r0.0", "u1", "r1.0", "u2", "r2.0"]
    # The big turn is one page: it is served whole.
    assert _ids(pages[1].msgs) == ["ask", *(f"big{i}" for i in range(6))]


def test_a_very_long_turn_is_one_page_starting_at_its_user_message(tmp_path):
    """However long the turn, the page starts at the user message: the
    console builds one request card and one response card per turn."""
    msgs = [
        *_turns(2),
        _msg("ask", "user", "do a lot"),
        *(_msg(f"step{i}", "assistant", "s") for i in range(600)),
    ]
    _log(tmp_path, msgs)
    index = _index(tmp_path)
    reads = []
    original = index.read

    def counting_read(keys, strict=False):
        keys = list(keys)
        reads.append(keys)
        return original(keys, strict=strict)

    index.read = counting_read

    page = build_history_page(index, [], limit=30)

    assert page.msgs[0].id == "ask" and len(page.msgs) == 601
    # Finding the turn start reads the few user messages before it, not
    # every message on the way.
    assert sum(len(keys) for keys in reads) <= 601 + 5
    assert len(reads) <= 4


def test_unstable_ids_get_one_whole_page():
    session = _turns(50)

    page = build_history_page(None, session, limit=4, stable_ids=False)

    assert len(page.msgs) == 100
    assert page.has_more is False and page.oldest_cursor is None


def test_served_history_drops_tool_call_extras():
    msg = _msg(
        "r",
        "assistant",
        "a",
        "b",
        metadata={TOOL_CALL_EXTRAS_METADATA_KEY: {"sig": "x" * 100}, "k": 1},
    )

    served = agentscope_msg_to_message([msg], drop_tool_call_extras=True)
    live = agentscope_msg_to_message([msg], truncate_oversized_outputs=True)

    assert served[0].metadata["metadata"] == {"k": 1}
    assert TOOL_CALL_EXTRAS_METADATA_KEY in live[0].metadata["metadata"]


def _endpoint_args(tmp_path):
    spec = ChatSpec(
        id="c1",
        session_id="s",
        user_id="",
        channel="console",
        name="chat",
    )
    mgr = SimpleNamespace(get_chat=AsyncMock(return_value=spec))
    session = SimpleNamespace(
        get_session_state_dict=AsyncMock(return_value={}),
    )
    return {
        "chat_id": "c1",
        "include_app_owned": True,
        "mgr": mgr,
        "session": session,
        "workspace": SimpleNamespace(
            workspace_dir=str(tmp_path),
            config=SimpleNamespace(backend="qwenpaw", backend_settings={}),
            task_tracker=SimpleNamespace(
                get_status=AsyncMock(return_value="idle"),
            ),
            chat_manager=mgr,
            session=session,
        ),
    }


@pytest.mark.asyncio
async def test_endpoint_serves_pages_and_still_the_whole_history(tmp_path):
    _log(tmp_path, _turns(10))
    args = _endpoint_args(tmp_path)

    whole = await get_chat(limit=None, before=None, **args)
    tail = await get_chat(limit=4, before=None, **args)
    older = await get_chat(limit=4, before=tail.oldest_cursor, **args)

    assert len(whole.messages) == 20
    assert whole.has_more is None and whole.oldest_cursor is None
    assert tail.has_more is True and tail.oldest_cursor == "u8"
    originals = [m.metadata["original_id"] for m in older.messages]
    assert originals == ["u6", "r6.0", "u7", "r7.0"]
    assert [m.metadata["original_id"] for m in tail.messages] == [
        m.metadata["original_id"] for m in whole.messages[-4:]
    ]


@pytest.mark.asyncio
async def test_endpoint_page_of_an_empty_chat(tmp_path):
    page = await get_chat(limit=4, before=None, **_endpoint_args(tmp_path))

    assert page.messages == [] and page.has_more is False


def _sent(mid, client_id):
    return _msg(
        mid,
        "user",
        "sent from the console",
        metadata={QWENPAW_CLIENT_MESSAGE_ID_KEY: client_id},
    )


def test_known_client_ids_cover_the_whole_history(tmp_path):
    _log(tmp_path, [_sent("old", "c-old"), *_turns(20)])
    session = [_sent("unsaved", "c-session")]

    known = known_client_message_ids(
        _index(tmp_path),
        session,
        ["c-old", "c-session", "c-never"],
    )

    assert known == ["c-old", "c-session"]


@pytest.mark.asyncio
async def test_endpoints_confirm_a_sent_message_older_than_the_page(tmp_path):
    """The newest page does not hold the message, the history does."""
    _log(tmp_path, [_sent("old", "c-old"), *_turns(20)])
    args = _endpoint_args(tmp_path)

    page = await get_chat(
        limit=4,
        before=None,
        client_message_ids="c-old, c-never",
        **args,
    )
    status = await get_chat_status(
        chat_id="c1",
        client_message_ids="c-old,c-never",
        workspace=args["workspace"],
    )
    plain = await get_chat_status(chat_id="c1", workspace=args["workspace"])

    assert "old" not in [m.metadata["original_id"] for m in page.messages]
    assert page.known_client_message_ids == ["c-old"]
    assert status.known_client_message_ids == ["c-old"]
    assert plain.known_client_message_ids is None


@pytest.mark.asyncio
async def test_status_with_ids_needs_the_chat_to_exist(tmp_path):
    """The console waits for "idle" before sending the next queued message;
    a deleted chat must stay an error, as it was when it read the chat."""
    args = _endpoint_args(tmp_path)

    found = await get_chat_status(
        chat_id="c1",
        client_message_ids="",
        workspace=args["workspace"],
    )
    assert found.status == "idle" and found.known_client_message_ids == []

    args["mgr"].get_chat = AsyncMock(return_value=None)
    with pytest.raises(HTTPException) as raised:
        await get_chat_status(
            chat_id="gone",
            client_message_ids="",
            workspace=args["workspace"],
        )
    assert raised.value.status_code == 404


@pytest.mark.asyncio
async def test_status_confirms_a_message_only_the_session_holds(tmp_path):
    """A message that never reached the log (another backend, a failed
    append) is still confirmed, from the saved session."""
    _log(tmp_path, _turns(2))
    args = _endpoint_args(tmp_path)
    saved = {
        "agent": {
            "state": {"context": [_sent("s1", "c-session").to_dict()]},
        },
    }
    read_session = AsyncMock(return_value=saved)
    args["session"].get_session_state_dict = read_session

    status = await get_chat_status(
        chat_id="c1",
        client_message_ids="c-session,c-never",
        workspace=args["workspace"],
    )

    assert status.known_client_message_ids == ["c-session"]

    # While the chat runs the caller only polls: the session is not read
    # for ids it has not sent yet.
    read_session.reset_mock()
    args["workspace"].task_tracker.get_status = AsyncMock(
        return_value="running",
    )
    running = await get_chat_status(
        chat_id="c1",
        client_message_ids="c-never",
        workspace=args["workspace"],
    )
    assert running.known_client_message_ids == []
    read_session.assert_not_awaited()


def test_saved_context_reads_a_session_as_the_history_endpoint_does():
    """An empty current context falls back to the 1.x layout."""
    from qwenpaw.app.chats.api import _saved_context

    sent = _sent("s1", "c-legacy").to_dict()
    legacy = {
        "agent": {
            "state": {"context": []},
            "memory": {"content": [[sent, []]]},
        },
    }

    assert _saved_context(legacy) == [sent]
    assert known_client_message_ids(None, _saved_context(legacy), ["c-legacy"])


def test_a_placeholder_logged_after_the_session_tail_does_not_stop_paging(
    tmp_path,
):
    """Compaction in the middle of a turn logs its placeholder last, while
    the session keeps it first.  Counted twice, it looked like a message
    split around the whole session, and the newest page became the whole
    live context."""
    msgs = _turns(40)
    _log(tmp_path, msgs)
    _log(tmp_path, [_placeholder("ph-now")])
    session = [_placeholder("ph-now"), *msgs[20:]]

    page = build_history_page(_index(tmp_path), session, limit=6)

    assert _ids(page.msgs) == ["u37", "r37.0", "u38", "r38.0", "u39", "r39.0"]
    whole = read_whole_history(_index(tmp_path), session)
    assert _ids(whole).count("ph-now") == 1
    assert [i for i in _ids(whole) if i != "ph-now"] == _ids(msgs)


def test_runs_of_injected_user_stubs_are_read_together(tmp_path):
    """A looping agent leaves many injected user messages between real
    requests; finding the turn start must not open the log for each."""
    stubs = [
        _msg(
            f"stub{i}",
            "user",
            "keep going",
            metadata={
                QWENPAW_MESSAGE_TAG_KEY: next(iter(SYNTHETIC_USER_MESSAGE_TAGS)),
            },
        )
        for i in range(90)
    ]
    _log(tmp_path, [_msg("ask", "user", "loop"), *stubs])
    index = _index(tmp_path)
    reads = []
    original = index.read

    def counting_read(keys, strict=False):
        keys = list(keys)
        reads.append(keys)
        return original(keys, strict=strict)

    index.read = counting_read

    page = build_history_page(index, [], limit=5)

    assert page.msgs[0].id == "ask" and len(page.msgs) == 91
    assert len(reads) <= 5


def test_a_page_fails_when_the_log_cannot_be_read(tmp_path):
    """An older page that came back empty would move the console's cursor
    past it, and that stretch of history would never be shown."""
    _log(tmp_path, _turns(10))
    index = _index(tmp_path)
    tail = build_history_page(index, [], limit=4)
    chat_log.chat_log_path(str(tmp_path), "s").unlink()

    with pytest.raises(OSError):
        build_history_page(index, [], limit=4, before=tail.oldest_cursor)


def test_a_page_request_does_not_walk_the_whole_log(tmp_path):
    """Only the session, the page and what follows the session are looked
    at: the keys of a long log are never copied or scanned."""
    msgs = _turns(300)
    _log(tmp_path, msgs)
    index = _index(tmp_path)
    looked_at = []
    original = index.key_at
    index.key_at = lambda position: (
        looked_at.append(position),
        original(position),
    )[1]
    index.keys = None  # a full copy would fail the test

    page = build_history_page(index, msgs[-4:], limit=6)

    assert _ids(page.msgs) == _ids(msgs[-6:])
    # The page, plus one batch of earlier user messages read ahead.
    assert len(set(looked_at)) < 100
