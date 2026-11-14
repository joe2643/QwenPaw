# -*- coding: utf-8 -*-
"""A chat's history, whole or one page at a time from its newest end.

The history is the chat log combined with the saved session context.  The
session context is authoritative for every turn it still holds: its
messages carry what is stamped at save time and never reaches the log
(console turn status, repaired attachments), and a console regeneration
rewinds it.  The log contributes only what the session cannot have:

* the turns before the session's oldest message, evicted by context
  compaction (the live context is a compaction placeholder plus a
  contiguous recent tail);
* the turns after its newest message, written since the last session save
  (a run in progress, or one killed before it could save).

Messages are matched by id.  With nothing to align on (no saved session
yet, or a legacy session whose ids are minted on load) the log alone is
used.

The sequence is walked by message key only; just the messages asked for are
read from the log and built, so the cost of a page follows the page and not
the chat.

Pages are cut where a conversation turn starts, so the console can turn each
page into request and response cards on its own, and a message whose parts
share an id is never split over two pages.  A turn is therefore never split
either: one longer than a page is served whole.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from agentscope.message import Msg

from ...agents.chat_log import _deserialise_msg
from ...agents.chat_log_index import ChatLogView
from ...constant import QWENPAW_CLIENT_MESSAGE_ID_KEY
from .utils import _is_scroll_memory_placeholder, _is_synthetic_user_message

# Messages in a page when the request does not say.
DEFAULT_PAGE_LIMIT = 30
# A page stops growing once its messages take this many bytes in the log,
# whatever the requested count: a few agent turns with long tool output are
# already megabytes.  (Log bytes overstate what is served: a message logged
# in several lines counts each of them.)
PAGE_BYTE_BUDGET = 8 * 1024 * 1024
# Assumed size of a session message the log does not hold.
_UNKNOWN_MESSAGE_BYTES = 4096
# Logged user messages read together when looking for a turn start.
_CANDIDATE_BATCH = 32

_LOG = 0
_SESSION = 1


@dataclass
class HistoryPage:
    """Messages of one page and where the history continues."""

    msgs: list[Msg]
    # Older messages exist before this page.
    has_more: bool
    # Id of the page's oldest message: pass it as ``before`` for the next
    # older page.
    oldest_cursor: Optional[str]
    # Whether the ``before`` message was found; None when none was given.
    cursor_found: Optional[bool] = None


def _is_turn_start(msg: Optional[Msg]) -> bool:
    """Whether the console renders ``msg`` as a user message."""
    return (
        msg is not None
        and msg.role == "user"
        and not _is_scroll_memory_placeholder(msg)
        and not _is_synthetic_user_message(msg)
    )


class _History:
    """The combined sequence, by reference, with messages built on demand."""

    def __init__(
        self,
        index: Optional[ChatLogView],
        session_msgs: list[Msg],
    ) -> None:
        self._index = index
        self._session = session_msgs
        self._built: dict[str, Optional[Msg]] = {}
        log_keys = index.keys() if index is not None else []
        # A compaction placeholder is logged too, but says nothing about
        # where the session sits in the log.
        session_ids = {
            msg.id
            for msg in session_msgs
            if getattr(msg, "id", None)
            and not _is_scroll_memory_placeholder(msg)
        }
        held_by_session = {
            msg.id for msg in session_msgs if getattr(msg, "id", None)
        }
        anchors = [
            i for i, key in enumerate(log_keys) if key in session_ids
        ]
        session_refs = [(_SESSION, i) for i in range(len(session_msgs))]
        if not log_keys:
            self.refs: list[tuple[int, Any]] = session_refs
        elif not anchors:
            # Nothing to align on: the log alone, as the full read does.
            self.refs = [(_LOG, key) for key in log_keys]
        else:
            self.refs = [
                *((_LOG, key) for key in log_keys[: anchors[0]]),
                *session_refs,
                # After the session's newest message, what the session
                # does not hold.  That leaves out the logged copy of its
                # own placeholder (written last when the context was
                # compacted mid-turn): the same message twice would look
                # like a reply split in two, and no page could start
                # between its copies.
                *(
                    (_LOG, key)
                    for key in log_keys[anchors[-1] + 1 :]
                    if key not in held_by_session
                ),
            ]
        self._first: dict[str, int] = {}
        for position in range(len(self.refs)):
            mid = self.id_at(position)
            if mid is not None:
                self._first.setdefault(mid, position)
        self._whole_from: Optional[list[int]] = None

    def __len__(self) -> int:
        return len(self.refs)

    def id_at(self, position: int) -> Optional[str]:
        kind, value = self.refs[position]
        if kind == _LOG:
            return value
        mid = getattr(self._session[value], "id", None)
        return mid if isinstance(mid, str) and mid else None

    def find(self, cursor: str) -> Optional[int]:
        """Position of the first message with this id."""
        return self._first.get(cursor)

    def is_cursor(self, position: int) -> bool:
        """Whether the message's id can be given out as a cursor: it has
        one, and it is not a compaction placeholder, whose id changes."""
        kind, value = self.refs[position]
        if kind == _LOG:
            return True
        msg = self._session[value]
        return bool(self.id_at(position)) and not (
            _is_scroll_memory_placeholder(msg)
        )

    def size_at(self, position: int) -> int:
        size = (
            self._index.size(self.id_at(position))
            if self._index is not None
            else 0
        )
        return size or _UNKNOWN_MESSAGE_BYTES

    def _keeps_messages_whole(self, position: int) -> bool:
        """No message from ``position`` on has an earlier part before it
        (a reply resumed after a mid-turn user message keeps its id)."""
        if self._whole_from is None:
            # Earliest first appearance of any id at or after each position.
            earliest = len(self.refs)
            whole = [0] * len(self.refs)
            for i in range(len(self.refs) - 1, -1, -1):
                mid = self.id_at(i)
                first = i if mid is None else self._first.get(mid, i)
                earliest = min(earliest, first)
                whole[i] = earliest
            self._whole_from = whole
        return self._whole_from[position] >= position

    def can_start_page(self, position: int) -> bool:
        """Whether a page may begin here: at the user message that starts
        a turn, with an id fit for a cursor, splitting no message."""
        if position == 0:
            return True
        kind, value = self.refs[position]
        # The role is known without reading the message; only a candidate
        # is built, to rule out placeholders and runtime-injected stubs.
        if kind == _LOG:
            if self._index is None or not self._index.is_user(value):
                return False
        elif self._session[value].role != "user":
            return False
        if not (
            self.is_cursor(position) and self._keeps_messages_whole(position)
        ):
            return False
        if kind == _LOG and value not in self._built:
            self._build_candidates(position)
        return _is_turn_start(self.msg_at(position))

    def _build_candidates(self, position: int) -> None:
        """Read the logged user message here together with the ones just
        before it.  The search for a turn start usually walks back, and a
        looping agent leaves runs of injected user stubs to get past; one
        read of several beats opening the log for each."""
        keys = []
        for kind, value in reversed(self.refs[: position + 1]):
            if (
                kind == _LOG
                and value not in self._built
                and self._index.is_user(value)
            ):
                keys.append(value)
                if len(keys) == _CANDIDATE_BATCH:
                    break
        self._read_log(keys)

    def build(self, start: int, end: int) -> list[Msg]:
        """Messages at positions ``start`` to ``end``, oldest first."""
        self._read_log(
            [
                value
                for kind, value in self.refs[start:end]
                if kind == _LOG and value not in self._built
            ],
        )
        out: list[Msg] = []
        for kind, value in self.refs[start:end]:
            msg = (
                self._built.get(value)
                if kind == _LOG
                else self._session[value]
            )
            if msg is not None:
                out.append(msg)
        return out

    def _read_log(self, keys: list[str]) -> None:
        if not keys or self._index is None:
            return
        read = self._index.read(keys)
        for key in keys:
            data = read.get(key)
            msg = None
            if data is not None:
                try:
                    msg = _deserialise_msg(data)
                    if data.get("id"):
                        msg.id = data["id"]
                except Exception:  # pylint: disable=broad-except
                    msg = None
            self._built[key] = msg

    def msg_at(self, position: int) -> Optional[Msg]:
        built = self.build(position, position + 1)
        return built[0] if built else None


def _page_start(history: _History, end: int, limit: int) -> int:
    """Where the page ending at ``end`` begins.

    First by count and size: up to ``limit`` messages within the byte
    budget.  Then moved to the start of a turn: back to the start of the
    turn it fell in when that keeps the page within twice the limit and
    the budget, else forward to the next turn inside the page.  A single
    turn larger than that is served whole, since a page cannot split it.
    """
    start, total = end, 0
    while start > 0 and end - start < limit:
        size = history.size_at(start - 1)
        if start < end and total + size > PAGE_BYTE_BUDGET:
            break
        start -= 1
        total += size

    back = start
    while not history.can_start_page(back):
        back -= 1
    extra = sum(history.size_at(i) for i in range(back, start))
    if start - back <= limit and total + extra <= PAGE_BYTE_BUDGET:
        return back
    # The candidates ahead are all in the page picked by count: read it
    # once instead of a message at a time.
    history.build(start, end)
    for forward in range(start + 1, end):
        if history.can_start_page(forward):
            return forward
    return back


def read_whole_history(
    index: Optional[ChatLogView],
    session_msgs: list[Msg],
) -> list[Msg]:
    """Every message of the history, oldest first.

    Reads the log, so call it off the event loop.
    """
    history = _History(index, session_msgs)
    return history.build(0, len(history))


def known_client_message_ids(
    index: Optional[ChatLogView],
    session_msgs: list[Any],
    client_ids: list[str],
) -> list[str]:
    """Which of the console's message ids are in the history.

    The console asks about messages it sent and has not seen confirmed.
    A page holds only the newest turns, so their presence in it says
    nothing about an older one; the log index knows every id, and the
    session covers a message that never reached the log.  ``session_msgs``
    may be messages or their saved dicts.
    """
    in_session = set()
    for msg in session_msgs:
        metadata = (
            msg.get("metadata")
            if isinstance(msg, dict)
            else getattr(msg, "metadata", None)
        )
        if isinstance(metadata, dict):
            in_session.add(metadata.get(QWENPAW_CLIENT_MESSAGE_ID_KEY))
    return [
        client_id
        for client_id in client_ids
        if client_id in in_session
        or (index is not None and index.has_client_message(client_id))
    ]


def build_history_page(
    index: Optional[ChatLogView],
    session_msgs: list[Msg],
    limit: Optional[int] = None,
    before: Optional[str] = None,
    stable_ids: bool = True,
) -> HistoryPage:
    """Build the page asked for.

    * ``before``: the ``limit`` messages just older than that message.  An
      unknown message gives an empty page with ``cursor_found`` False,
      which is not the same as having reached the beginning.
    * otherwise: the newest ``limit`` messages.

    ``stable_ids=False`` says the message ids are minted on every load (a
    legacy session without a log), so no cursor would be found again: the
    whole history is returned as one page.

    Reads the log, so call it off the event loop.
    """
    history = _History(index, session_msgs)
    end = len(history)
    if not stable_ids:
        return HistoryPage(history.build(0, end), False, None, None)
    limit = limit if limit and limit > 0 else DEFAULT_PAGE_LIMIT
    cursor_found: Optional[bool] = None
    if before is not None:
        found = history.find(before)
        if found is None:
            return HistoryPage([], False, None, False)
        cursor_found = True
        end = found
    start = _page_start(history, end, limit)
    cursor = next(
        (i for i in range(start, end) if history.is_cursor(i)),
        None,
    )
    return HistoryPage(
        msgs=history.build(start, end),
        has_more=start > 0,
        oldest_cursor=None if cursor is None else history.id_at(cursor),
        cursor_found=cursor_found,
    )
