# -*- coding: utf-8 -*-
"""One page of a chat's history, newest end first.

The full history is the chat log combined with the saved session context
(see ``_merge_chat_log_with_session`` in ``api.py``): the log's turns from
before the session's oldest message, the session's own messages, and the
log's turns from after its newest one.  This module walks the same sequence
by message key only, picks a page of it, and builds just that page's
messages, so the cost of a request follows the page and not the chat.

Pages are cut where a conversation turn starts, so the console can turn each
page into request and response cards on its own, and a message whose parts
share an id is never split over two pages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from agentscope.message import Msg

from ...agents.chat_log import _deserialise_msg
from ...agents.chat_log_index import ChatLogIndex
from .utils import _is_scroll_memory_placeholder, _is_synthetic_user_message

# Messages in a page when the request does not say.
DEFAULT_PAGE_LIMIT = 30
# A page stops growing once its messages take this many bytes in the log,
# whatever the requested count: a few agent turns with long tool output are
# already megabytes.
PAGE_BYTE_BUDGET = 8 * 1024 * 1024
# Assumed size of a session message the log does not hold.
_UNKNOWN_MESSAGE_BYTES = 4096
# How far a page start may move back to reach the start of its turn.
_MAX_TURN_ALIGN_STEPS = 200

_LOG = 0
_SESSION = 1


@dataclass
class HistoryPage:
    """Messages of one page and where the history continues."""

    msgs: list[Msg]
    # Older messages exist before this page.
    has_more: bool
    # Id of the page's oldest message: pass it as ``before`` for the next
    # older page, or as ``since`` to read from here to the end again.
    oldest_cursor: Optional[str]
    # Whether the ``since`` cursor was found; None when it was not asked.
    since_found: Optional[bool] = None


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
        index: Optional[ChatLogIndex],
        session_msgs: list[Msg],
    ) -> None:
        self._index = index
        self._session = session_msgs
        self._built: dict[str, Optional[Msg]] = {}
        log_keys = index.keys() if index is not None else []
        session_ids = {
            msg.id
            for msg in session_msgs
            if getattr(msg, "id", None)
            and not _is_scroll_memory_placeholder(msg)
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
                *(
                    (_LOG, key)
                    for key in log_keys[anchors[-1] + 1 :]
                    if key not in session_ids
                ),
            ]
        self._first: dict[str, int] = {}
        for position, ref in enumerate(self.refs):
            mid = self.id_at(position)
            if mid is not None:
                self._first.setdefault(mid, position)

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

    def first_of(self, position: int) -> int:
        """Position where the id at ``position`` first appears."""
        mid = self.id_at(position)
        return position if mid is None else self._first.get(mid, position)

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

    def build(self, start: int, end: int) -> list[Msg]:
        """Messages at positions ``start`` to ``end``, oldest first."""
        missing = [
            value
            for kind, value in self.refs[start:end]
            if kind == _LOG and value not in self._built
        ]
        if missing and self._index is not None:
            read = self._index.read(missing)
            for key in missing:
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

    def msg_at(self, position: int) -> Optional[Msg]:
        built = self.build(position, position + 1)
        return built[0] if built else None


def _pick_start(history: _History, end: int, limit: int) -> int:
    start, count, total = end, 0, 0
    while start > 0 and count < limit:
        size = history.size_at(start - 1)
        if count and total + size > PAGE_BYTE_BUDGET:
            break
        start -= 1
        count += 1
        total += size
    return start


def _settle_start(history: _History, start: int, end: int) -> int:
    """Move ``start`` back until the page can stand on its own.

    Three rules, repeated until none moves it: no message of the page has
    an earlier part outside it, the page's oldest message has an id fit
    for a cursor, and the page begins where a turn does.
    """
    while start > 0:
        settled = min(
            (history.first_of(i) for i in range(start, end)),
            default=start,
        )
        settled = min(settled, start)
        while settled > 0 and not history.is_cursor(settled):
            settled -= 1
        turn = settled
        steps = 0
        while (
            turn > 0
            and steps < _MAX_TURN_ALIGN_STEPS
            and not _is_turn_start(history.msg_at(turn))
        ):
            turn -= 1
            steps += 1
        if turn == 0 or _is_turn_start(history.msg_at(turn)):
            settled = turn
        if settled == start:
            break
        start = settled
    return start


def build_history_page(
    index: Optional[ChatLogIndex],
    session_msgs: list[Msg],
    limit: Optional[int] = None,
    before: Optional[str] = None,
    since: Optional[str] = None,
    stable_ids: bool = True,
) -> HistoryPage:
    """Build the page asked for.

    * ``since``: everything from that message to the newest one.  When the
      message is gone (the session was rewound, the log replaced) the
      newest ``limit`` messages are returned and ``since_found`` is False,
      so the caller knows to drop what it held.
    * ``before``: the ``limit`` messages just older than that message.
    * neither: the newest ``limit`` messages.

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
    since_found: Optional[bool] = None
    start: Optional[int] = None
    if since is not None:
        start = history.find(since)
        since_found = start is not None
    if start is None:
        if before is not None and since is None:
            found = history.find(before)
            if found is None:
                return HistoryPage([], False, None, since_found)
            end = found
        start = _pick_start(history, end, limit)
        start = _settle_start(history, start, end)
    cursor = next(
        (i for i in range(start, end) if history.is_cursor(i)),
        None,
    )
    return HistoryPage(
        msgs=history.build(start, end),
        has_more=start > 0,
        oldest_cursor=None if cursor is None else history.id_at(cursor),
        since_found=since_found,
    )
