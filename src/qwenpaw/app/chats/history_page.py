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

The sequence is addressed by position; just the messages asked for are read
from the log and built, so the cost of a page follows the page (and the
session), not the length of the chat.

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
    """The combined sequence, by position, with messages built on demand.

    Three stretches, oldest first: the log's messages from before the
    session, the session's messages, and the log's messages from after it
    that the session does not hold.  Nothing here walks the whole log: the
    first stretch is addressed by position, so the work of a page request
    follows the session and the page, not the length of the chat.
    """

    def __init__(
        self,
        index: Optional[ChatLogView],
        session_msgs: list[Msg],
        strict: bool = False,
    ) -> None:
        self._index = index
        self._session = session_msgs
        self._strict = strict
        self._built: dict[str, Optional[Msg]] = {}
        logged = len(index) if index is not None else 0
        # A compaction placeholder is logged too, but says nothing about
        # where the session sits in the log.
        anchors = sorted(
            position
            for position in (
                index.position(msg.id)
                for msg in session_msgs
                if logged
                and getattr(msg, "id", None)
                and not _is_scroll_memory_placeholder(msg)
            )
            if position is not None
        )
        self._unsaved: list[str] = []
        if not logged:
            self._evicted = 0
        elif not anchors:
            # Nothing to align on: the log alone, as before paging.
            self._evicted = logged
            self._session = []
        else:
            self._evicted = anchors[0]
            # After the session's newest message, what the session does
            # not hold.  That leaves out the logged copy of its own
            # placeholder (written last when the context was compacted
            # mid-turn): the same message twice would look like a reply
            # split in two, and no page could start between its copies.
            held = {
                msg.id for msg in session_msgs if getattr(msg, "id", None)
            }
            self._unsaved = [
                key
                for key in (
                    index.key_at(position)
                    for position in range(anchors[-1] + 1, logged)
                )
                if key not in held
            ]
        self._session_end = self._evicted + len(self._session)
        self._length = self._session_end + len(self._unsaved)
        self._session_first: dict[str, int] = {}
        for offset, msg in enumerate(self._session):
            mid = getattr(msg, "id", None)
            if isinstance(mid, str) and mid:
                self._session_first.setdefault(mid, self._evicted + offset)
        self._unsaved_at = {
            key: self._session_end + offset
            for offset, key in enumerate(self._unsaved)
        }
        self._whole_from: Optional[list[int]] = None

    def __len__(self) -> int:
        return self._length

    def _ref(self, position: int) -> tuple[int, Any]:
        if position < self._evicted:
            return _LOG, self._index.key_at(position)
        if position < self._session_end:
            return _SESSION, position - self._evicted
        return _LOG, self._unsaved[position - self._session_end]

    def id_at(self, position: int) -> Optional[str]:
        kind, value = self._ref(position)
        if kind == _LOG:
            return value
        mid = getattr(self._session[value], "id", None)
        return mid if isinstance(mid, str) and mid else None

    def find(self, cursor: str) -> Optional[int]:
        """Position of the first message with this id."""
        if self._index is not None:
            logged = self._index.position(cursor)
            if logged is not None and logged < self._evicted:
                return logged
        found = self._session_first.get(cursor)
        return self._unsaved_at.get(cursor) if found is None else found

    def is_cursor(self, position: int) -> bool:
        """Whether the message's id can be given out as a cursor: it has
        one, and it is not a compaction placeholder, whose id changes."""
        kind, value = self._ref(position)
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
        (a reply resumed after a mid-turn user message keeps its id).
        Only session messages share ids; a log key is one message."""
        if not self._evicted <= position < self._session_end:
            return True
        if self._whole_from is None:
            # Earliest first appearance of any id at or after each
            # session message.
            earliest = self._session_end
            whole = [0] * len(self._session)
            for offset in range(len(self._session) - 1, -1, -1):
                here = self._evicted + offset
                mid = self.id_at(here)
                first = here if mid is None else self._session_first[mid]
                earliest = min(earliest, first)
                whole[offset] = earliest
            self._whole_from = whole
        return self._whole_from[position - self._evicted] >= position

    def _is_user(self, position: int) -> bool:
        """Whether the message has the user role, without reading it."""
        kind, value = self._ref(position)
        if kind == _LOG:
            return self._index.is_user(value)
        return self._session[value].role == "user"

    def can_start_page(self, position: int) -> bool:
        """Whether a page may begin here: at the user message that starts
        a turn, with an id fit for a cursor, splitting no message."""
        if position == 0:
            return True
        if not (
            self._is_user(position)
            and self.is_cursor(position)
            and self._keeps_messages_whole(position)
        ):
            return False
        # Only a candidate is built, to rule out placeholders and
        # runtime-injected stubs.
        kind, value = self._ref(position)
        if kind == _LOG and value not in self._built:
            self._build_candidates(position)
        return _is_turn_start(self.msg_at(position))

    def _build_candidates(self, position: int) -> None:
        """Read the logged user message here together with the ones just
        before it.  The search for a turn start usually walks back, and a
        looping agent leaves runs of injected user stubs to get past; one
        read of several beats opening the log for each."""
        keys = []
        for candidate in range(position, -1, -1):
            kind, value = self._ref(candidate)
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
        refs = [self._ref(position) for position in range(start, end)]
        self._read_log(
            [
                value
                for kind, value in refs
                if kind == _LOG and value not in self._built
            ],
        )
        out: list[Msg] = []
        for kind, value in refs:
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
        read = self._index.read(keys, strict=self._strict)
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

    Reads the log, so call it off the event loop.  Raises ``OSError`` when
    the log cannot be read: a page that came back empty for that reason
    would be taken for "nothing here" and skipped for good.
    """
    history = _History(index, session_msgs, strict=True)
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
