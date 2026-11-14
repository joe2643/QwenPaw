# -*- coding: utf-8 -*-
"""Index of an append-only chat log, so history can be read a page at a time.

The chat history endpoint used to parse a chat's whole log and convert every
message on each request; a long-lived group chat is hundreds of MB.  The index
records, for each message, where its lines are in the file.  A request then
reads and converts only the messages of the page it serves.

The log only grows by appends, so an index is extended from where the last
scan stopped.  A file that was replaced, shrank or was rewritten in place is
scanned again from the start.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Optional

from ..constant import QWENPAW_CLIENT_MESSAGE_ID_KEY
from .chat_log import _is_hint, merge_entries

try:  # orjson parses a 300 MB log in a quarter of the time
    import orjson as _fastjson
except ImportError:  # pragma: no cover - orjson is a declared dependency
    _fastjson = None

logger = logging.getLogger(__name__)

# Indexes kept in memory, least recently used dropped first, bounded by the
# messages they hold together and not by their number: an index takes about
# 200 bytes per message (mostly its id), so this is around 100 MB at most,
# and reading many small chats in a row (the search panel) does not push
# out the index of the long chat that is open, whose log is the costly one
# to scan again.
_MAX_CACHED_MESSAGES = 500_000
# Bytes just before the scanned position, compared on every refresh: if they
# changed, the file was rewritten in place and the index is stale.
_SIGNATURE_BYTES = 64


def _loads(line: bytes) -> Any:
    if _fastjson is not None:
        try:
            return _fastjson.loads(line)
        except ValueError:
            # json.dumps writes NaN and Infinity, which orjson rejects.
            pass
    return json.loads(line)


class ChatLogIndex:
    """Message order and line positions of one chat log file.

    Lines are kept in flat arrays and chained per message, not as a list
    per message: the index stays in memory, and Python objects per line
    would cost several times the data they hold.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._inode: Optional[tuple[int, int]] = None
        self._reset()

    def _reset(self) -> None:
        self._scanned = 0
        self._signature = b""
        # Per message, by its slot in file order.
        self._keys: list[str] = []
        self._slot: dict[str, int] = {}
        self._sizes = array("q")
        self._user = bytearray()
        self._first_line = array("q")
        self._last_line = array("q")
        # Per line: where it is, and the next line of the same message.
        self._line_offset = array("q")
        self._line_length = array("q")
        self._line_next = array("q")
        # Ids the console gave the user messages it sent.
        self._client_ids: set[str] = set()

    def refresh(self) -> None:
        """Index what was appended since the last scan."""
        with self._lock:
            try:
                stat = self.path.stat()
                inode = (stat.st_dev, stat.st_ino)
                if (
                    inode != self._inode
                    or stat.st_size < self._scanned
                    or not self._signature_matches()
                ):
                    self._inode = inode
                    self._reset()
                if stat.st_size != self._scanned:
                    self._scan()
            except Exception as e:  # pylint: disable=broad-except
                # A scan that stopped half way has indexed some lines
                # without recording how far it got; start over next time
                # instead of indexing them again on top.
                logger.warning(
                    "chat_log_index: scan failed for %s: %s",
                    self.path,
                    e,
                )
                self._inode = None
                self._reset()

    def _signature_matches(self) -> bool:
        if not self._signature:
            return True
        with self.path.open("rb") as f:
            f.seek(self._scanned - len(self._signature))
            return f.read(len(self._signature)) == self._signature

    def _scan(self) -> None:
        with self.path.open("rb") as f:
            f.seek(self._scanned)
            offset = self._scanned
            for raw in f:
                indexed = self._index_line(raw, offset)
                if not raw.endswith(b"\n") and not indexed:
                    # A line still being written: read it again next time.
                    break
                offset += len(raw)
            if offset != self._scanned:
                self._scanned = offset
                f.seek(max(0, offset - _SIGNATURE_BYTES))
                self._signature = f.read(offset - f.tell())

    def _index_line(self, raw: bytes, offset: int) -> bool:
        line = raw.strip()
        if not line:
            return False
        # Everything is read from the line before anything is recorded, so
        # a malformed line is skipped whole.
        try:
            entry = _loads(line)
            if not isinstance(entry, dict) or _is_hint(entry):
                return True
            data = entry.get("msg")
            if not isinstance(data, dict):
                return True
            mid = data.get("id")
            # A message without an id is its own message, as in
            # merge_entries.
            key = str(mid) if mid else f"#{offset}"
            role = data.get("role")
            metadata = data.get("metadata")
            client_id = (
                metadata.get(QWENPAW_CLIENT_MESSAGE_ID_KEY)
                if isinstance(metadata, dict)
                else None
            )
        except Exception:  # pylint: disable=broad-except
            return False

        line_no = len(self._line_offset)
        self._line_offset.append(offset)
        self._line_length.append(len(raw))
        self._line_next.append(-1)
        slot = self._slot.get(key)
        if slot is None:
            slot = len(self._keys)
            self._keys.append(key)
            self._sizes.append(0)
            self._user.append(0)
            self._first_line.append(line_no)
            self._last_line.append(line_no)
            # Published last: a view shares these arrays, and may look a
            # key up as soon as it is here.
            self._slot[key] = slot
        else:
            self._line_next[self._last_line[slot]] = line_no
            self._last_line[slot] = line_no
        self._sizes[slot] += len(raw)
        # Later lines of a message may carry only its new blocks.
        if role is not None:
            self._user[slot] = role == "user"
        if isinstance(client_id, str) and client_id:
            self._client_ids.add(client_id)
        return True

    def view(self) -> "ChatLogView":
        """What the index holds now, safe to read while it is refreshed."""
        with self._lock:
            return ChatLogView(self)


class ChatLogView:
    """The messages the index held at one moment.

    Taking a view copies nothing: it notes how many messages there were and
    shares the index's data, which is safe to read meanwhile.  A refresh
    only appends (and a message is complete before its key can be looked
    up), so the first ``len(view)`` messages never change; a rewritten file
    gets new data, so a view never mixes the old file's messages with the
    new file's positions.  Messages indexed after the view was taken are
    not part of it.
    """

    def __init__(self, index: ChatLogIndex) -> None:
        # pylint: disable=protected-access
        self.path = index.path
        self._count = len(index._keys)
        self._keys = index._keys
        self._slot = index._slot
        self._sizes = index._sizes
        self._user = index._user
        self._first_line = index._first_line
        self._line_offset = index._line_offset
        self._line_length = index._line_length
        self._line_next = index._line_next
        self._client_ids = index._client_ids

    def __len__(self) -> int:
        return self._count

    def __contains__(self, key: Any) -> bool:
        return self.position(key) is not None

    def keys(self) -> list[str]:
        """Message keys, oldest first (a copy)."""
        return self._keys[: self._count]

    def key_at(self, position: int) -> str:
        """Key of the message at this position in the log."""
        if not 0 <= position < self._count:
            raise IndexError(position)
        return self._keys[position]

    def position(self, key: Any) -> Optional[int]:
        """Where the message is in the log, oldest first; None when the
        view does not hold it."""
        slot = self._slot.get(key) if isinstance(key, str) else None
        return slot if slot is not None and slot < self._count else None

    def size(self, key: Any) -> int:
        """Bytes the message's lines take in the log (0 when unknown)."""
        slot = self.position(key)
        return 0 if slot is None else self._sizes[slot]

    def is_user(self, key: Any) -> bool:
        """Whether the message was logged with the user role."""
        slot = self.position(key)
        return slot is not None and bool(self._user[slot])

    def has_client_message(self, client_id: str) -> bool:
        """Whether a message the console sent under this id was logged."""
        return client_id in self._client_ids

    def read(
        self,
        keys: Iterable[str],
        strict: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Merged message dicts for the given keys.

        Each message is folded from its own lines with
        :func:`merge_entries`, which gives the same result as folding the
        whole log: lines only ever merge into the message with their id.

        When the log cannot be read the result is empty, or with
        ``strict`` the error is raised: a caller that would take "no
        messages" for an answer must not get it from a failed read.
        """
        reads: list[tuple[int, int, str]] = []
        for key in dict.fromkeys(keys):
            slot = self.position(key)
            line_no = -1 if slot is None else self._first_line[slot]
            while line_no >= 0:
                reads.append(
                    (
                        self._line_offset[line_no],
                        self._line_length[line_no],
                        key,
                    ),
                )
                line_no = self._line_next[line_no]
        if not reads:
            return {}
        reads.sort()
        lines: dict[str, list[dict[str, Any]]] = {}
        try:
            with self.path.open("rb") as f:
                for offset, length, key in reads:
                    f.seek(offset)
                    try:
                        entry = _loads(f.read(length).strip())
                    except ValueError:
                        continue
                    if isinstance(entry, dict):
                        lines.setdefault(key, []).append(entry)
        except OSError as e:
            if strict:
                raise
            logger.warning(
                "chat_log_index: read failed for %s: %s",
                self.path,
                e,
            )
            return {}
        out: dict[str, dict[str, Any]] = {}
        for key, entries in lines.items():
            merged = merge_entries(entries)
            if merged and isinstance(merged[0].get("msg"), dict):
                out[key] = merged[0]["msg"]
        return out


_indexes: "OrderedDict[str, ChatLogIndex]" = OrderedDict()
_indexes_lock = threading.Lock()


def get_chat_log_index(path: str | Path) -> Optional[ChatLogView]:
    """A view of the up-to-date index of the log at ``path``, or None when
    it has no messages (missing, empty or unreadable file).

    Scans the file, so call it off the event loop.
    """
    path = Path(path)
    name = os.fspath(path)
    if not path.exists():
        with _indexes_lock:
            _indexes.pop(name, None)
        return None
    with _indexes_lock:
        index = _indexes.get(name)
        if index is None:
            index = _indexes[name] = ChatLogIndex(path)
        _indexes.move_to_end(name)
    index.refresh()
    view = index.view()
    with _indexes_lock:
        held = sum(len(cached._keys) for cached in _indexes.values())
        while len(_indexes) > 1 and held > _MAX_CACHED_MESSAGES:
            _, dropped = _indexes.popitem(last=False)
            held -= len(dropped._keys)
    return view if len(view) else None
