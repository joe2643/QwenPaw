# -*- coding: utf-8 -*-
"""Index of an append-only chat log, so history can be read a page at a time.

The chat history endpoint used to parse a chat's whole log and convert every
message on each request; a long-lived group chat is hundreds of MB.  The index
records, for each message, where its lines are in the file.  A request then
reads and converts only the messages of the page it serves.

The log only grows by appends, so an index is extended from where the last
scan stopped.  A file that was replaced or shrank is scanned again from the
start.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Optional

from .chat_log import _is_hint, merge_entries

try:  # orjson parses a 300 MB log in a quarter of the time
    import orjson as _fastjson
except ImportError:  # pragma: no cover - orjson is a declared dependency
    _fastjson = None


def _loads(line: bytes) -> Any:
    if _fastjson is not None:
        try:
            return _fastjson.loads(line)
        except ValueError:
            # json.dumps writes NaN and Infinity, which orjson rejects.
            pass
    return json.loads(line)

logger = logging.getLogger(__name__)

# Indexes kept in memory, least recently used dropped first.  An index holds
# a few dozen bytes per log line, so even the largest chats are a few MB.
_MAX_CACHED_INDEXES = 32


class ChatLogIndex:
    """Message order and line positions of one chat log file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._inode: Optional[tuple[int, int]] = None
        self._scanned = 0
        self._keys: list[str] = []
        self._ordinal: dict[str, int] = {}
        self._spans: dict[str, list[tuple[int, int]]] = {}
        self._sizes: dict[str, int] = {}

    def _reset(self) -> None:
        self._scanned = 0
        self._keys = []
        self._ordinal = {}
        self._spans = {}
        self._sizes = {}

    def refresh(self) -> None:
        """Index what was appended since the last scan."""
        with self._lock:
            try:
                stat = self.path.stat()
            except OSError:
                self._inode = None
                self._reset()
                return
            inode = (stat.st_dev, stat.st_ino)
            if inode != self._inode or stat.st_size < self._scanned:
                self._inode = inode
                self._reset()
            if stat.st_size == self._scanned:
                return
            try:
                self._scan()
            except OSError as e:
                logger.warning(
                    "chat_log_index: scan failed for %s: %s",
                    self.path,
                    e,
                )

    def _scan(self) -> None:
        with self.path.open("rb") as f:
            f.seek(self._scanned)
            offset = self._scanned
            for raw in f:
                length = len(raw)
                complete = raw.endswith(b"\n")
                indexed = self._index_line(raw, offset)
                if not complete and not indexed:
                    # A line still being written: read it again next time.
                    break
                offset += length
                self._scanned = offset

    def _index_line(self, raw: bytes, offset: int) -> bool:
        line = raw.strip()
        if not line:
            return False
        try:
            entry = _loads(line)
        except ValueError:
            return False
        if not isinstance(entry, dict) or _is_hint(entry):
            return True
        data = entry.get("msg")
        if not isinstance(data, dict):
            return True
        mid = data.get("id")
        # A message without an id is its own message, as in merge_entries.
        key = str(mid) if mid else f"#{offset}"
        spans = self._spans.get(key)
        if spans is None:
            spans = self._spans[key] = []
            self._ordinal[key] = len(self._keys)
            self._keys.append(key)
            self._sizes[key] = 0
        spans.append((offset, len(raw)))
        self._sizes[key] += len(raw)
        return True

    def __len__(self) -> int:
        return len(self._keys)

    def keys(self) -> list[str]:
        """Message keys, oldest first (a copy)."""
        with self._lock:
            return list(self._keys)

    def ordinal(self, key: Any) -> Optional[int]:
        """Position of a message in the log, or None when it is not there."""
        if not isinstance(key, str):
            return None
        return self._ordinal.get(key)

    def size(self, key: Any) -> int:
        """Bytes the message's lines take in the log (0 when unknown)."""
        if not isinstance(key, str):
            return 0
        return self._sizes.get(key, 0)

    def read(self, keys: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Merged message dicts for the given keys.

        Each message is folded from its own lines with
        :func:`merge_entries`, which gives the same result as folding the
        whole log: lines only ever merge into the message with their id.
        """
        with self._lock:
            wanted = {
                key: list(self._spans[key])
                for key in keys
                if key in self._spans
            }
        if not wanted:
            return {}
        reads = sorted(
            (offset, length, key)
            for key, spans in wanted.items()
            for offset, length in spans
        )
        lines: dict[str, list[dict[str, Any]]] = {key: [] for key in wanted}
        try:
            with self.path.open("rb") as f:
                for offset, length, key in reads:
                    f.seek(offset)
                    try:
                        entry = _loads(f.read(length).strip())
                    except ValueError:
                        continue
                    if isinstance(entry, dict):
                        lines[key].append(entry)
        except OSError as e:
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


def get_chat_log_index(path: str | Path) -> Optional[ChatLogIndex]:
    """Up-to-date index of the log at ``path``, or None when it has no
    messages (missing, empty or unreadable file).

    Scans the file, so call it off the event loop.
    """
    path = Path(path)
    if not path.exists():
        return None
    name = os.fspath(path)
    with _indexes_lock:
        index = _indexes.get(name)
        if index is None:
            index = _indexes[name] = ChatLogIndex(path)
        _indexes.move_to_end(name)
        while len(_indexes) > _MAX_CACHED_INDEXES:
            _indexes.popitem(last=False)
    index.refresh()
    return index if len(index) else None
