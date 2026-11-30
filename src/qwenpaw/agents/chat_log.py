# -*- coding: utf-8 -*-
"""Append-only JSONL chat log per chat_id, with reply-time reconciliation
back into agent memory.

**Why this exists.**  Console UI's chat history endpoint at
``runner/api.py:get_chat`` reads from the agent's working ``memory``
(via the latest persisted ``session.json``) — not from an
append-only log.  That has two failure modes:

1. **Memory compaction drops original turns.**  Once
   agentscope's ``_summarizing``
   summarises old turns, the original messages are gone from
   ``agent.memory.content``.  ``session.json`` only holds the
   compacted state, so the UI no longer sees the originals.

2. **Mid-query SIGKILL skips the persistence finally block.**  The
   runner saves ``session.json`` only inside its query-handler
   ``finally``.  If the process is hard-killed during reasoning
   (or even gracefully terminated past the 30s drain window), the
   in-flight turn's user message + any partial reasoning chunks
   never reach disk — both the UI and the agent itself lose them.

**Design.**

* Wrap ``agent.memory.add`` so every non-transient call also appends
  a JSON line to ``<workspace>/chats/<chat_id>.jsonl``.  Wrapping at
  the memory layer (not via reply-level hooks) means we capture
  user input, every per-iteration assistant reasoning Msg, every
  tool result, and Phase A's failure tombstones — anything that
  flows through ``memory.add`` lands in the log.

* HINT-marked messages are filtered out — agentscope marks them
  with ``_MemoryMark.HINT`` precisely so it can ``delete_by_mark``
  them after one use; persisting them would just bloat the log
  with transient nudges the agent never re-reads.

* On the next ``reply()``, before the agent processes new user
  input, scan the log for entries whose timestamp is greater than
  ``session.json``'s mtime — those are the ones added between the
  last successful save and now (i.e. SIGKILL casualties).  Inject
  them back via the **unwrapped** ``memory.add`` so we don't
  re-append.  Compaction is NOT re-injected because compaction
  runs at end of reply, before save_session_state — its summary
  ends up in ``session.json``, with the original messages' log
  entries' ts < session.json mtime, so they're skipped.

* On disk, a message is one line the first time it is logged and then a
  line per flush carrying only its new or changed blocks (agentscope 2.0
  grows one assistant message per reply).  Readers merge them by message id
  and block key with :func:`merge_entries`; see :class:`ChatLogTracker`.

* UI chat history endpoint reads from the log when it exists,
  falling back to the legacy memory-based view for chats that
  predate this module.  (See ``runner/api.py:get_chat`` for the
  reader-side wiring.)

**What this does NOT solve.**

* ``session.json`` itself is still the agent's bootstrap.  A
  partial assistant Msg with a dangling ``tool_use`` block whose
  matching ``tool_result`` was never written can confuse the LLM
  on the next prompt.  A follow-up ``X2`` could detect dangling
  tool_use and synthesise an interrupt-style ``tool_result`` —
  out of scope for this module.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agentscope.message import Msg

logger = logging.getLogger(__name__)

# Suffix used by every chat-log file.  Lives next to ``sessions/`` under
# the workspace dir; one file per (session_id, user_id), keyed
# identically to ``session.json`` so the UI's chat→session→log
# resolution is a direct rename of the same path components.
LOG_SUBDIR = "chats"
LOG_SUFFIX = ".jsonl"


def _safe_filename(name: str) -> str:
    """Mirror ``runner/session.py:sanitize_filename`` so logs land at
    paths the UI's chat→session resolver can predict.

    Inlined (not imported) to keep this module dependency-free —
    pulling ``runner/session.py`` would create a cycle since the
    runner imports things that eventually import this file.
    """
    import re as _re

    return _re.sub(r'[\\/:*?"<>|]', "--", name)


def chat_log_filename(session_id: str, user_id: str = "") -> str:
    """Compute the JSONL filename for a (session_id, user_id) pair.

    Naming mirrors ``SafeJSONSession._get_save_path``: ``user_session``
    when both are set, ``session`` alone when ``user_id`` is empty.
    Concrete shape: ``{safe_user}_{safe_session}.jsonl``.
    """
    safe_sid = _safe_filename(session_id)
    safe_uid = _safe_filename(user_id) if user_id else ""
    if safe_uid:
        return f"{safe_uid}_{safe_sid}{LOG_SUFFIX}"
    return f"{safe_sid}{LOG_SUFFIX}"


def chat_log_path(
    workspace_dir: str | Path,
    session_id: str,
    user_id: str = "",
) -> Path:
    """Resolve the JSONL path for (session_id, user_id) under
    ``<workspace_dir>/chats/``."""
    return (
        Path(workspace_dir)
        / LOG_SUBDIR
        / chat_log_filename(
            session_id,
            user_id,
        )
    )


_MEDIA_BLOCK_TYPES = ("image", "video", "audio", "file")


def _signed_url_token(url: str) -> Optional[str]:
    """Extract the ``t=`` opaque token from a media-server signed URL,
    or ``None`` for non-signed URLs.

    Format mirrors :meth:`MediaServer.sign_url`'s return shape:
    ``{domain}/media?t={token}&exp={expires}&sig={sig}``.  Anything
    else is left alone — we only want to reverse-look-up tokens we
    minted.
    """
    if not url or "?t=" not in url and "&t=" not in url:
        return None
    if "/media?" not in url and "/media&" not in url:
        return None
    try:
        from urllib.parse import urlparse, parse_qs

        qs = parse_qs(urlparse(url).query)
        tok = qs.get("t", [None])[0]
        return tok or None
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _media_token_store_path() -> Path:
    """Resolve the media-server token-store JSON path.

    Mirrors ``MediaServer.__init__``'s default
    ``WORKING_DIR/media_token_store.json``.  Imported lazily so this
    module can be used in tests without a CoPaw config loaded.
    """
    from ..constant import WORKING_DIR

    return Path(WORKING_DIR).expanduser() / "media_token_store.json"


def _lookup_signed_token(token: str) -> Optional[str]:
    """Reverse-lookup a media-server token to its local file path.

    Reads ``WORKING_DIR/media_token_store.json`` (the same file
    ``MediaServer`` persists tokens to on every ``/sign`` call).
    Returns the local path when the token is known and the file
    still exists; ``None`` otherwise.

    Read-only — chat_log never writes the token store.  Best-effort:
    a corrupted / missing JSON returns ``None`` so callers fall back
    to the original URL.
    """
    if not token:
        return None
    try:
        store_path = _media_token_store_path()
        if not store_path.exists():
            return None
        with store_path.open("r", encoding="utf-8") as f:
            store = json.load(f)
        entry = store.get(token)
        if not entry:
            return None
        # Entry shape: [path, expires_ts]
        path = entry[0] if isinstance(entry, (list, tuple)) else entry
        if not isinstance(path, str):
            return None
        # Verify the file still exists — a stale token pointing at a
        # cleaned-up file is worse than no file_path at all.
        if not Path(path).is_file():
            return None
        return path
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _file_uri_to_path(url: str) -> Optional[str]:
    """Decode ``file:///<path>`` into the bare local path.  Returns
    ``None`` for non-``file://`` URLs."""
    if not url or not url.startswith("file://"):
        return None
    try:
        from urllib.request import url2pathname
        from urllib.parse import urlparse

        return url2pathname(urlparse(url).path)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _enrich_block_with_file_path(block: dict[str, Any]) -> None:
    """In-place: ensure media blocks carry ``source.file_path`` so the
    log survives signed-URL TTL expiry.

    Three sources of truth, in order:

    1. ``source.file_path`` already set — skip (someone upstream did it).
    2. ``source.url`` is a ``file://`` URI — decode the path verbatim.
    3. ``source.url`` is a media-server signed URL — pull the ``t``
       token, look it up against the on-disk token store.

    Anything else (third-party HTTPS URL, raw base64 with no on-disk
    file, malformed source) leaves the block untouched.  The log still
    contains the original ``source`` so a UI consumer can display the
    image; only the **recoverable on-restart** guarantee is what
    file_path adds.
    """
    if not isinstance(block, dict):
        return
    if block.get("type") not in _MEDIA_BLOCK_TYPES:
        return
    src = block.get("source")
    if not isinstance(src, dict):
        return
    if src.get("file_path"):
        return

    url = src.get("url") or ""
    if not isinstance(url, str):
        return

    fp = _file_uri_to_path(url)
    if fp is None:
        token = _signed_url_token(url)
        if token:
            fp = _lookup_signed_token(token)
    if fp:
        src["file_path"] = fp


def _enrich_msg_with_file_paths(msg_data: dict[str, Any]) -> None:
    """Apply :func:`_enrich_block_with_file_path` to every block in a
    serialised Msg dict.  No-op for messages with non-list content
    (plain string body)."""
    content = msg_data.get("content")
    if not isinstance(content, list):
        return
    for block in content:
        _enrich_block_with_file_path(block)


def _msg_to_dict(msg: Msg) -> dict[str, Any]:
    """Project a Msg to a plain dict, without media enrichment.

    Prefers :meth:`Msg.to_dict` when available (agentscope ≥ 0.x);
    falls back to a manual minimal projection for stand-in objects in
    tests.
    """
    if hasattr(msg, "to_dict") and callable(msg.to_dict):
        return msg.to_dict()
    return {
        "id": getattr(msg, "id", None),
        "name": getattr(msg, "name", None),
        "role": getattr(msg, "role", None),
        "content": getattr(msg, "content", None),
    }


def _serialise_msg(msg: Msg) -> dict[str, Any]:
    """Serialise a Msg to a dict the log can store as one JSON line.

    Post-processes media blocks via :func:`_enrich_msg_with_file_paths`
    so signed-URL-only blocks pick up a sibling ``source.file_path``
    pointing at the original local file.  This way a log entry stays
    recoverable past the signed URL's 24-hour TTL — restart-time
    reconcile (or UI replay) can fall back to the file path when the
    URL is dead.
    """
    data = _msg_to_dict(msg)
    _enrich_msg_with_file_paths(data)
    return data


def _block_key(block: Any, index: int, part: int = 0) -> str:
    """Identify a content block within its message, for a dict or a block
    object alike.

    agentscope 2.0 gives every block an ``id``; a tool result reuses its
    call's id, so the type is part of the key.  Blocks without an id (1.x
    lines, stand-ins in tests) fall back to their position within their
    part (see :meth:`ChatLogTracker.take_pending`).
    """
    if isinstance(block, dict):
        kind, bid = block.get("type"), block.get("id")
    else:
        kind, bid = getattr(block, "type", None), getattr(block, "id", None)
    if bid:
        return f"{kind}:{bid}"
    if part:
        return f"#{part}.{index}:{kind}"
    return f"#{index}:{kind}"


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()


# Key under which a message whose content is a plain string is tracked.
_STR_CONTENT_KEY = "#str"


def _keyed_blocks(
    data: dict[str, Any],
    part: int = 0,
) -> list[tuple[str, Any]]:
    content = data.get("content")
    if isinstance(content, list):
        return [(_block_key(b, i, part), b) for i, b in enumerate(content)]
    return [(_STR_CONTENT_KEY, content)]


def _positional_part(key: str) -> Optional[int]:
    """The part a position-keyed block key belongs to, else ``None``."""
    if not key.startswith("#") or key == _STR_CONTENT_KEY:
        return None
    where = key[1:].split(":", 1)[0]
    return int(where.split(".", 1)[0]) if "." in where else 0


def _replace_part(
    blocks: dict[str, Any],
    keyed: list[tuple[str, Any]],
    part: int,
) -> dict[str, Any]:
    """``blocks`` with one part's content replaced by ``keyed`` (a whole
    copy of that part), placed where the part's blocks were."""
    replaced = {key for key, _ in keyed}
    out: dict[str, Any] = {}
    placed = False
    for key, block in blocks.items():
        if _positional_part(key) == part or key in replaced:
            if not placed:
                out.update(keyed)
                placed = True
            continue
        out[key] = block
    if not placed:
        out.update(keyed)
    return out


def _is_run(seq: list[str], within: list[str]) -> bool:
    """Whether ``seq`` appears in ``within`` as a contiguous run."""
    n = len(seq)
    return any(within[i : i + n] == seq for i in range(len(within) - n + 1))


def _first_digest(content: Any) -> str:
    if isinstance(content, list):
        return _digest(content[0] if content else None)
    return _digest(content)


def _positional(content: Any) -> bool:
    """Whether some block of ``content`` is only identified by position."""
    if not isinstance(content, list):
        return True
    return any(_block_key(b, 0).startswith("#") for b in content)


class ChatLogTracker:
    """Remembers what the log already holds of each message, so a flush
    appends only the blocks that are new or changed.

    A reply is one message whose blocks keep growing, and several context
    messages can share an id (a reply that resumes after a mid-turn user
    message, compaction's split of a boundary message, tool-pair
    sanitising).  Re-appending whole messages whenever their length changed,
    keyed by id alone, rewrote every message of such a group on every flush
    — one WhatsApp group's log reached 2.6 GB, 97% of it repeated copies.

    Each context message is tracked as a part of its id (most ids have one)
    and its blocks by :func:`_block_key`, with the digest of the version
    last written, so same-id messages no longer overwrite each other and
    nothing unchanged is written again.  Each line carries its part.
    Readers merge the lines back with :func:`merge_entries`: the chat
    history shows one message per id, crash recovery keeps the parts apart.
    """

    def __init__(self) -> None:
        # (msg id, part) -> block key -> digest of the version last written.
        self._logged: dict[tuple[str, int], dict[str, str]] = {}
        # msg id -> next unused part number.
        self._next_part: dict[str, int] = {}
        # msg id -> part -> digest of its first block, for messages whose
        # blocks have no id (see :meth:`_assign_parts`).
        self._positional: dict[str, dict[int, str]] = {}
        # id(message object) -> (the object, its part) for the context of
        # the last pass; holding the object keeps its id unique.
        self._object_parts: dict[int, tuple[Any, int]] = {}
        # (msg id, part) -> block digests in order, last written, for parts
        # whose blocks are known only by position.
        self._positional_seq: dict[tuple[str, int], list[str]] = {}

    def _new_part(self, mid: str) -> int:
        part = self._next_part.get(mid, 0)
        self._next_part[mid] = part + 1
        return part

    def _best_logged_part(
        self,
        mid: str,
        blocks: list[tuple[str, Any, str]],
        taken: set[int],
    ) -> Optional[int]:
        """The unclaimed logged part of ``mid`` that ``blocks`` match best:
        most of the same blocks (a copy shares blocks with every part it was
        split from or copied into), then most of the same versions.
        """
        keys = {key for key, _, _ in blocks}
        best, best_score = None, None
        for part in range(self._next_part.get(mid, 0)):
            logged = self._logged.get((mid, part))
            if part in taken or not logged:
                continue
            overlap = len(keys & logged.keys())
            if not overlap:
                continue
            same = sum(1 for k, _, d in blocks if logged.get(k) == d)
            score = (overlap / len(keys | logged.keys()), same, part)
            if best_score is None or score > best_score:
                best, best_score = part, score
        return best

    def _assign_parts(self, items):
        """Which part of its same-id group each message is, stable across
        copies, trimming and edits of the context.

        ``items`` are (message, id, data, blocks) with ``blocks`` the keyed
        blocks and digests for a message whose blocks have ids, else None.
        A message object seen before keeps its part.  Otherwise a message
        whose blocks have ids takes the unclaimed logged part its blocks
        match best (a sanitised copy can share blocks with an earlier part),
        else a new one.  A message with blocks known only by position (1.x
        stand-ins, plain-string content) takes the unclaimed part whose
        first block matches its own, else an unclaimed part of its id (it
        was edited), else a new one.

        Parts only steer crash recovery, which reads the lines written after
        the last session save and skips ids already in memory; so a message
        restored from that save cannot be confused with an earlier part.
        """
        parts: list[int] = [0] * len(items)
        claimed: dict[str, set[int]] = {}
        unmatched = []
        for i, (msg, mid, data, blocks) in enumerate(items):
            taken = claimed.setdefault(mid, set())
            seen = self._object_parts.get(id(msg))
            if seen is not None and seen[0] is msg:
                parts[i] = seen[1]
            elif blocks is not None:
                part = self._best_logged_part(mid, blocks, taken)
                parts[i] = self._new_part(mid) if part is None else part
            else:
                first = _first_digest(data.get("content"))
                known_first = self._positional.setdefault(mid, {})
                part = next(
                    (
                        p
                        for p, d in sorted(known_first.items())
                        if d == first and p not in taken
                    ),
                    None,
                )
                if part is None:
                    unmatched.append((i, first))
                    continue
                parts[i] = part
            taken.add(parts[i])
        for i, first in unmatched:
            mid = items[i][1]
            taken = claimed[mid]
            known_first = self._positional[mid]
            part = next(
                (p for p in sorted(known_first) if p not in taken),
                None,
            )
            if part is None:
                part = self._new_part(mid)
            parts[i] = part
            taken.add(part)
            known_first[part] = first
        # Only the messages of this pass: what left the context is let go.
        self._object_parts = {}
        for (msg, mid, data, blocks), part in zip(items, parts):
            self._object_parts[id(msg)] = (msg, part)
            if blocks is None:
                self._positional.setdefault(mid, {})[part] = _first_digest(
                    data.get("content"),
                )
        return parts

    def _rows(self, msgs: list[Msg]):
        """Serialise ``msgs`` once: (id, data, part, [(key, block, digest)])."""
        items = []
        for msg in msgs:
            mid = getattr(msg, "id", None)
            if not mid:
                continue
            data = _msg_to_dict(msg)
            blocks = None
            if not _positional(data.get("content")):
                blocks = [
                    (key, block, _digest(block))
                    for key, block in _keyed_blocks(data)
                ]
            items.append((msg, mid, data, blocks))
        for (_, mid, data, blocks), part in zip(
            items,
            self._assign_parts(items),
        ):
            if blocks is None:
                blocks = [
                    (key, block, _digest(block))
                    for key, block in _keyed_blocks(data, part)
                ]
            yield mid, data, part, blocks

    def mark_logged(self, msgs: list[Msg]) -> None:
        """Treat ``msgs`` as already in the log (restored or reconciled),
        recording the version of each block so a later change is written.
        """
        for mid, _, part, blocks in self._rows(msgs):
            logged = self._logged.setdefault((mid, part), {})
            for key, _, digest in blocks:
                logged[key] = digest
            if any(key.startswith("#") for key, _, _ in blocks):
                self._positional_seq[(mid, part)] = [d for _, _, d in blocks]

    def take_pending(
        self,
        msgs: list[Msg],
    ) -> list[tuple[dict[str, Any], int]]:
        """Serialised messages to append for ``msgs``, newest state, each
        with its part among the context messages sharing its id (0 for
        most; see :meth:`_assign_parts`).

        Every block is compared with the version last written for its part,
        so an in-place edit (a tool call turning finished, coerced tool
        input, a value changing back) is caught even when its message did
        not grow.  A part the log has never seen is returned whole, so
        crash recovery can rebuild it even when it shares blocks with an
        earlier part; otherwise only its new or changed blocks, with the
        top-level fields.  Two copies of one block in different parts are
        each logged once, so they never take turns being rewritten.
        """
        out: list[tuple[dict[str, Any], int]] = []
        for mid, data, part, blocks in self._rows(msgs):
            if any(key.startswith("#") for key, _, _ in blocks):
                # Known only by position: a trimmed copy of what was written
                # (a run of it) adds nothing; anything else is written whole
                # and replaces the part's blocks on read.
                seq = [digest for _, _, digest in blocks]
                old = self._positional_seq.get((mid, part))
                if old is not None and _is_run(seq, old):
                    continue
                self._positional_seq[(mid, part)] = seq
                self._logged[(mid, part)] = {k: d for k, _, d in blocks}
                _enrich_msg_with_file_paths(data)
                out.append((data, part))
                continue
            logged = self._logged.get((mid, part))
            if logged is None:
                self._logged[(mid, part)] = {
                    key: digest for key, _, digest in blocks
                }
                _enrich_msg_with_file_paths(data)
                out.append((data, part))
                continue

            changed = []
            for key, block, digest in blocks:
                if logged.get(key) == digest:
                    continue
                logged[key] = digest
                changed.append(block)
            if not changed:
                continue
            data["content"] = changed
            _enrich_msg_with_file_paths(data)
            out.append((data, part))
        return out


def _deserialise_msg(data: dict[str, Any]) -> Msg:
    """Reconstruct a Msg from a serialised dict.

    Uses :meth:`Msg.from_dict` when present (the symmetric counterpart
    to ``to_dict``); otherwise builds a minimal Msg from the fields we
    know agentscope's ``__init__`` accepts.
    """
    if hasattr(Msg, "from_dict") and callable(getattr(Msg, "from_dict")):
        try:
            return Msg.from_dict(data)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    return Msg(
        name=data.get("name") or data.get("role") or "system",
        content=data.get("content") or [],
        role=data.get("role") or "system",
    )


def append_to_log(
    workspace_dir: str | Path,
    session_id: str,
    memories: Msg | list[Msg] | None,
    marks: Optional[Any] = None,
    user_id: str = "",
) -> None:
    """Append one or more Msg objects to ``<workspace>/chats/<chat_id>.jsonl``.

    Synchronous on purpose — JSON serialisation + a single ``write``
    is cheap, and putting it on a thread pool would re-introduce
    ordering bugs (two concurrent ``memory.add`` calls could land out
    of order in the log).  The file open mode is ``"a"`` so OS-level
    write atomicity holds for lines under PIPE_BUF (4KB on Linux);
    larger Msgs are still safe because we hold the file handle for
    the whole batch.

    HINT-marked messages are filtered out by the caller, not here —
    keeping that policy at the call site means a future caller that
    does want HINTs persisted (e.g. for debugging) doesn't have to
    fight a hard-coded filter.

    Best-effort: any exception is logged and swallowed.  The chat
    log is a recovery aid; failing to write must NEVER block the
    actual ``memory.add`` that already succeeded.
    """
    if memories is None:
        return
    msgs = memories if isinstance(memories, list) else [memories]
    msgs = [m for m in msgs if m is not None]
    if not msgs:
        return
    try:
        serialised = [_serialise_msg(m) for m in msgs]
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "chat_log: serialise failed for session=%s user=%s: %s",
            session_id,
            user_id,
            e,
        )
        return
    append_serialised(workspace_dir, session_id, serialised, marks, user_id)


def append_serialised(
    workspace_dir: str | Path,
    session_id: str,
    msg_dicts: list[dict[str, Any]],
    marks: Optional[Any] = None,
    user_id: str = "",
    parts: Optional[list[int]] = None,
) -> None:
    """Append already-serialised messages (whole, or the changed blocks
    :class:`ChatLogTracker` returns) as one line each.  ``parts`` gives each
    message's part among same-id context messages, stored so crash
    recovery can keep them apart.  Best-effort, like
    :func:`append_to_log`."""
    if not msg_dicts:
        return
    try:
        path = chat_log_path(workspace_dir, session_id, user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        # Normalise marks to a list[str] for the on-disk shape.
        mark_list: list[str]
        if marks is None:
            mark_list = []
        elif isinstance(marks, (list, tuple, set)):
            mark_list = [str(m) for m in marks]
        else:
            mark_list = [str(marks)]

        with path.open("a", encoding="utf-8") as f:
            for i, data in enumerate(msg_dicts):
                entry = {"ts": ts, "marks": mark_list, "msg": data}
                if parts is not None:
                    entry["part"] = parts[i]
                line = json.dumps(entry, ensure_ascii=False, default=str)
                f.write(line + "\n")
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "chat_log: append failed for session=%s user=%s: %s "
            "(memory.add already succeeded; UI may be missing this turn)",
            session_id,
            user_id,
            e,
        )


def read_log(
    workspace_dir: str | Path,
    session_id: str,
    user_id: str = "",
) -> list[dict[str, Any]]:
    """Read all entries for the given (session_id, user_id), oldest
    first.

    Returns a list of envelope dicts (each ``{"ts": ..., "marks":
    [...], "msg": {...}}``).  Skips malformed lines silently — a
    partial line from a half-written tail (process killed mid-write)
    must not blow up the whole reader.
    """
    path = chat_log_path(workspace_dir, session_id, user_id)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError as e:
        logger.warning(
            "chat_log: read failed for session=%s user=%s: %s",
            session_id,
            user_id,
            e,
        )
    return out


def _is_hint(entry: dict[str, Any]) -> bool:
    return "hint" in [str(m).lower() for m in entry.get("marks") or []]


def merge_entries(
    entries: list[dict[str, Any]],
    keep_parts: bool = False,
) -> list[dict[str, Any]]:
    """Fold log lines into one envelope per message id, oldest first.

    A message is logged whole the first time, then as lines carrying only
    its new or changed blocks (see :class:`ChatLogTracker`); older logs
    instead hold whole re-written copies, sometimes of different messages
    sharing an id.  Every line merges into its message by block key: a
    known block takes the newer version in place, a new one is appended,
    and blocks are never dropped, so the log keeps the whole conversation
    even after compaction or sanitising trimmed the live context.
    Top-level fields and the envelope's ``ts``/``marks`` come from the
    latest line.  A message keeps the position of its first line.
    HINT-marked lines are skipped.

    A reply that resumes after a mid-turn user message continues as a
    second context message with the same id.  The chat history shows the
    reply as one message; ``keep_parts`` instead keeps each part (the
    envelope's ``part``) separate at its own position, so crash recovery
    restores the context in the order the model saw it.  Lines from before
    parts were recorded take their order among the same-id lines of one
    write (one ``ts``): that writer wrote a group's messages in context
    order.

    Blocks without an id are keyed by position, so a line carrying them
    replaces its part's earlier position-keyed blocks rather than merging.
    """
    merged: dict[Any, dict[str, Any]] = {}
    blocks_by_id: dict[Any, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    legacy_seen: dict[tuple[Any, Any], int] = {}
    for entry in entries:
        if _is_hint(entry):
            continue
        data = entry.get("msg")
        if not isinstance(data, dict):
            continue
        mid = data.get("id")
        if not mid:
            out.append(entry)
            continue
        if "part" in entry:
            part = entry.get("part") or 0
        else:
            batch = (mid, entry.get("ts"))
            part = legacy_seen.get(batch, 0)
            legacy_seen[batch] = part + 1
        if keep_parts:
            mid = (mid, part)
        current = merged.get(mid)
        if current is None:
            current = {"msg": {}}
            merged[mid] = current
            blocks_by_id[mid] = {}
            out.append(current)
        current["ts"] = entry.get("ts")
        current["marks"] = entry.get("marks")
        current["msg"].update(data)
        content = data.get("content")
        blocks = blocks_by_id[mid]
        if isinstance(content, list):
            if _STR_CONTENT_KEY in blocks:
                blocks.clear()
            keyed = [
                (_block_key(block, i, part), block)
                for i, block in enumerate(content)
            ]
            if any(key.startswith("#") for key, _ in keyed):
                blocks = _replace_part(blocks, keyed, part)
                blocks_by_id[mid] = blocks
            else:
                for key, block in keyed:
                    blocks[key] = block
        else:
            blocks.clear()
            blocks[_STR_CONTENT_KEY] = content
    for mid, current in merged.items():
        blocks = blocks_by_id[mid]
        current["msg"]["content"] = (
            blocks[_STR_CONTENT_KEY]
            if _STR_CONTENT_KEY in blocks
            else list(blocks.values())
        )
    return out


# Bytes read per step when scanning a log backwards from its end.
_TAIL_CHUNK_BYTES = 1 << 20


def _lines_from_end(path: Path):
    """Yield the file's lines last first, reading it backwards in chunks."""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        rest = b""
        while pos > 0:
            step = min(_TAIL_CHUNK_BYTES, pos)
            pos -= step
            f.seek(pos)
            parts = (f.read(step) + rest).split(b"\n")
            rest = parts[0]
            for raw in reversed(parts[1:]):
                yield raw
        yield rest


def _read_log_after(
    workspace_dir: str | Path,
    session_id: str,
    watermark_iso: str,
    user_id: str = "",
) -> list[dict[str, Any]]:
    """Entries stamped after ``watermark_iso``, oldest first.

    The log only grows, by appends stamped with the time they were written,
    so the scan runs from the end and stops at the first entry at or before
    the watermark. Parsing the whole file instead cost a long-lived group
    chat (a 2.6 GB log) 16-27 s on the event loop at the start of every turn.
    """
    path = chat_log_path(workspace_dir, session_id, user_id)
    if not path.exists():
        return []
    newer: list[dict[str, Any]] = []
    try:
        for raw in _lines_from_end(path):
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            ts = entry.get("ts") or ""
            if ts and ts <= watermark_iso:
                break
            newer.append(entry)
    except OSError as e:
        logger.warning(
            "chat_log: tail read failed for session=%s user=%s: %s",
            session_id,
            user_id,
            e,
        )
    newer.reverse()
    return newer


def collect_unpersisted(
    workspace_dir: str | Path,
    session_id: str,
    session_json_path: Optional[str | Path],
    memory_msg_ids: set[str],
    user_id: str = "",
) -> list[Msg]:
    """Build the list of Msg objects in the log that haven't yet been
    persisted into ``session.json``.

    Watermark policy: the boundary between "persisted" and "lost in
    flight" is ``session.json``'s mtime.  Anything in the log whose
    ``ts`` is on-or-before that mtime was already part of a successful
    ``save_session_state`` call (or pre-dates it).  Anything strictly
    after that mtime was added by ``memory.add`` between the last
    save and the next process death.

    A second filter — ``msg.id not in memory_msg_ids`` — guards the
    case where ``session.json`` was just loaded back (so its msg ids
    *are* the current memory's ids) yet has the same mtime as a
    preceding log entry due to clock granularity.  Belt-and-braces.

    HINT-marked entries are skipped — they're transient nudges the
    parent ``ReActAgent`` would have ``delete_by_mark``-ed already.
    """
    watermark_iso: Optional[str] = None
    if session_json_path is not None:
        try:
            mtime = os.path.getmtime(str(session_json_path))
            watermark_iso = datetime.fromtimestamp(
                mtime,
                tz=timezone.utc,
            ).isoformat()
        except OSError:
            watermark_iso = None

    entries = (
        _read_log_after(workspace_dir, session_id, watermark_iso, user_id)
        if watermark_iso is not None
        else read_log(workspace_dir, session_id, user_id)
    )
    if not entries:
        return []
    if watermark_iso is not None:
        entries = [
            e
            for e in entries
            if not ((ts := e.get("ts")) and ts <= watermark_iso)
        ]

    unpersisted: list[Msg] = []
    # One Msg per context message: a message's later lines carry only its
    # new blocks, and the parts of a resumed reply stay in their order.
    for entry in merge_entries(entries, keep_parts=True):
        msg_data = entry.get("msg") or {}
        msg_id = msg_data.get("id")

        # Filter: already in memory
        if msg_id and msg_id in memory_msg_ids:
            continue

        try:
            unpersisted.append(_deserialise_msg(msg_data))
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.debug(
                "chat_log: skipping malformed entry for session=%s: %s",
                session_id,
                e,
            )
            continue

    return unpersisted
