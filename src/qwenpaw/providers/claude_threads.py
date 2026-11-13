# -*- coding: utf-8 -*-
"""Message threads (beta ``message-threads-2026-08-12``) for Claude OAuth.

A thread keeps a conversation on Anthropic's side for a short time.  The
first request sends everything and adds ``thread: {"type": "create"}``;
each later request sends only the messages added since the previous
response, plus ``thread: {"type": "continue", "previous_message_id": id}``
and *no* ``system`` / ``tools``.  Requests shrink from the whole history
to the newest turn, which cuts upload time and time to first token on
long agent loops.  Token usage and quota are unchanged.

CoPaw's agent loop re-formats the full history on every call, so this
module decides per request whether it may continue: the history it is
about to send must be byte-identical to what it sent last time, followed
by the reply it got back, followed by new messages — with the same fixed
fields (system, tools, model, thinking, betas, …).  Anything else (a
compaction, a trimmed tool result, a rewritten reply, a new system
prompt) starts a new thread with the full conversation, which is exactly
what a request without threads would have sent.

Server-side rules this follows (see
platform.claude.com/docs/en/build-with-claude/message-threads):

* a thread expires 5 minutes after the last stored response; each
  response id can be continued once; the latest one only;
* ``system`` / ``tools`` only on create; fixed fields identical on every
  request; at most 4 ``cache_control`` breakpoints per request;
* refusals, fallback-model replies and tool calls cut by ``max_tokens``
  are not stored; replaying the full conversation is always safe;
* a continue that still gets ``thread_not_found`` right after a replay
  means the API might not be able to store that conversation (a very
  large one, say): send it without a thread.

Set ``QWENPAW_CLAUDE_MESSAGE_THREADS=0`` to turn threads off.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

THREADS_BETA = "message-threads-2026-08-12"

# The server drops a thread 5 minutes after its last stored response.
# Continuing an expired one only costs a fast 404 and a replay, but
# stopping a little early avoids that round trip.
LOCAL_TTL_S = 280.0

# A model is taken off threads for this long after the API says the
# request shape or the organisation cannot use them.
DISABLE_S = 30 * 60.0

# A conversation the API did not keep even after a replay goes out
# without a thread for this long after its latest request.
UNSTORABLE_TTL_S = 60 * 60.0

MAX_STATES = 256

# Prompt-cache marker used on every thread request.  The top-level
# ``cache_control`` is a fixed field, so it must be the same value on
# every request of a thread.  One hour: CoPaw's chats have long gaps
# between turns, and a 1h cache also keeps the replay after a thread
# expires cheap.
CACHE_CONTROL: dict[str, str] = {"type": "ephemeral", "ttl": "1h"}

# Errors on a continue request that a full replay fixes.
REPLAY_ERROR_CODES = frozenset(
    {
        "thread_not_found",
        "thread_already_continued",
        "thread_continue_in_flight",
        "thread_fingerprint_mismatch",
    },
)
UNSUPPORTED_ERROR_CODE = "thread_unsupported_request"

# Fields that must match on every request of a thread (create-only
# ``system`` / ``tools`` included: changing either needs a new thread).
_FIXED_FIELDS = (
    "model",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "mcp_servers",
    "context_management",
    "output_config",
    "container",
    "fallbacks",
)

_UNCACHEABLE = frozenset({"thinking", "redacted_thinking"})
_STORABLE_STOP_REASONS = frozenset(
    {"end_turn", "tool_use", "stop_sequence", "max_tokens"},
)
_OFF_VALUES = frozenset({"0", "false", "off", "no"})


def _now() -> float:
    return time.monotonic()


def threads_enabled() -> bool:
    raw = os.environ.get("QWENPAW_CLAUDE_MESSAGE_THREADS", "")
    return raw.strip().lower() not in _OFF_VALUES


# ------------------------------------------------------------------ #
# Canonical hashing                                                   #
# ------------------------------------------------------------------ #


def _strip_cache_control(value: Any) -> Any:
    """Deep copy of *value* without any ``cache_control`` keys."""
    if isinstance(value, dict):
        return {
            k: _strip_cache_control(v)
            for k, v in value.items()
            if k != "cache_control"
        }
    if isinstance(value, list):
        return [_strip_cache_control(v) for v in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _chain(per_message: list[str]) -> list[str]:
    """``chain[k]`` identifies the first *k* messages."""
    out = [_digest("")]
    for d in per_message:
        out.append(_digest(out[-1] + d))
    return out


def _split_betas(raw: str) -> list[str]:
    return [b.strip() for b in (raw or "").split(",") if b.strip()]


def _merged_betas(base_betas: str, call_kwargs: dict) -> list[str]:
    headers = call_kwargs.get("extra_headers") or {}
    extra = ""
    for key, value in headers.items():
        if key.lower() == "anthropic-beta":
            extra = value
    betas: list[str] = []
    for beta in [
        *_split_betas(base_betas),
        *_split_betas(extra),
        THREADS_BETA,
    ]:
        if beta not in betas:
            betas.append(beta)
    return betas


def _fingerprint(call_kwargs: dict, betas: list[str]) -> dict[str, str]:
    fp = {
        name: _digest(_canonical(_strip_cache_control(call_kwargs.get(name))))
        for name in _FIXED_FIELDS
    }
    extra_body = {
        k: v
        for k, v in (call_kwargs.get("extra_body") or {}).items()
        if k != "thread"
    }
    fp["extra_body"] = _digest(_canonical(extra_body))
    fp["betas"] = _digest(_canonical(sorted(betas)))
    return fp


# ------------------------------------------------------------------ #
# Reply signature                                                     #
# ------------------------------------------------------------------ #


def _field(block: Any, name: str) -> Any:
    if isinstance(block, dict):
        return block.get(name)
    return getattr(block, name, None)


def _tool_input(raw: Any) -> Any:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def _signature(blocks: Any) -> str:
    """What must survive CoPaw's round trip of a reply: its visible text
    and its tool calls.  Thinking blocks are left out — the server keeps
    its own copy with signatures."""
    if isinstance(blocks, str):
        blocks = [{"type": "text", "text": blocks}]
    texts: list[str] = []
    tools: list[list[Any]] = []
    for block in blocks or []:
        btype = _field(block, "type")
        if btype == "text":
            texts.append(_field(block, "text") or "")
        elif btype == "tool_use":
            tools.append(
                [
                    _field(block, "id"),
                    _field(block, "name"),
                    _tool_input(_field(block, "input")),
                ],
            )
    return _digest(_canonical(["".join(texts).strip(), tools]))


# ------------------------------------------------------------------ #
# State store                                                         #
# ------------------------------------------------------------------ #


@dataclass
class ThreadState:
    response_id: str
    fingerprint: dict[str, str]
    signature: str
    expires_at: float
    # Recorded from a replay: if continuing it fails with
    # ``thread_not_found`` again, the API did not keep the conversation.
    replayed: bool = False


class ThreadStore:
    """Continuable responses, keyed by the digest of the request
    messages that produced them.  Process-wide: model instances come and
    go, the conversation (and its digest) does not."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: "OrderedDict[str, ThreadState]" = OrderedDict()
        self._recent: deque[tuple[str, ...]] = deque(maxlen=32)
        self._disabled: dict[str, float] = {}
        self._unstorable: "OrderedDict[str, float]" = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._states.clear()
            self._recent.clear()
            self._disabled.clear()
            self._unstorable.clear()

    def put(
        self,
        key: str,
        state: ThreadState,
        message_digests: tuple[str, ...],
    ) -> None:
        with self._lock:
            self._states[key] = state
            self._states.move_to_end(key)
            while len(self._states) > MAX_STATES:
                self._states.popitem(last=False)
            self._recent.append(message_digests)

    def claim(
        self,
        key: str,
        fingerprint: dict[str, str],
    ) -> tuple[Optional[ThreadState], str]:
        """Take the state for *key* if this request may continue it.

        A request whose fixed fields differ (a summary call on the same
        history, say) leaves the state for the conversation it belongs to.
        """
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return None, ""
            if state.expires_at <= _now():
                del self._states[key]
                return None, "expired"
            changed = sorted(
                name
                for name, value in fingerprint.items()
                if state.fingerprint.get(name) != value
            )
            if changed:
                return None, "fields changed: " + ",".join(changed)
            del self._states[key]
            return state, ""

    def diagnose(self, message_digests: list[str]) -> str:
        """Why no state matched: how far this history agrees with the
        closest recently recorded one."""
        best = 0
        best_len = 0
        with self._lock:
            recent = list(self._recent)
        for seen in recent:
            n = 0
            for a, b in zip(seen, message_digests):
                if a != b:
                    break
                n += 1
            if n > best:
                best, best_len = n, len(seen)
        if best == 0:
            return "new conversation"
        if best >= best_len:
            return "no continuable reply"
        return f"history changed at message {best + 1} of {best_len}"

    def mark_unstorable(self, key: str) -> None:
        """Send the conversation whose request was *key*, and every later
        turn of it, without a thread."""
        with self._lock:
            self._unstorable[key] = _now() + UNSTORABLE_TTL_S
            self._unstorable.move_to_end(key)
            while len(self._unstorable) > MAX_STATES:
                self._unstorable.popitem(last=False)

    def is_unstorable(self, chain: list[str]) -> bool:
        """Whether a marked request is a prefix of this one.  A match
        keeps the mark alive while the conversation goes on."""
        with self._lock:
            if not self._unstorable:
                return False
            now = _now()
            for key in chain:
                until = self._unstorable.get(key)
                if until is None:
                    continue
                if until <= now:
                    del self._unstorable[key]
                    continue
                self._unstorable[key] = now + UNSTORABLE_TTL_S
                self._unstorable.move_to_end(key)
                return True
            return False

    def disable(self, model: Any) -> None:
        with self._lock:
            self._disabled[str(model)] = _now() + DISABLE_S

    def is_disabled(self, model: Any) -> bool:
        with self._lock:
            until = self._disabled.get(str(model))
            if until is None:
                return False
            if until <= _now():
                del self._disabled[str(model)]
                return False
            return True


STORE = ThreadStore()


# ------------------------------------------------------------------ #
# Cache breakpoints                                                   #
# ------------------------------------------------------------------ #


def _as_blocks(content: Any) -> Any:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content


def _mark_block(msg: dict, *, last: bool) -> dict:
    content = _as_blocks(msg.get("content"))
    if not isinstance(content, list) or not content:
        return msg
    order = range(len(content) - 1, -1, -1) if last else range(len(content))
    for idx in order:
        block = content[idx]
        if not isinstance(block, dict):
            return msg
        if block.get("type") in _UNCACHEABLE:
            continue
        new_content = list(content)
        new_content[idx] = {**block, "cache_control": dict(CACHE_CONTROL)}
        return {**msg, "content": new_content}
    return msg


def _cacheable_blocks(messages: list[dict]) -> int:
    n = 0
    for msg in messages:
        content = _as_blocks(msg.get("content"))
        if isinstance(content, list):
            n += sum(
                1
                for b in content
                if isinstance(b, dict) and b.get("type") not in _UNCACHEABLE
            )
    return n


def _mark_last(blocks: list) -> list:
    for idx in range(len(blocks) - 1, -1, -1):
        block = blocks[idx]
        if isinstance(block, dict) and block.get("type") not in _UNCACHEABLE:
            out = list(blocks)
            out[idx] = {**block, "cache_control": dict(CACHE_CONTROL)}
            return out
    return blocks


# ------------------------------------------------------------------ #
# Planning                                                            #
# ------------------------------------------------------------------ #


@dataclass
class ThreadPlan:
    mode: str  # "create" | "continue"
    kwargs: dict
    reason: str
    model: Any
    request_key: str
    message_digests: tuple[str, ...]
    fingerprint: dict[str, str]
    sent_messages: int
    total_messages: int
    sent_bytes: int
    total_bytes: int
    replayed: bool = False  # a create replaying a failed continue
    after_replay: bool = False  # a continue from a replay's reply
    _source: dict = field(repr=False, default_factory=dict)
    _clean_messages: list = field(repr=False, default_factory=list)
    _betas: list = field(repr=False, default_factory=list)

    def replay(self, reason: str) -> "ThreadPlan":
        """The same request as a full ``create``."""
        plan = _build_plan(
            self._source,
            self._clean_messages,
            list(self.message_digests),
            self.fingerprint,
            self._betas,
            None,
            0,
            reason,
            self.total_bytes,
            [],
        )
        plan.replayed = True
        return plan

    def not_kept(self, code: Optional[str]) -> bool:
        """Whether *code* on this request means the API did not keep the
        conversation: ``thread_not_found`` on the first continue after a
        replay.  Replaying again would only fail the same way."""
        return (
            self.mode == "continue"
            and self.after_replay
            and code == "thread_not_found"
        )

    def recorder(self) -> "TurnRecorder":
        return TurnRecorder(self)

    def log(self) -> None:
        if self.mode == "continue":
            logger.info(
                "Claude thread continue: sent %d of %d messages "
                "(~%d KB of ~%d KB)",
                self.sent_messages,
                self.total_messages,
                self.sent_bytes // 1024,
                self.total_bytes // 1024,
            )
        else:
            logger.info(
                "Claude thread create (%s): %d messages (~%d KB)",
                self.reason,
                self.total_messages,
                self.total_bytes // 1024,
            )


def plan_request(
    call_kwargs: dict,
    *,
    base_betas: str,
    store: Optional[ThreadStore] = None,
) -> Optional[ThreadPlan]:
    """Work out the thread request for *call_kwargs*.

    Returns ``None`` when threads are off for this request — the caller
    then sends it exactly as before.  Never mutates *call_kwargs*.
    """
    store = store or STORE
    if not threads_enabled():
        return None
    model = call_kwargs.get("model")
    if store.is_disabled(model):
        return None
    messages = call_kwargs.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    if not all(isinstance(m, dict) for m in messages):
        return None

    clean = [_strip_cache_control(m) for m in messages]
    texts = [_canonical(m) for m in clean]
    per_message = [_digest(t) for t in texts]
    sizes = [len(t) for t in texts]
    chain = _chain(per_message)
    if store.is_unstorable(chain):
        logger.info(
            "Claude thread off for this conversation (not kept by the "
            "API): %d messages (~%d KB)",
            len(clean),
            sum(sizes) // 1024,
        )
        return None
    betas = _merged_betas(base_betas, call_kwargs)
    fingerprint = _fingerprint(call_kwargs, betas)

    last_assistant = None
    for idx in range(len(clean) - 1, -1, -1):
        if clean[idx].get("role") == "assistant":
            last_assistant = idx
            break

    state: Optional[ThreadState] = None
    reason = ""
    if last_assistant is None:
        reason = "new conversation"
    elif (
        last_assistant + 1 >= len(clean)
        or clean[last_assistant + 1].get("role") != "user"
    ):
        reason = "no new user turn"
    else:
        state, reason = store.claim(chain[last_assistant], fingerprint)
        if state is not None and state.signature != _signature(
            clean[last_assistant].get("content"),
        ):
            state, reason = None, "reply changed locally"
        if state is None and not reason:
            reason = store.diagnose(per_message)

    split = (
        last_assistant + 1
        if state is not None and last_assistant is not None
        else 0
    )
    # ``system`` / ``tools`` ride only on a create, so they count toward
    # the full request size but never toward a continue's.
    fixed_bytes = sum(
        len(_canonical(call_kwargs.get(name) or []))
        for name in ("system", "tools")
    )
    plan = _build_plan(
        call_kwargs,
        clean,
        per_message,
        fingerprint,
        betas,
        state,
        split,
        reason,
        sum(sizes) + fixed_bytes,
        sizes,
        chain_key=chain[-1],
    )
    plan.after_replay = state is not None and state.replayed
    return plan


def _build_plan(
    source: dict,
    clean: list,
    per_message: list[str],
    fingerprint: dict[str, str],
    betas: list[str],
    state: Optional[ThreadState],
    split: int,
    reason: str,
    total_bytes: int,
    sizes: list[int],
    chain_key: Optional[str] = None,
) -> ThreadPlan:
    kw = {
        k: v
        for k, v in source.items()
        if k not in ("messages", "system", "tools")
    }
    headers = {
        k: v
        for k, v in (source.get("extra_headers") or {}).items()
        if k.lower() != "anthropic-beta"
    }
    headers["anthropic-beta"] = ",".join(betas)
    kw["extra_headers"] = headers
    kw["cache_control"] = dict(CACHE_CONTROL)
    extra_body = dict(source.get("extra_body") or {})

    if state is None:
        tools = _strip_cache_control(source.get("tools"))
        if isinstance(tools, list) and tools:
            kw["tools"] = _mark_last(tools)
        system = _strip_cache_control(source.get("system"))
        if isinstance(system, list) and len(system) >= 2:
            # A lone block is the OAuth identity preamble, validated
            # byte-for-byte: leave it untagged (see _add_cache_breakpoints).
            system = _mark_last(system)
        if system is not None:
            kw["system"] = system
        msgs = copy.deepcopy(clean)
        # Rolling anchor on the reply before the newest turn; the
        # top-level cache_control covers the newest block itself.
        if len(msgs) >= 2:
            msgs[-2] = _mark_block(msgs[-2], last=True)
        extra_body["thread"] = {"type": "create"}
        mode = "create"
    else:
        msgs = copy.deepcopy(clean[split:])
        # Anchor right after the stored reply, so the cache lookback
        # from it reaches the previous request's breakpoint even when
        # the new turn carries many blocks.
        if _cacheable_blocks(msgs) >= 2:
            msgs[0] = _mark_block(msgs[0], last=False)
        extra_body["thread"] = {
            "type": "continue",
            "previous_message_id": state.response_id,
        }
        mode = "continue"
    kw["messages"] = msgs
    kw["extra_body"] = extra_body

    if chain_key is None:
        chain_key = _chain(per_message)[-1]
    sent_bytes = total_bytes if state is None else sum(sizes[split:])
    return ThreadPlan(
        mode=mode,
        kwargs=kw,
        reason=reason,
        model=source.get("model"),
        request_key=chain_key,
        message_digests=tuple(per_message),
        fingerprint=fingerprint,
        sent_messages=len(msgs),
        total_messages=len(clean),
        sent_bytes=sent_bytes,
        total_bytes=total_bytes,
        _source=source,
        _clean_messages=clean,
        _betas=betas,
    )


# ------------------------------------------------------------------ #
# Recording replies                                                   #
# ------------------------------------------------------------------ #


class TurnRecorder:
    """Records the reply to a thread request so the next request can
    continue from it.  Only a reply the API stores is recorded."""

    def __init__(self, plan: ThreadPlan, store: Optional[ThreadStore] = None):
        self._plan = plan
        self._store = store or STORE
        self._id: Optional[str] = None
        self._model: Optional[str] = None
        self._stop_reason: Optional[str] = None
        self._blocks: dict[int, dict] = {}

    # Streaming ---------------------------------------------------- #

    def observe(self, event: Any) -> None:
        try:
            self._observe(event)
        except Exception:  # pragma: no cover - never break the stream
            logger.debug("thread recorder: bad event", exc_info=True)

    def _observe(self, event: Any) -> None:
        etype = getattr(event, "type", None)
        if etype == "message_start":
            msg = getattr(event, "message", None)
            self._id = getattr(msg, "id", None)
            self._model = getattr(msg, "model", None)
        elif etype == "content_block_start":
            block = getattr(event, "content_block", None)
            btype = getattr(block, "type", None)
            entry: dict = {"type": btype}
            if btype == "text":
                entry["text"] = getattr(block, "text", "") or ""
            elif btype == "tool_use":
                entry["id"] = getattr(block, "id", None)
                entry["name"] = getattr(block, "name", None)
                entry["json"] = ""
            self._blocks[getattr(event, "index", len(self._blocks))] = entry
        elif etype == "content_block_delta":
            entry = self._blocks.get(getattr(event, "index", -1))
            delta = getattr(event, "delta", None)
            if entry is None or delta is None:
                return
            dtype = getattr(delta, "type", None)
            if dtype == "text_delta":
                entry["text"] = entry.get("text", "") + (
                    getattr(delta, "text", "") or ""
                )
            elif dtype == "input_json_delta":
                entry["json"] = entry.get("json", "") + (
                    getattr(delta, "partial_json", "") or ""
                )
        elif etype == "message_delta":
            delta = getattr(event, "delta", None)
            stop = getattr(delta, "stop_reason", None)
            if stop:
                self._stop_reason = stop
        elif etype == "message_stop":
            blocks = []
            for idx in sorted(self._blocks):
                entry = dict(self._blocks[idx])
                if entry.get("type") == "tool_use":
                    entry["input"] = _tool_input(entry.pop("json", ""))
                blocks.append(entry)
            self._record(self._id, self._model, self._stop_reason, blocks)

    # Non-streaming ------------------------------------------------ #

    def finish_message(self, message: Any) -> None:
        try:
            self._record(
                getattr(message, "id", None),
                getattr(message, "model", None),
                getattr(message, "stop_reason", None),
                list(getattr(message, "content", None) or []),
            )
        except Exception:  # pragma: no cover - never break the call
            logger.debug("thread recorder: bad message", exc_info=True)

    # Shared ------------------------------------------------------- #

    def _record(
        self,
        response_id: Optional[str],
        model: Optional[str],
        stop_reason: Optional[str],
        blocks: list,
    ) -> None:
        if not isinstance(response_id, str) or not response_id:
            return
        if stop_reason not in _STORABLE_STOP_REASONS:
            return  # refusal, pause_turn, unknown: not continued
        if (
            stop_reason == "max_tokens"
            and blocks
            and _field(blocks[-1], "type") == "tool_use"
        ):
            return  # the API does not store a cut-off tool call
        requested = self._plan.model
        if requested and model and model != requested:
            return  # a fallback model wrote it; the API does not store it
        self._store.put(
            self._plan.request_key,
            ThreadState(
                response_id=response_id,
                fingerprint=self._plan.fingerprint,
                signature=_signature(blocks),
                expires_at=_now() + LOCAL_TTL_S,
                replayed=self._plan.replayed,
            ),
            self._plan.message_digests,
        )


# ------------------------------------------------------------------ #
# Errors                                                              #
# ------------------------------------------------------------------ #


def thread_error_code(exc: BaseException) -> Optional[str]:
    """``error.details.error_code`` of an Anthropic API error, if any."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    error = body.get("error", body)
    if not isinstance(error, dict):
        return None
    details = error.get("details")
    if not isinstance(details, dict):
        return None
    code = details.get("error_code")
    return code if isinstance(code, str) else None
