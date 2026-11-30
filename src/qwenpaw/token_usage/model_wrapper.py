# -*- coding: utf-8 -*-
"""Model wrapper that records token usage from LLM responses."""

import hashlib
import logging
import os
from datetime import date, datetime, timezone
from typing import Any, AsyncGenerator, Literal

from agentscope.model import ChatModelBase
from agentscope.model._model_response import ChatResponse
from agentscope.model._model_usage import ChatUsage

from ..utils.model_response import safe_attr
from .buffer import _UsageEvent
from .counter import record_session_tokens
from .manager import _usage_agent_id, get_token_usage_manager

# AgentScope does not expose provider cache semantics through a public
# capability API. These prefixes therefore depend on its concrete adapter MRO
# module paths. Unknown or renamed paths intentionally fail closed so cache
# metrics disappear instead of being reported with an invalid denominator.
_CACHE_USAGE_MODEL_MODULES = (
    "agentscope.model._anthropic",
    "agentscope.model._dashscope",
    "agentscope.model._deepseek",
    "agentscope.model._gemini",
    "agentscope.model._moonshot",
    "agentscope.model._openai_chat",
    "agentscope.model._openai_response",
    "agentscope.model._xai",
)

# Provider-reported prompt tokens divided by AgentScope's byte estimate,
# learned per provider/model.  ``ChatModelBase.count_tokens`` guesses UTF-8
# bytes / 4; on code, logs, JSON and CJK text Gemini counted 1.44x that, so
# Scroll's 80% trigger was never reached before Gemini's 1,048,576-token
# limit and the DM failed instead of compacting (2026-10-17).  The ratio
# only ever scales the estimate up, and is learned only from requests big
# enough for it to mean something.
_TOKEN_RATIO_BY_MODEL: dict[str, float] = {}
_TOKEN_RATIO_MIN_ESTIMATE = 20_000
_TOKEN_RATIO_MAX = 3.0


def _cache_usage_metrics(
    model: Any,
    prompt_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
) -> tuple[bool, int]:
    """Return whether cache usage is supported and its input denominator."""
    modules = {
        cls.__module__
        for cls in type(model).__mro__
        if isinstance(getattr(cls, "__module__", None), str)
    }
    observed = any(
        module.startswith(prefix)
        for module in modules
        for prefix in _CACHE_USAGE_MODEL_MODULES
    )
    if not observed:
        return False, 0
    if any(
        module.startswith("agentscope.model._anthropic") for module in modules
    ):
        return (
            True,
            prompt_tokens + cache_read_tokens + cache_write_tokens,
        )
    if cache_read_tokens + cache_write_tokens > prompt_tokens:
        return False, 0
    return True, prompt_tokens


logger = logging.getLogger(__name__)


def _log_trailing_assistant_fingerprint(messages: list) -> None:
    """One INFO line per mid-turn model call: what of the in-progress
    assistant turn is actually inside the request.

    Evidence line for the repeated-message investigation: when the
    same text block appears N times in a turn, these lines show whether
    each pass's request really contained the earlier copies (model
    repeated despite seeing them) or they were missing (our pipeline
    dropped them). Quiet for single-pass turns — only fires when the
    trailing message is an assistant message that already carries text.
    """
    try:
        if not messages:
            return
        last = messages[-1]
        if getattr(last, "role", None) != "assistant":
            return
        content = getattr(last, "content", None) or []
        text_hashes: list[str] = []
        tool_pairs = 0
        for block in content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text = getattr(block, "text", "") or ""
                text_hashes.append(
                    hashlib.md5(text.encode("utf-8")).hexdigest()[:8],
                )
            elif btype == "tool_result":
                tool_pairs += 1
        if not text_hashes:
            return
        logger.info(
            "model-input fingerprint: msgs=%d trailing-assistant "
            "text_blocks=%d hashes=%s tool_pairs=%d",
            len(messages),
            len(text_hashes),
            ",".join(text_hashes),
            tool_pairs,
        )
    except Exception:
        pass


def _dump_wire_shape(
    provider_id: str,
    model_name: str,
    messages: list[dict],
    tools: list[dict] | None,
) -> None:
    """Log outgoing wire structure when ``COPAW_WIRE_DUMP`` is set.

    Logs role + block-type-only summary per message, plus tool count.
    Content text is omitted (could leak PII).  Designed to answer the
    question "did video_url survive into the actual API request?" — if
    a wire-dump line for the latest msg shows a ``video_url`` block,
    the formatter pipeline did its job; if not, the block was dropped
    somewhere upstream.
    """
    if not os.environ.get("COPAW_WIRE_DUMP"):
        return
    try:
        for i, m in enumerate(messages or []):
            role = m.get("role")
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for b in content:
                    if not isinstance(b, dict):
                        parts.append(type(b).__name__)
                        continue
                    btype = b.get("type")
                    if btype == "text":
                        # First 60 chars only — surface text markers like
                        # ``__QWENPAW_VID_*__`` that signal substitute fired
                        # without replace.
                        txt = str(b.get("text") or "")[:60]
                        parts.append(f"text:{txt!r}")
                    elif btype in ("image_url", "video_url"):
                        url = (
                            (b.get(btype) or {}).get("url", "")
                            if isinstance(b.get(btype), dict)
                            else ""
                        )
                        parts.append(f"{btype}:{url[:80]}")
                    else:
                        parts.append(str(btype))
                summary = f"blocks=[{', '.join(parts)}]"
            elif content is None:
                summary = "content=None"
            else:
                summary = (
                    f"content_type={type(content).__name__} "
                    f"len={len(str(content))} preview={str(content)[:60]!r}"
                )
            tool_calls = m.get("tool_calls") or []
            logger.info(
                "wire-dump[%s/%s] msg[%d] role=%s %s tool_calls=%d",
                provider_id,
                model_name,
                i,
                role,
                summary,
                len(tool_calls),
            )
        if tools:
            logger.info(
                "wire-dump[%s/%s] tools=%d",
                provider_id,
                model_name,
                len(tools),
            )
    except Exception as e:  # pragma: no cover - debug-only path
        logger.debug("wire-dump failed: %s", e)

    # COPAW_WIRE_DUMP_FULL=1 also writes the entire messages + tools
    # payload to a timestamped file under /tmp/copaw-wire/ so we can
    # diff it byte-by-byte against a known-good curl request.  Heavy
    # — only enable when actively debugging.
    if os.environ.get("COPAW_WIRE_DUMP_FULL"):
        try:
            import json
            import time
            import uuid

            dump_dir = "/tmp/copaw-wire"
            os.makedirs(dump_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d-%H%M%S")
            slug = uuid.uuid4().hex[:8]
            path = (
                f"{dump_dir}/{ts}-{provider_id.replace('/', '_')}-{slug}.json"
            )
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "provider_id": provider_id,
                        "model": model_name,
                        "messages": messages,
                        "tools": tools,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            logger.info(
                "wire-dump-full[%s/%s] → %s",
                provider_id,
                model_name,
                path,
            )
        except Exception as e:  # pragma: no cover
            logger.debug("wire-dump-full failed: %s", e)


def _extract_cache_tokens(metadata: Any) -> tuple[int, int]:
    """Pull (cache_creation, cache_read) token counts off a usage
    ``metadata`` payload that may follow either of two conventions:

    * **Anthropic dict** — written by
      :func:`qwenpaw.providers.anthropic_provider._inject_cache_metadata`
      with explicit ``cache_creation_input_tokens`` /
      ``cache_read_input_tokens`` keys.  Cache writes are billed
      separately and counted client-side.
    * **OpenAI CompletionUsage object** — set by agentscope's
      ``_openai_model`` parser to the raw upstream usage object, which
      exposes ``prompt_tokens_details.cached_tokens``.  OpenAI handles
      caching server-side, so there is no cache-write count to record.

    Returns ``(0, 0)`` for any other shape — silently no-ops on
    providers that have no caching telemetry, rather than crashing the
    recording hot path.
    """
    if metadata is None:
        return 0, 0
    if isinstance(metadata, dict):
        return (
            int(metadata.get("cache_creation_input_tokens", 0) or 0),
            int(metadata.get("cache_read_input_tokens", 0) or 0),
        )
    details = getattr(metadata, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", None)
        if cached:
            return 0, int(cached)
    return 0, 0


class TokenRecordingModelWrapper(ChatModelBase):
    """Wraps a ChatModelBase to record token usage on each call."""

    _usage_by_session: dict[str, dict[str, Any]] = {}

    def __init__(
        self,
        provider_id: str,
        model: ChatModelBase,
        compact_threshold: float | None = None,
    ) -> None:
        # agentscope 2.0 ChatModelBase requires credential/model/parameters.
        # Forward the wrapped model's own values so the base attributes stay
        # consistent (some downstream code reads ``self.model`` for logging).
        super().__init__(
            credential=getattr(model, "credential", None),
            model=getattr(model, "model", "unknown"),
            parameters=getattr(model, "parameters", None)
            or ChatModelBase.Parameters(),
            stream=getattr(model, "stream", True),
            context_size=getattr(model, "context_size", 32768),
        )
        self._model = model
        # AgentScope 2.0.6 consults ``agent.model.formatter`` before the
        # model call to validate incoming media blocks.  ChatModelBase does
        # not define that attribute itself, so transparent wrappers must
        # preserve the concrete provider model's formatter explicitly.
        formatter = getattr(model, "formatter", None)
        if formatter is not None:
            self.formatter = formatter
        self._provider_id = provider_id
        self._token_ratio_key = f"{provider_id}:{self.model}"
        # Auto-compaction threshold (fraction of the window) for the UI, or
        # None when compaction is disabled/unknown.
        self._compact_threshold = compact_threshold

    async def count_tokens(
        self,
        messages: list,
        tools: list[dict] | None = None,
    ) -> int:
        """The byte estimate, scaled by what this model actually reported."""
        estimate = await super().count_tokens(messages, tools)
        ratio = _TOKEN_RATIO_BY_MODEL.get(self._token_ratio_key, 1.0)
        return int(estimate * ratio + 0.5)

    async def _uncalibrated_estimate(
        self,
        messages: list,
        tools: list[dict] | None,
    ) -> int:
        try:
            return await super().count_tokens(messages, tools)
        except Exception:  # pylint: disable=broad-except
            return 0

    def _learn_token_ratio(self, estimate: int, actual: int) -> None:
        """Fold one request's reported prompt size into the ratio.

        A higher ratio is taken at once (undercounting is what breaks a
        request); a lower one only pulls the ratio down slowly, so a
        single text-light request does not undo it.
        """
        if estimate < _TOKEN_RATIO_MIN_ESTIMATE or actual <= 0:
            return
        observed = min(max(actual / estimate, 1.0), _TOKEN_RATIO_MAX)
        previous = _TOKEN_RATIO_BY_MODEL.get(self._token_ratio_key)
        if previous is None or observed > previous:
            _TOKEN_RATIO_BY_MODEL[self._token_ratio_key] = observed
        else:
            _TOKEN_RATIO_BY_MODEL[self._token_ratio_key] = (
                0.8 * previous + 0.2 * observed
            )

    @property
    def model_name(self) -> str:
        """1.x compat alias — agentscope 2.0 renamed ``model_name`` to
        ``model``.  Readers still on the old name include this class's own
        ``__call__`` wire-dump and ``model_factory``'s refusal-fallback
        gate (``getattr(wrapped_model, "model_name", "")``); without this
        the former raised AttributeError on EVERY wrapped model call
        (channels replied "Internal error") and the latter silently
        disabled the claude-fable refusal fallback.
        """
        return self.model

    @property
    def model_key(self) -> str:
        """Expose routing identity even without an outer retry wrapper."""
        return f"{self._provider_id}:{self.model}"

    @property
    def formatter(self) -> Any:
        """Expose the wrapped model's formatter to AgentScope."""
        return self._model.formatter

    @formatter.setter
    def formatter(self, value: Any) -> None:
        """Keep formatter updates synchronized with the wrapped model."""
        self._model.formatter = value

    def _record_usage(
        self,
        usage: ChatUsage | None,
        estimate: int = 0,
    ) -> None:
        """Enqueue a usage event synchronously — never blocks the caller."""
        if usage is None:
            return
        pt = max(int(getattr(usage, "input_tokens", 0) or 0), 0)
        ct = max(int(getattr(usage, "output_tokens", 0) or 0), 0)
        cache_read = max(
            int(getattr(usage, "cache_input_tokens", 0) or 0),
            0,
        )
        cache_write = max(
            int(
                getattr(usage, "cache_creation_input_tokens", 0) or 0,
            ),
            0,
        )
        # Fork models report cache counts on ``usage.metadata`` instead of
        # the ChatUsage attributes: the Anthropic dict written by
        # ``ClaudeOAuthChatModel``, or the OpenAI ``CompletionUsage``
        # object agentscope's parser stashes there for codex-oauth /
        # openai-compat providers.  Use it when the attributes are empty.
        metadata = getattr(usage, "metadata", None)
        from_metadata = False
        if cache_read <= 0 and cache_write <= 0:
            meta_write, meta_read = _extract_cache_tokens(metadata)
            if meta_read > 0 or meta_write > 0:
                cache_read, cache_write = meta_read, meta_write
                from_metadata = True
        if pt <= 0 and ct <= 0 and cache_read <= 0 and cache_write <= 0:
            return
        cache_observed, cache_eligible = _cache_usage_metrics(
            self._model,
            pt,
            cache_read,
            cache_write,
        )
        if from_metadata and not cache_observed:
            # The adapter demonstrably reports cache usage even though its
            # class is not on upstream's allow-list.  Anthropic-shaped
            # metadata excludes cached input from ``input_tokens``; the
            # OpenAI shape includes it.
            cache_observed = True
            cache_eligible = (
                pt + cache_read + cache_write
                if isinstance(metadata, dict)
                else max(pt, cache_read)
            )
        # Checked last: an adapter that parsed the raw wire usage and found
        # no cache counters says so explicitly, and that verdict outranks
        # both the class allow-list and the inference above.
        if (
            isinstance(metadata, dict)
            and metadata.get(f"cache_usage_observed") is False
        ):
            cache_observed = False
            cache_eligible = 0
        if not cache_observed:
            cache_read = 0
            cache_write = 0
        self._learn_token_ratio(
            estimate,
            cache_eligible if cache_observed else pt,
        )

        event = _UsageEvent(
            provider_id=self._provider_id,
            model_name=self.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            date_str=date.today().isoformat(),
            now_iso=datetime.now(tz=timezone.utc).isoformat(
                timespec="seconds",
            ),
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_eligible_input_tokens=cache_eligible,
            cache_observed=cache_observed,
            agent_id=_usage_agent_id(),
        )
        # Fire-and-forget: synchronous put_nowait, ~100 ns, no await needed.
        get_token_usage_manager().enqueue(event)

        usage_data = {
            "provider_id": self._provider_id,
            "model_name": self.model,
            "prompt_tokens": pt,
            "last_prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "cache_eligible_input_tokens": cache_eligible,
            "cache_observed": cache_observed,
            "cache_hit_rate": (
                cache_read / cache_eligible * 100
                if cache_eligible > 0
                else None
            ),
            # Context window of the wrapped model, so the UI can show how full
            # the *current* context is (prompt_tokens / context_size), distinct
            # from the cumulative session totals. 0 = unknown.
            "context_size": int(getattr(self._model, "context_size", 0) or 0),
            # Auto-compaction threshold (fraction of the window) so the UI can
            # mark where context gets evicted. None = disabled/unknown.
            "compact_threshold": self._compact_threshold,
        }
        self._store_usage(usage_data)

    @classmethod
    def peek_usage_for_session(cls, session_id: str) -> dict[str, Any] | None:
        """Read the latest cumulative snapshot without consuming it."""
        return cls._usage_by_session.get(session_id)

    @classmethod
    def pop_usage_for_session(cls, session_id: str) -> dict[str, Any] | None:
        return cls._usage_by_session.pop(session_id, None)

    def _store_usage(self, usage: dict[str, Any] | None) -> None:
        from ..app.agent_context import get_current_session_id

        session_id = get_current_session_id()
        if session_id and usage:
            record_session_tokens(session_id, int(usage[f"total_tokens"]))
            previous = TokenRecordingModelWrapper._usage_by_session.get(
                session_id,
            )
            if previous is None:
                TokenRecordingModelWrapper._usage_by_session[
                    session_id
                ] = usage
                return
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "cache_eligible_input_tokens",
            ):
                usage[key] = int(previous.get(key, 0) or 0) + int(
                    usage.get(key, 0) or 0,
                )
            usage["total_tokens"] = (
                usage["prompt_tokens"] + usage["completion_tokens"]
            )
            usage["cache_observed"] = bool(
                previous.get("cache_observed", False)
                or usage.get("cache_observed", False),
            )
            cache_eligible = usage["cache_eligible_input_tokens"]
            usage["cache_hit_rate"] = (
                usage["cache_read_tokens"] / cache_eligible * 100
                if cache_eligible > 0
                else None
            )
            TokenRecordingModelWrapper._usage_by_session[session_id] = usage

    async def generate_structured_output(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        result = await self._model.generate_structured_output(*args, **kwargs)
        self._record_usage(safe_attr(result, "usage"))
        return result

    async def __call__(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: Literal["auto", "none", "required"] | str | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        # agentscope 2.0 routes structured output through
        # ``generate_structured_output`` instead of a ``__call__`` kwarg, and
        # provider SDKs (anthropic, openai) reject unknown kwargs. Drop the
        # 1.x ``structured_model`` if a caller still passes it.
        kwargs.pop("structured_model", None)

        # Fix: Omit tool_choice="auto" for vLLM compatibility
        # vLLM without --enable-auto-tool-choice will reject requests when
        # tool_choice="auto" is present, even if tools are provided.
        # By omitting tool_choice when it's "auto", we bypass the check
        # while keeping tools available for correct tool calling behavior.
        if tool_choice == "auto":
            tool_choice = None

        _dump_wire_shape(
            self._provider_id,
            self.model_name,
            messages,
            tools,
        )
        _log_trailing_assistant_fingerprint(messages)
        estimate = await self._uncalibrated_estimate(messages, tools)

        result = await self._model(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )

        if isinstance(result, AsyncGenerator):
            return self._wrap_stream(result, estimate)
        self._record_usage(safe_attr(result, "usage"), estimate)
        return result

    async def _wrap_stream(
        self,
        stream: AsyncGenerator[ChatResponse, None],
        estimate: int = 0,
    ) -> AsyncGenerator[ChatResponse, None]:
        last_usage: ChatUsage | None = None
        try:
            async for chunk in stream:
                usage = safe_attr(chunk, "usage")
                if usage is not None:
                    last_usage = usage
                yield chunk
        finally:
            await stream.aclose()
            self._record_usage(last_usage, estimate)
