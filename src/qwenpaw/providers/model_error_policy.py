# -*- coding: utf-8 -*-
"""Shared error classification for retries, checks, and model fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import anthropic
import httpx
import openai

from .error_utils import extract_status_code, is_request_body_too_large

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})

ModelErrorKind = Literal[
    "authentication",
    "bad_request",
    "context_overflow",
    "request_body_overflow",
    "content_safety",
    "model_not_found",
    "rate_limited",
    "transient",
    "unknown",
]

_SDK_RATE_LIMIT_ERRORS = (
    openai.RateLimitError,
    anthropic.RateLimitError,
)
_SDK_TRANSIENT_ERRORS = (
    httpx.NetworkError,
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.InternalServerError,
)


# xAI / OpenAI vision 400s that are fetch-side transients, not bad prompts.
# Logged as ``Client specified an invalid argument`` +
# ``image_download_interrupted`` — Copaw used to treat these as permanent
# BadRequest and log ``exhausted all 1 attempt``.
TRANSIENT_MEDIA_DOWNLOAD_MARKERS = (
    "image_download_interrupted",
    "error while downloading",
    "failed to download",
)

# Anthropic error-body ``type`` values that denote a transient,
# server-side condition worth retrying.  These surface during streaming
# (see is_anthropic_stream_transient) where the HTTP status is unusable.
ANTHROPIC_STREAM_TRANSIENT_TYPES = frozenset({"overloaded_error", "api_error"})


def is_anthropic_stream_transient(exc: Exception) -> bool:
    """Return *True* for Anthropic streaming-phase transient errors.

    When Anthropic returns ``overloaded_error`` (529) or ``api_error``
    (500) *during a stream*, the HTTP 200 response is already established
    and the error arrives as an SSE ``error`` event.  The SDK builds the
    exception via ``_make_status_error(..., response=<the 200 stream>)``,
    so ``exc.status_code`` is **200**, not 5xx — the status-code check in
    :func:`classify_model_error` misses it and the request fails without
    retry.

    The error *body* ``type`` is the only reliable signal in this case::

        {'type': 'error', 'error': {'type': 'overloaded_error', ...}}

    We read the parsed ``body`` when present and fall back to the string
    form (``APIStatusError`` stringifies to its body dict).
    """
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            if err.get("type") in ANTHROPIC_STREAM_TRANSIENT_TYPES:
                return True
    text = str(exc)
    return any(t in text for t in ANTHROPIC_STREAM_TRANSIENT_TYPES)


# OpenAI-compatible gateways (agy-rrp) report a failure that happens after
# the stream started as an in-band ``{"error": {...}}`` event.  The OpenAI
# SDK raises a bare ``openai.APIError`` carrying that object as ``body`` and
# no HTTP status, so the status checks miss it; its ``type`` is the signal.
OPENAI_STREAM_RATE_LIMIT_TYPES = frozenset({"rate_limit_error"})
OPENAI_STREAM_TRANSIENT_TYPES = frozenset(
    {"api_error", "server_error", "overloaded_error"},
)


def openai_stream_error_type(exc: Exception) -> str | None:
    """Return the ``type`` of an in-band OpenAI-SDK stream error, if any.

    2026-10-17: an Antigravity stream failed after it started, agy-rrp
    sent ``{"error": {"type": "api_error", ...}}`` in-band, and CoPaw
    classed the status-less ``APIError`` as ``unknown``.  The primary was
    not retried and the turn went straight to a fallback model.  A
    client-side abort (``code: request_aborted``) is not reported.
    """
    if not isinstance(exc, openai.APIError) or isinstance(
        exc,
        openai.APIStatusError,
    ):
        return None
    body = getattr(exc, "body", None)
    if not isinstance(body, dict) or body.get("code") == "request_aborted":
        return None
    error_type = body.get("type")
    return error_type if isinstance(error_type, str) else None


def is_transient_media_download_error(exc: Exception) -> bool:
    """Return True for vision 400s caused by interrupted image downloads.

    xAI grok-4.6 wraps a mid-fetch failure as HTTP 400::

        Client specified an invalid argument.
        [type=invalid-argument, code=400]
        Failed to download image from <url>: error while downloading,
        image_download_interrupted.

    These are retryable (same URL often succeeds on the next attempt).
    Generic 400 BadRequest stays fail-closed.
    """
    text = str(exc).lower()
    return any(marker in text for marker in TRANSIENT_MEDIA_DOWNLOAD_MARKERS)


def _is_sdk_rate_limit(exc: Exception) -> bool:
    """Return whether an installed SDK identifies a rate-limit error."""
    return isinstance(exc, _SDK_RATE_LIMIT_ERRORS)


def _is_sdk_transient(exc: Exception) -> bool:
    """Return whether an installed SDK identifies a transient failure."""
    return isinstance(exc, _SDK_TRANSIENT_ERRORS)


@dataclass(frozen=True, slots=True)
class ModelErrorDecision:
    """Stable model error policy result."""

    kind: ModelErrorKind
    status_code: int | None
    retryable: bool
    fallback_eligible: bool


def classify_model_error(exc: Exception) -> ModelErrorDecision:
    """Classify whether a model error may retry or cross-model fallback."""
    status = extract_status_code(exc)
    message = str(exc).lower()
    stream_error_type = openai_stream_error_type(exc)
    if status in {401, 403}:
        kind: ModelErrorKind = "authentication"
    elif status == 404 or "model not found" in message:
        kind = "model_not_found"
    elif (
        status == 429
        or _is_sdk_rate_limit(exc)
        or stream_error_type in OPENAI_STREAM_RATE_LIMIT_TYPES
    ):
        kind = "rate_limited"
    elif is_request_body_too_large(exc):
        kind = "request_body_overflow"
    elif (
        status in RETRYABLE_STATUS_CODES
        or isinstance(
            exc,
            (ConnectionError, TimeoutError),
        )
        or _is_sdk_transient(exc)
        # Fork: streaming-phase Anthropic transients carry status_code=200,
        # and vision providers wrap media-fetch interruptions as HTTP 400.
        # Neither is visible to the status checks above.
        or is_anthropic_stream_transient(exc)
        or is_transient_media_download_error(exc)
        or stream_error_type in OPENAI_STREAM_TRANSIENT_TYPES
    ):
        kind = "transient"
    elif any(
        marker in message
        for marker in (
            "context length",
            "context_length",
            "maximum context",
            "too many tokens",
        )
    ):
        kind = "context_overflow"
    elif any(
        marker in message
        for marker in (
            "content policy",
            "content_policy",
            "content safety",
            "safety_filter",
            "moderation",
            "inappropriate content",
            "data_inspection_failed",
            "datainspectionfailed",
        )
    ):
        kind = "content_safety"
    elif status is not None and 400 <= status < 500:
        kind = "bad_request"
    else:
        kind = "unknown"
    retryable = kind in {"rate_limited", "transient"}
    fallback_eligible = retryable or kind == "model_not_found"
    return ModelErrorDecision(
        kind=kind,
        status_code=status,
        retryable=retryable,
        fallback_eligible=fallback_eligible,
    )


def is_retryable_same_model(exc: Exception) -> bool:
    """Return whether the same model may be retried."""
    return classify_model_error(exc).retryable


def is_fallback_eligible(exc: Exception) -> bool:
    """Return whether the next configured model may be attempted."""
    return classify_model_error(exc).fallback_eligible
