# -*- coding: utf-8 -*-
"""Tests for shared retry and cross-model fallback policy."""

from __future__ import annotations

from dataclasses import asdict

import anthropic
import httpx
import openai
import pytest

from qwenpaw.providers.model_error_policy import classify_model_error


class HttpError(Exception):
    """Exception carrying a provider-style status code."""

    def __init__(self, status_code: int, message: str = "error") -> None:
        super().__init__(message)
        self.status_code = status_code


class ResponseStatusError(Exception):
    """Exception exposing status only through its response."""

    def __init__(self, status_code: int, message: str = "error") -> None:
        super().__init__(message)
        self.response = type(
            "Response",
            (),
            {"status_code": status_code},
        )()


class CodeStatusError(Exception):
    """Exception exposing status only through its code attribute."""

    def __init__(self, code: int, message: str = "error") -> None:
        super().__init__(message)
        self.code = code


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 529])
def test_transient_http_errors_allow_retry_and_fallback(status: int) -> None:
    decision = classify_model_error(HttpError(status))

    assert decision.retryable is True
    assert decision.fallback_eligible is True


@pytest.mark.parametrize("status", [400, 401, 403, 422])
def test_permanent_http_errors_do_not_fallback(status: int) -> None:
    decision = classify_model_error(HttpError(status))

    assert decision.retryable is False
    assert decision.fallback_eligible is False


def test_model_not_found_allows_fallback_without_retry() -> None:
    decision = classify_model_error(HttpError(404))

    assert decision.kind == "model_not_found"
    assert decision.retryable is False
    assert decision.fallback_eligible is True


def test_context_overflow_does_not_fallback() -> None:
    decision = classify_model_error(
        HttpError(400, "maximum context length exceeded"),
    )

    assert decision.kind == "context_overflow"
    assert decision.fallback_eligible is False


def test_gemini_token_count_overflow_does_not_fallback() -> None:
    """2026-10-17: Gemini's 400 overflow was replaced by the fallback
    model's 429, so compact-and-retry never ran.  The chain must hand the
    overflow back instead of trying the next model."""
    decision = classify_model_error(
        HttpError(
            400,
            "Error code: 400 - The input token count (1063000) exceeds "
            "the maximum number of tokens allowed (1048576).",
        ),
    )

    assert decision.retryable is False
    assert decision.fallback_eligible is False


def test_response_status_is_rate_limited() -> None:
    decision = classify_model_error(ResponseStatusError(429))

    assert decision.status_code == 429
    assert decision.kind == "rate_limited"
    assert decision.retryable is True
    assert decision.fallback_eligible is True


def test_code_status_is_transient() -> None:
    decision = classify_model_error(CodeStatusError(529))

    assert decision.status_code == 529
    assert decision.kind == "transient"
    assert decision.retryable is True


def test_streaming_status_is_transient() -> None:
    decision = classify_model_error(
        Exception("Streaming response failed: [503] unavailable"),
    )

    assert decision.status_code == 503
    assert decision.kind == "transient"
    assert decision.retryable is True


def test_remote_protocol_error_is_transient() -> None:
    decision = classify_model_error(
        httpx.RemoteProtocolError("peer closed connection"),
    )

    assert decision.kind == "transient"
    assert decision.retryable is True


def test_rate_limit_status_precedes_context_heuristic() -> None:
    decision = classify_model_error(
        ResponseStatusError(429, "Too many tokens per minute"),
    )

    assert decision.kind == "rate_limited"
    assert decision.retryable is True


def test_content_safety_does_not_fallback() -> None:
    decision = classify_model_error(
        HttpError(400, "content policy rejected this input"),
    )

    assert decision.kind == "content_safety"
    assert decision.fallback_eligible is False


def test_data_inspection_is_content_safety() -> None:
    decision = classify_model_error(
        HttpError(
            400,
            "Input data may contain inappropriate content; "
            "type=data_inspection_failed",
        ),
    )

    assert decision.kind == "content_safety"
    assert decision.retryable is False
    assert decision.fallback_eligible is False


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda request: httpx.ConnectError(
            f"connection failed for {request.url}",
            request=request,
        ),
        lambda request: httpx.ReadTimeout(
            f"request timed out for {request.url}",
            request=request,
        ),
        lambda request: openai.APIConnectionError(request=request),
        lambda request: openai.APITimeoutError(request=request),
        lambda request: anthropic.APIConnectionError(request=request),
        lambda request: anthropic.APITimeoutError(request=request),
    ],
)
def test_sdk_network_errors_allow_retry_and_fallback(error_factory) -> None:
    method = "POST"
    host = "example.com"
    request = httpx.Request(f"{method}", f"https://{host}")

    decision = classify_model_error(error_factory(request))

    assert decision.kind == "transient"
    assert decision.retryable is True
    assert decision.fallback_eligible is True


def test_unknown_error_does_not_allow_retry_or_fallback() -> None:
    kind = "unexpected"
    decision = classify_model_error(RuntimeError(f"{kind}"))

    assert decision.kind == "unknown"
    assert decision.retryable is False
    assert decision.fallback_eligible is False


def _in_band_stream_error(body: dict) -> openai.APIError:
    """What the OpenAI SDK raises for a ``data: {"error": ...}`` event."""
    request = httpx.Request("POST", "http://gateway/v1/chat/completions")
    return openai.APIError(body["message"], request, body=body)


@pytest.mark.parametrize(
    ("error_type", "kind"),
    [
        ("api_error", "transient"),
        ("server_error", "transient"),
        ("rate_limit_error", "rate_limited"),
    ],
)
def test_in_band_stream_errors_are_retried(error_type: str, kind: str) -> None:
    """2026-10-17: agy-rrp's in-band ``api_error`` after an Antigravity
    stream broke was ``unknown``, so the primary was never retried."""
    decision = classify_model_error(
        _in_band_stream_error(
            {"message": "stream broke", "type": error_type, "code": None},
        ),
    )

    assert decision.kind == kind
    assert decision.retryable is True
    assert decision.fallback_eligible is True


@pytest.mark.parametrize(
    "body",
    [
        {"message": "bad tool schema", "type": "invalid_request_error"},
        {"message": "aborted", "type": "api_error", "code": "request_aborted"},
    ],
)
def test_in_band_client_errors_are_not_retried(body: dict) -> None:
    decision = classify_model_error(_in_band_stream_error(body))

    assert decision.retryable is False


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (413, "Content Too Large"),
        (None, "Error code: 413 - rejected"),
        (400, "request body is too large"),
        (500, "Failed to buffer the request body: length limit exceeded"),
        (None, "Failed to buffer the request body: length limit exceeded"),
    ],
)
def test_body_overflow_does_not_retry_or_fallback(status, message):
    assert asdict(classify_model_error(HttpError(status, message))) == {
        "kind": "request_body_overflow",
        "status_code": status,
        "retryable": False,
        "fallback_eligible": False,
    }
