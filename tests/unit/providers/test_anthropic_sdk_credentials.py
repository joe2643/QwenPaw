# -*- coding: utf-8 -*-
"""Anthropic clients are built with the real SDK, not a mock of it.

anthropic 2.x holds one credential per client and sends an API key as
``Authorization: Bearer`` with ``anthropic-version: 2026-10-21``.  The other
tests patch ``anthropic.AsyncAnthropic``, so a client built with both an API
key and a bearer token passed them, and failed on every Claude OAuth request
once a fresh environment installed 2.x.
"""
import anthropic
import httpx2
import pytest

from qwenpaw.providers.adapters import anthropic as adapter
from qwenpaw.providers.adapters.anthropic import (
    gateway_client_kwargs,
    is_anthropic_host,
)
from qwenpaw.providers.anthropic_provider import ClaudeOAuthChatModel
from qwenpaw.providers.claude_auth import CLAUDE_CODE_IDENTITY


class _Auth:
    def default_headers(self) -> dict:
        return {}


def test_claude_oauth_model_builds_with_a_bearer_token_only():
    model = ClaudeOAuthChatModel(
        auth=_Auth(),
        identity=CLAUDE_CODE_IDENTITY,
        model_name="claude-opus-5-5",
        api_key=None,
        stream=True,
        generate_kwargs={"max_tokens": 1024},
        client_kwargs={
            "auth_token": "oauth-access-token",
            "base_url": "https://api.anthropic.com",
            "default_headers": {"anthropic-version": "2023-06-01"},
        },
    )

    assert isinstance(model.client, anthropic.AsyncAnthropic)
    assert model.client.auth_token == "oauth-access-token"
    assert model.client.api_key is None
    headers = model.client.auth_headers
    assert headers.get("Authorization") == "Bearer oauth-access-token"
    assert "X-Api-Key" not in headers

    # A refresh swaps the token on the live client.
    model.client.auth_token = "refreshed"
    assert model.client.auth_headers["Authorization"] == "Bearer refreshed"


def test_which_hosts_are_anthropics_own():
    assert is_anthropic_host("https://api.anthropic.com")
    assert is_anthropic_host("https://api.anthropic.com/v1")
    assert not is_anthropic_host("https://api.minimaxi.com/anthropic")
    assert not is_anthropic_host("https://anthropic.com.example.org")
    assert not is_anthropic_host("")
    assert gateway_client_kwargs("https://api.anthropic.com", "key") == {}
    assert gateway_client_kwargs("https://gateway.example", "") == {}


async def _sent_headers(monkeypatch, base_url: str) -> httpx2.Headers:
    """Headers of one Messages request sent through the adapter's client
    options, with the network replaced by a canned reply."""
    seen = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers)
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    real_http_client = anthropic.DefaultAsyncHttpxClient

    def http_client(**kwargs):
        return real_http_client(
            transport=httpx2.MockTransport(reply),
            **kwargs,
        )

    monkeypatch.setattr(
        adapter.anthropic,
        "DefaultAsyncHttpxClient",
        http_client,
    )
    options = gateway_client_kwargs(base_url, "secret-key") or {
        "http_client": http_client(),
    }
    client = anthropic.AsyncAnthropic(
        api_key="secret-key",
        base_url=base_url,
        **options,
    )
    await client.messages.create(
        model="m",
        max_tokens=8,
        messages=[{"role": "user", "content": "hi"}],
    )
    await client.close()
    assert len(seen) == 1
    return seen[0]


@pytest.mark.asyncio
async def test_a_third_party_endpoint_keeps_the_old_wire_shape(monkeypatch):
    """An Anthropic-compatible gateway gets the key and version headers it
    was built for, whichever SDK major is installed."""
    headers = await _sent_headers(
        monkeypatch,
        "https://api.minimaxi.com/anthropic",
    )

    assert headers["x-api-key"] == "secret-key"
    assert "authorization" not in headers
    assert headers["anthropic-version"] == "2023-06-01"


@pytest.mark.asyncio
async def test_anthropics_own_host_gets_the_sdk_defaults(monkeypatch):
    headers = await _sent_headers(monkeypatch, "https://api.anthropic.com")

    sent_key = headers.get("x-api-key") or headers.get("authorization")
    assert sent_key in ("secret-key", "Bearer secret-key")
    major = int(anthropic.__version__.split(".", maxsplit=1)[0])
    expected = "2026-10-21" if major >= 2 else "2023-06-01"
    assert headers["anthropic-version"] == expected

