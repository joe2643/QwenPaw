# -*- coding: utf-8 -*-
"""Unit tests for the console-driven Claude Code OAuth login flow.

Why this flow is shaped differently from the other provider flows: copaw
borrows the *official Claude Code CLI's* OAuth client_id, so it cannot
register a redirect_uri of its own.  The authorize step therefore has to
send the user to Anthropic's own code-display callback and have them
paste the resulting ``<code>#<state>`` back into the console — the same
dance ``claude`` performs at ``/login``.  A flow that quietly put
copaw's console URL in ``redirect_uri`` would be rejected by the
authorization server, so that pinning is the invariant worth testing.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from qwenpaw.providers.oauth import claude_flow
from qwenpaw.providers.oauth.claude_flow import (
    ANTHROPIC_CODE_CALLBACK,
    ClaudeOAuthFlow,
)


def _query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


def _patch_token_endpoint(monkeypatch, payload: Any, status: int = 200):
    """Capture the token-exchange POST instead of making one."""
    calls: list[dict[str, Any]] = []

    class _Resp:
        status_code = status

        def json(self) -> Any:
            return payload

        def raise_for_status(self) -> None:
            if status >= 400:
                raise httpx.HTTPStatusError(
                    str(status),
                    request=httpx.Request("POST", "https://claude.ai/x"),
                    response=httpx.Response(status),
                )

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def post(self, url, data=None, headers=None, json=None):
            calls.append(
                {"url": url, "data": dict(data or {}), "json": json},
            )
            return _Resp()

    monkeypatch.setattr(
        claude_flow.httpx,
        "AsyncClient",
        lambda **_kw: _Client(),
    )
    return calls


class TestStart:
    def test_pins_anthropics_callback_not_the_consoles(self):
        """copaw cannot register a redirect_uri against Claude Code's
        client_id, so the console's own callback must never reach the
        authorize URL."""
        result = ClaudeOAuthFlow().start(
            "http://192.168.1.10:8088/api/providers/claude-oauth/"
            "oauth/callback",
        )

        assert _query(result.authorize_url)["redirect_uri"] == (
            ANTHROPIC_CODE_CALLBACK
        )

    def test_challenge_is_the_s256_hash_of_the_returned_verifier(self):
        """The verifier is handed back for the session store; if it does
        not match the challenge, the token exchange fails at Anthropic
        with an opaque error."""
        result = ClaudeOAuthFlow().start("http://localhost:8088/cb")

        expected = (
            base64.urlsafe_b64encode(
                hashlib.sha256(
                    result.code_verifier.encode("ascii"),
                ).digest(),
            )
            .rstrip(b"=")
            .decode()
        )
        query = _query(result.authorize_url)
        assert query["code_challenge"] == expected
        assert query["code_challenge_method"] == "S256"

    def test_advertises_a_manual_paste_flow(self):
        """The console branches on this to render a paste box instead of
        waiting for a callback that will never arrive."""
        result = ClaudeOAuthFlow().start("http://localhost:8088/cb")

        assert result.flow_type == "manual_code"

    def test_two_starts_do_not_share_a_verifier(self):
        flow = ClaudeOAuthFlow()

        first = flow.start("http://localhost:8088/cb")
        second = flow.start("http://localhost:8088/cb")

        assert first.code_verifier != second.code_verifier
        assert first.state != second.state


class TestExchange:
    @pytest.mark.asyncio
    async def test_strips_the_state_suffix_anthropic_appends_to_the_code(
        self,
        monkeypatch,
    ):
        """Anthropic's code-display page shows ``<code>#<state>`` and users
        paste it whole.  Sending that verbatim makes the exchange 400."""
        calls = _patch_token_endpoint(
            monkeypatch,
            {
                "access_token": "sk-ant-oat01-NEW",
                "refresh_token": "sk-ant-ort01-NEW",
                "expires_in": 28799,
            },
        )

        await ClaudeOAuthFlow().exchange(
            code="THE-CODE#THE-STATE",
            state="THE-STATE",
            code_verifier="v" * 43,
            callback_url="http://localhost:8088/cb",
        )

        assert calls[0]["data"]["code"] == "THE-CODE"

    @pytest.mark.asyncio
    async def test_sends_the_verifier_and_the_pinned_redirect(
        self,
        monkeypatch,
    ):
        """PKCE + redirect_uri must match what the authorize step used or
        the authorization server refuses the code."""
        calls = _patch_token_endpoint(
            monkeypatch,
            {
                "access_token": "sk-ant-oat01-NEW",
                "refresh_token": "sk-ant-ort01-NEW",
                "expires_in": 28799,
            },
        )

        await ClaudeOAuthFlow().exchange(
            code="THE-CODE",
            state="THE-STATE",
            code_verifier="v" * 43,
            callback_url="http://localhost:8088/cb",
        )

        sent = calls[0]["data"]
        assert sent["code_verifier"] == "v" * 43
        assert sent["redirect_uri"] == ANTHROPIC_CODE_CALLBACK
        assert sent["grant_type"] == "authorization_code"

    @pytest.mark.asyncio
    async def test_returns_the_refresh_token_and_expiry(self, monkeypatch):
        """Without the refresh token the login is a dead end — an
        8-hour access token and no chain."""
        _patch_token_endpoint(
            monkeypatch,
            {
                "access_token": "sk-ant-oat01-NEW",
                "refresh_token": "sk-ant-ort01-NEW",
                "expires_in": 28799,
            },
        )

        result = await ClaudeOAuthFlow().exchange(
            code="THE-CODE",
            state="THE-STATE",
            code_verifier="v" * 43,
            callback_url="http://localhost:8088/cb",
        )

        assert result.access_token == "sk-ant-oat01-NEW"
        assert result.refresh_token == "sk-ant-ort01-NEW"
        assert result.expires_at == 28799

    @pytest.mark.asyncio
    async def test_rejects_a_response_without_a_refresh_token(
        self,
        monkeypatch,
    ):
        """``claude setup-token`` fails this way — it yields a long-lived
        access token and no chain, which ``_load()`` then refuses.  Fail
        loudly at exchange time instead of writing an unusable file."""
        _patch_token_endpoint(
            monkeypatch,
            {"access_token": "sk-ant-oat01-NEW", "expires_in": 28799},
        )

        with pytest.raises(ValueError, match="refresh_token"):
            await ClaudeOAuthFlow().exchange(
                code="THE-CODE",
                state="THE-STATE",
                code_verifier="v" * 43,
                callback_url="http://localhost:8088/cb",
            )
