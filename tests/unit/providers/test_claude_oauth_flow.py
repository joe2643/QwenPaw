# -*- coding: utf-8 -*-
"""Unit tests for the console-driven Claude Code OAuth login flow.

Why this flow is shaped differently from the other provider flows: copaw
borrows the *official Claude Code CLI's* OAuth client_id, so it cannot
register a redirect_uri of its own.  The authorize step therefore has to
send the user to Anthropic's own code-display callback and have them
paste the resulting ``<code>#<state>`` back into the console — the same
dance ``claude`` performs at ``/login``.

It mints what ``claude setup-token`` mints: an inference-only token with a
one-year lifetime and no refresh chain, so copaw stops needing a monthly
re-login.  The URLs, scope and lifetime below are the values Claude Code
2.1.270 itself sends; drifting from them is what these tests guard.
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

ONE_YEAR_S = 31536000


def _query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


class _Resp:
    def __init__(self, status: int, payload: Any):
        self.status_code = status
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                str(self.status_code),
                request=httpx.Request("POST", "https://x/token"),
                response=httpx.Response(self.status_code),
            )


def _patch_token_endpoint(monkeypatch, *responses: _Resp):
    """Script the token endpoint; return the recorded POSTs."""
    calls: list[dict[str, Any]] = []
    queue = list(responses)

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def post(self, url, data=None, headers=None, json=None):
            calls.append({"url": url, "json": json, "data": data})
            return queue.pop(0)

    monkeypatch.setattr(
        claude_flow.httpx,
        "AsyncClient",
        lambda **_kw: _Client(),
    )
    return calls


LONG_LIVED = {"access_token": "sk-ant-oat01-NEW", "expires_in": ONE_YEAR_S}


async def _exchange(code: str = "THE-CODE"):
    return await ClaudeOAuthFlow().exchange(
        code=code,
        state="THE-STATE",
        code_verifier="v" * 43,
        callback_url="http://localhost:8088/cb",
    )


@pytest.fixture(autouse=True)
def _no_env_overrides(monkeypatch):
    for var in (
        "QWENPAW_CLAUDE_OAUTH_TOKEN_URL",
        "QWENPAW_CLAUDE_OAUTH_AUTHORIZE_URL",
        "QWENPAW_CLAUDE_OAUTH_SCOPES",
    ):
        monkeypatch.delenv(var, raising=False)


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

    def test_callback_is_the_one_claude_code_itself_uses(self):
        """Claude Code moved off console.anthropic.com; a stale callback
        is refused at the authorize step with no useful error."""
        assert ANTHROPIC_CODE_CALLBACK == (
            "https://platform.claude.com/oauth/code/callback"
        )

    def test_authorizes_against_claude_codes_claude_ai_endpoint(self):
        result = ClaudeOAuthFlow().start("http://localhost:8088/cb")

        parsed = urlparse(result.authorize_url)
        assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == (
            "https://claude.com/cai/oauth/authorize"
        )

    def test_requests_the_inference_only_scope_setup_token_uses(self):
        """Anthropic only grants the long lifetime to inference-only
        tokens, which is all copaw's model calls need."""
        result = ClaudeOAuthFlow().start("http://localhost:8088/cb")

        assert _query(result.authorize_url)["scope"] == "user:inference"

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
    async def test_asks_for_a_one_year_token(self, monkeypatch):
        """This single field is the difference between ``/login`` (8h +
        a chain that hard-expires in weeks) and ``setup-token``."""
        calls = _patch_token_endpoint(monkeypatch, _Resp(200, LONG_LIVED))

        await _exchange()

        assert calls[0]["json"]["expires_in"] == ONE_YEAR_S

    @pytest.mark.asyncio
    async def test_strips_the_state_suffix_anthropic_appends_to_the_code(
        self,
        monkeypatch,
    ):
        """Anthropic's code-display page shows ``<code>#<state>`` and users
        paste it whole.  Sending that verbatim makes the exchange 400."""
        calls = _patch_token_endpoint(monkeypatch, _Resp(200, LONG_LIVED))

        await _exchange("THE-CODE#THE-STATE")

        assert calls[0]["json"]["code"] == "THE-CODE"

    @pytest.mark.asyncio
    async def test_sends_the_verifier_and_the_pinned_redirect(
        self,
        monkeypatch,
    ):
        """PKCE + redirect_uri must match what the authorize step used or
        the authorization server refuses the code."""
        calls = _patch_token_endpoint(monkeypatch, _Resp(200, LONG_LIVED))

        await _exchange()

        sent = calls[0]["json"]
        assert sent["code_verifier"] == "v" * 43
        assert sent["redirect_uri"] == ANTHROPIC_CODE_CALLBACK
        assert sent["grant_type"] == "authorization_code"

    @pytest.mark.asyncio
    async def test_exchanges_at_claude_codes_token_endpoint(
        self,
        monkeypatch,
    ):
        calls = _patch_token_endpoint(monkeypatch, _Resp(200, LONG_LIVED))

        await _exchange()

        assert calls[0]["url"] == "https://platform.claude.com/v1/oauth/token"

    @pytest.mark.asyncio
    async def test_falls_back_to_claude_ai_when_the_waf_blocks(
        self,
        monkeypatch,
    ):
        """platform.claude.com sits behind a Cloudflare challenge that
        blocks some headless egress IPs; claude.ai is the host copaw's
        refreshes have always reached from this machine."""
        calls = _patch_token_endpoint(
            monkeypatch,
            _Resp(403, ValueError("<!DOCTYPE html> Just a moment...")),
            _Resp(200, LONG_LIVED),
        )

        result = await _exchange()

        assert [c["url"] for c in calls] == [
            "https://platform.claude.com/v1/oauth/token",
            "https://claude.ai/v1/oauth/token",
        ]
        assert result.access_token == "sk-ant-oat01-NEW"

    @pytest.mark.asyncio
    async def test_does_not_retry_a_genuine_rejection_elsewhere(
        self,
        monkeypatch,
    ):
        """A JSON 400 is Anthropic refusing the code; replaying a
        single-use code against a second host only muddies the error."""
        calls = _patch_token_endpoint(
            monkeypatch,
            _Resp(400, {"error": "invalid_grant"}),
        )

        with pytest.raises(httpx.HTTPStatusError):
            await _exchange()

        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_accepts_a_long_lived_token_without_a_refresh_token(
        self,
        monkeypatch,
    ):
        _patch_token_endpoint(monkeypatch, _Resp(200, LONG_LIVED))

        result = await _exchange()

        assert result.access_token == "sk-ant-oat01-NEW"
        assert result.refresh_token is None
        assert result.expires_at == ONE_YEAR_S

    @pytest.mark.asyncio
    async def test_keeps_a_refresh_token_if_one_is_issued(self, monkeypatch):
        _patch_token_endpoint(
            monkeypatch,
            _Resp(
                200,
                {**LONG_LIVED, "refresh_token": "sk-ant-ort01-NEW"},
            ),
        )

        result = await _exchange()

        assert result.refresh_token == "sk-ant-ort01-NEW"

    @pytest.mark.asyncio
    async def test_missing_expires_in_assumes_the_requested_lifetime(
        self,
        monkeypatch,
    ):
        _patch_token_endpoint(
            monkeypatch,
            _Resp(200, {"access_token": "sk-ant-oat01-NEW"}),
        )

        result = await _exchange()

        assert result.expires_at == ONE_YEAR_S

    @pytest.mark.asyncio
    async def test_rejects_a_response_without_an_access_token(
        self,
        monkeypatch,
    ):
        _patch_token_endpoint(monkeypatch, _Resp(200, {"expires_in": 1}))

        with pytest.raises(ValueError, match="access_token"):
            await _exchange()
