# -*- coding: utf-8 -*-
"""Claude Code OAuth flow: authorize in a browser -> paste code -> token.

Unlike the other provider flows this one cannot use a redirect back to
copaw.  copaw authenticates with the *official Claude Code CLI's* public
client_id (it has no client of its own), and that client only accepts
Anthropic's own code-display callback as ``redirect_uri``.  So the user
authorizes in a browser, Anthropic shows them a ``<code>#<state>``
string, and they paste it into the console — exactly what ``claude``
does at ``/login``.

What it mints is what ``claude setup-token`` mints: an inference-only
access token valid for a year, with no refresh chain to expire under it.

The credentials this yields are written by
:func:`qwenpaw.providers.claude_auth.save_login`, not into provider
config: the Anthropic provider reads its OAuth credentials from the
credentials *file* so that copaw and the CLI can share a format.
"""

from __future__ import annotations

import os
from urllib.parse import urlencode

import httpx

from .. import claude_auth
from ..claude_auth import CLAUDE_OAUTH_CLIENT_ID, DEFAULT_TOKEN_ENDPOINT
from .base import (
    OAuthFlow,
    OAuthStartResult,
    OAuthTokenResult,
    generate_code_challenge,
    generate_code_verifier,
    generate_state,
)

# Values below mirror what Claude Code (2.1.270) itself sends; the CLI's
# own constants are the only spec for this private OAuth client.

# Anthropic's code-display page.  The only redirect_uri the Claude Code
# client_id accepts for a manual (paste-the-code) flow.
ANTHROPIC_CODE_CALLBACK = "https://platform.claude.com/oauth/code/callback"

DEFAULT_AUTHORIZE_ENDPOINT = "https://claude.com/cai/oauth/authorize"

# Claude Code exchanges codes here.  It sits behind a Cloudflare challenge
# that blocks some headless egress IPs, so fall back to the claude.ai host
# copaw's refreshes already reach (``claude_auth.DEFAULT_TOKEN_ENDPOINT``).
PRIMARY_TOKEN_ENDPOINT = "https://platform.claude.com/v1/oauth/token"

# ``claude setup-token`` asks for an inference-only token with a one-year
# lifetime and gets no refresh chain back.  That is exactly what copaw
# needs: its chain-based login hard-expires every few weeks regardless of
# keepalive, which surfaced as "Internal error" agent replies.
CLAUDE_OAUTH_SCOPES = "user:inference"
LONG_LIVED_EXPIRES_IN_S = 31536000


class _WafBlocked(Exception):
    """The token host answered with a non-JSON challenge page."""


class ClaudeOAuthFlow(OAuthFlow):
    """Authorization-code + PKCE against claude.ai, completed by paste."""

    provider_id = "claude-oauth"

    def start(self, callback_url: str) -> OAuthStartResult:
        """Build the authorize URL.

        ``callback_url`` is accepted for interface symmetry and
        deliberately ignored — see the module docstring.
        """
        verifier = generate_code_verifier()
        state = generate_state()
        endpoint = os.environ.get(
            "QWENPAW_CLAUDE_OAUTH_AUTHORIZE_URL",
            DEFAULT_AUTHORIZE_ENDPOINT,
        )
        query = urlencode(
            {
                "code": "true",
                "client_id": CLAUDE_OAUTH_CLIENT_ID,
                "response_type": "code",
                "redirect_uri": ANTHROPIC_CODE_CALLBACK,
                "scope": os.environ.get(
                    "QWENPAW_CLAUDE_OAUTH_SCOPES",
                    CLAUDE_OAUTH_SCOPES,
                ),
                "code_challenge": generate_code_challenge(verifier),
                "code_challenge_method": "S256",
                "state": state,
            },
        )
        return OAuthStartResult(
            authorize_url=f"{endpoint}?{query}",
            state=state,
            flow_type="manual_code",
            code_verifier=verifier,
        )

    async def exchange(
        self,
        code: str,
        state: str = "",
        code_verifier: str = "",
        callback_url: str = "",
    ) -> OAuthTokenResult:
        """Trade the pasted code for a long-lived access token."""
        # Anthropic's page renders the code as ``<code>#<state>`` and
        # users paste it whole; the endpoint wants only the code.
        cleaned = code.strip().split("#", 1)[0]
        body = {
            "grant_type": "authorization_code",
            "code": cleaned,
            "redirect_uri": ANTHROPIC_CODE_CALLBACK,
            "client_id": CLAUDE_OAUTH_CLIENT_ID,
            "code_verifier": code_verifier,
            "state": state,
            "expires_in": LONG_LIVED_EXPIRES_IN_S,
        }
        override = os.environ.get("QWENPAW_CLAUDE_OAUTH_TOKEN_URL")
        endpoints = (
            [override]
            if override
            else [PRIMARY_TOKEN_ENDPOINT, DEFAULT_TOKEN_ENDPOINT]
        )

        payload: dict | None = None
        async with httpx.AsyncClient(timeout=30.0) as client:
            for index, endpoint in enumerate(endpoints):
                resp = await client.post(
                    endpoint,
                    json=body,
                    headers={"Content-Type": "application/json"},
                )
                try:
                    payload = _json_or_waf(resp)
                except _WafBlocked:
                    if index + 1 < len(endpoints):
                        continue
                    resp.raise_for_status()
                    raise
                # A JSON error is Anthropic refusing the code itself;
                # replaying a single-use code on another host won't help.
                resp.raise_for_status()
                break

        payload = payload or {}
        access = payload.get("access_token")
        if not access:
            raise ValueError(
                "Claude OAuth exchange returned no access_token",
            )
        refresh = payload.get("refresh_token")
        expires_in = payload.get("expires_in")
        return OAuthTokenResult(
            access_token=str(access),
            refresh_token=str(refresh) if refresh else None,
            expires_at=(
                expires_in
                if isinstance(expires_in, (int, float))
                else LONG_LIVED_EXPIRES_IN_S
            ),
        )

    async def persist(self, result: OAuthTokenResult) -> bool:
        """Write the token to copaw's credentials file.

        Goes to ``_resolve_credentials_path()`` (i.e. ``CLAUDE_CONFIG_DIR``)
        so a console login lands in copaw's *own* isolated dir rather than
        the interactive CLI's — sharing one file is what the isolation
        exists to prevent.
        """
        # Looked up through the module, not imported by name, so the path
        # always matches the one ClaudeAuth reads — and a test that
        # redirects it cannot be bypassed into the real home directory.
        claude_auth.save_login(
            claude_auth._resolve_credentials_path(),
            access_token=result.access_token or "",
            refresh_token=result.refresh_token,
            expires_in=result.expires_at or LONG_LIVED_EXPIRES_IN_S,
            scopes=os.environ.get(
                "QWENPAW_CLAUDE_OAUTH_SCOPES",
                CLAUDE_OAUTH_SCOPES,
            ).split(),
        )
        return True


def _json_or_waf(resp: httpx.Response) -> dict:
    """Decode a token-endpoint reply, telling a Cloudflare interstitial
    (HTML, not JSON) apart from a real OAuth answer."""
    try:
        data = resp.json()
    except (ValueError, TypeError) as exc:
        raise _WafBlocked(str(exc)) from exc
    if not isinstance(data, dict):
        raise _WafBlocked(f"unexpected token response: {data!r}")
    return data
