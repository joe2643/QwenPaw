# -*- coding: utf-8 -*-
"""Claude Code OAuth flow: authorize in a browser -> paste code -> chain.

Unlike the other provider flows this one cannot use a redirect back to
copaw.  copaw authenticates with the *official Claude Code CLI's* public
client_id (it has no client of its own), and that client only accepts
Anthropic's own code-display callback as ``redirect_uri``.  So the user
authorizes in a browser, Anthropic shows them a ``<code>#<state>``
string, and they paste it into the console — exactly what ``claude``
does at ``/login``.

The credentials this yields are written by
:func:`qwenpaw.providers.claude_auth.save_login`, not into provider
config: the Anthropic provider reads its OAuth chain from the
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

# Anthropic's code-display page.  The only redirect_uri the Claude Code
# client_id accepts for this flow; copaw's own console URL is rejected.
ANTHROPIC_CODE_CALLBACK = "https://console.anthropic.com/oauth/code/callback"

DEFAULT_AUTHORIZE_ENDPOINT = "https://claude.ai/oauth/authorize"

# Mirrors the scope set observed on a working Claude Code login.  Kept as
# a constant (env-overridable) because it is the one part of this flow
# that cannot be verified without a real browser round-trip.
CLAUDE_OAUTH_SCOPES = (
    "user:inference user:profile user:sessions:claude_code "
    "user:mcp_servers user:file_upload"
)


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
        """Trade the pasted code for an access + refresh token pair."""
        # Anthropic's page renders the code as ``<code>#<state>`` and
        # users paste it whole; the endpoint wants only the code.
        cleaned = code.strip().split("#", 1)[0]
        endpoint = os.environ.get(
            "QWENPAW_CLAUDE_OAUTH_TOKEN_URL",
            DEFAULT_TOKEN_ENDPOINT,
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                endpoint,
                data={
                    "grant_type": "authorization_code",
                    "client_id": CLAUDE_OAUTH_CLIENT_ID,
                    "code": cleaned,
                    "redirect_uri": ANTHROPIC_CODE_CALLBACK,
                    "code_verifier": code_verifier,
                    "state": state,
                },
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            resp.raise_for_status()
            body = resp.json() or {}

        access = body.get("access_token")
        refresh = body.get("refresh_token")
        if not access:
            raise ValueError(
                "Claude OAuth exchange returned no access_token",
            )
        if not refresh:
            # Without a chain the login dies at the next 8h expiry and
            # claude_auth._load() rejects the file outright.
            raise ValueError(
                "Claude OAuth exchange returned no refresh_token — the "
                "resulting login would expire in hours and could not be "
                "renewed",
            )
        return OAuthTokenResult(
            access_token=str(access),
            refresh_token=str(refresh),
            expires_at=body.get("expires_in"),
        )

    async def persist(self, result: OAuthTokenResult) -> bool:
        """Write the chain to copaw's credentials file.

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
            refresh_token=result.refresh_token or "",
            expires_in=result.expires_at or 28799,
            scopes=os.environ.get(
                "QWENPAW_CLAUDE_OAUTH_SCOPES",
                CLAUDE_OAUTH_SCOPES,
            ).split(),
        )
        return True
