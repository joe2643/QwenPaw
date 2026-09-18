# -*- coding: utf-8 -*-
"""Console-driven Claude OAuth login, at the router seam.

The Claude flow is the only one whose credentials do **not** live in
provider config — the Anthropic provider reads them from
``~/.claude-copaw/.credentials.json`` so copaw and the ``claude`` CLI
share one on-disk format.  These tests pin that split: a completed login
must land on disk, and must not quietly stuff a token into the provider's
``api_key`` where nothing would read it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import HTTPException

from qwenpaw.app.routers import provider_oauth
from qwenpaw.providers import claude_auth
from qwenpaw.providers.oauth import claude_flow


class _StubRequest:
    """Just enough of ``fastapi.Request`` for ``_build_callback_url``."""

    def __init__(self, base: str = "http://192.168.1.10:8088/"):
        self.base_url = base


class _StubManager:
    """Records provider-config writes so a test can assert none happened."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, dict]] = []

    def update_provider(self, provider_id: str, credential: dict) -> bool:
        self.updates.append((provider_id, credential))
        return True


@pytest.fixture(autouse=True)
def _never_touch_real_credentials(tmp_path, monkeypatch):
    """Point every credentials lookup that is *not* explicitly patched at
    a throwaway dir, and fail loudly if anything lands there.

    Patching ``claude_auth._resolve_credentials_path`` alone is not
    enough: a module that imported the function by name keeps the
    original binding, which resolves ``CLAUDE_CONFIG_DIR``/``~`` — i.e.
    the developer's live Claude Code login.  That happened once
    (2026-09-14) and logged the CLI out.
    """
    guard = tmp_path / "must-not-touch"
    guard.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(guard))
    monkeypatch.setenv("HOME", str(guard))
    yield
    leaked = sorted(str(p) for p in guard.rglob("*credentials*"))
    assert not leaked, f"credentials written outside the test path: {leaked}"


@pytest.fixture(autouse=True)
def _fresh_session_store(monkeypatch):
    """``_session_store`` is module-level and would leak between tests."""
    from qwenpaw.providers.oauth import OAuthSessionStore

    monkeypatch.setattr(
        provider_oauth,
        "_session_store",
        OAuthSessionStore(),
    )


@pytest.fixture
def creds_path(tmp_path, monkeypatch):
    path = tmp_path / "copaw" / ".credentials.json"
    monkeypatch.setattr(
        claude_auth,
        "_resolve_credentials_path",
        lambda: path,
    )
    return path


def _patch_exchange(monkeypatch) -> list[dict[str, Any]]:
    """Stub the token endpoint; return the recorded POST bodies."""
    calls: list[dict[str, Any]] = []

    class _Resp:
        status_code = 200

        def json(self) -> Any:
            # What a setup-token-style exchange returns: no chain.
            return {
                "access_token": "sk-ant-oat01-FROM-CONSOLE",
                "expires_in": 31536000,
            }

        def raise_for_status(self) -> None:
            return None

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def post(self, url, data=None, headers=None, json=None):
            calls.append(dict(json or data or {}))
            return _Resp()

    monkeypatch.setattr(
        claude_flow.httpx,
        "AsyncClient",
        lambda **_kw: _Client(),
    )
    return calls


class TestClaudeConsoleLogin:
    @pytest.mark.asyncio
    async def test_completing_the_login_writes_the_credentials_file(
        self,
        creds_path,
        monkeypatch,
    ):
        _patch_exchange(monkeypatch)
        started = await provider_oauth.start_oauth(
            "claude-oauth",
            _StubRequest(),
        )

        await provider_oauth.complete_oauth(
            "claude-oauth",
            provider_oauth.OAuthCompleteRequest(
                state=started.state,
                code="THE-CODE",
            ),
            manager=_StubManager(),
        )

        oauth = json.loads(creds_path.read_text())["claudeAiOauth"]
        assert oauth["accessToken"] == "sk-ant-oat01-FROM-CONSOLE"
        assert "refreshToken" not in oauth
        creds = claude_auth.ClaudeAuth(creds_path)._creds
        assert creds.is_long_lived is True
        assert creds.seconds_until_expiry > 364 * 86400

    @pytest.mark.asyncio
    async def test_exchange_uses_the_verifier_minted_at_start(
        self,
        creds_path,
        monkeypatch,
    ):
        """The verifier only exists in the session store; losing it there
        makes every login fail PKCE at Anthropic."""
        calls = _patch_exchange(monkeypatch)
        started = await provider_oauth.start_oauth(
            "claude-oauth",
            _StubRequest(),
        )
        session = provider_oauth._session_store.get(started.state)

        await provider_oauth.complete_oauth(
            "claude-oauth",
            provider_oauth.OAuthCompleteRequest(
                state=started.state,
                code="THE-CODE",
            ),
            manager=_StubManager(),
        )

        assert session.code_verifier
        assert calls[0]["code_verifier"] == session.code_verifier

    @pytest.mark.asyncio
    async def test_does_not_write_a_token_into_provider_config(
        self,
        creds_path,
        monkeypatch,
    ):
        """An OAuth access token in ``api_key`` would be read by nothing
        and would go stale in 8 hours."""
        _patch_exchange(monkeypatch)
        manager = _StubManager()
        started = await provider_oauth.start_oauth(
            "claude-oauth",
            _StubRequest(),
        )

        await provider_oauth.complete_oauth(
            "claude-oauth",
            provider_oauth.OAuthCompleteRequest(
                state=started.state,
                code="THE-CODE",
            ),
            manager=manager,
        )

        assert manager.updates == []

    @pytest.mark.asyncio
    async def test_persist_without_a_lifetime_assumes_a_year_not_8h(
        self,
        creds_path,
    ):
        """With no refresh chain, an 8-hour guess would declare a working
        token dead by tonight and push copaw into the borrow path."""
        from qwenpaw.providers.oauth import OAuthTokenResult

        await claude_flow.ClaudeOAuthFlow().persist(
            OAuthTokenResult(access_token="sk-ant-oat01-NO-EXPIRY"),
        )

        creds = claude_auth.ClaudeAuth(creds_path)._creds
        assert creds.seconds_until_expiry > 364 * 86400

    @pytest.mark.asyncio
    async def test_an_unknown_state_is_refused(self, creds_path):
        with pytest.raises(HTTPException) as excinfo:
            await provider_oauth.complete_oauth(
                "claude-oauth",
                provider_oauth.OAuthCompleteRequest(
                    state="never-issued",
                    code="THE-CODE",
                ),
                manager=_StubManager(),
            )

        assert excinfo.value.status_code == 400

    @pytest.mark.asyncio
    async def test_a_failed_exchange_leaves_no_credentials_behind(
        self,
        creds_path,
        monkeypatch,
    ):
        """A half-written file would be loaded on the next model call and
        rejected, turning a failed login into a broken one."""

        async def _boom(**_kw):
            raise ValueError("no refresh_token")

        monkeypatch.setattr(
            claude_flow.ClaudeOAuthFlow,
            "exchange",
            lambda self, **kw: _boom(**kw),
        )
        started = await provider_oauth.start_oauth(
            "claude-oauth",
            _StubRequest(),
        )

        with pytest.raises(HTTPException):
            await provider_oauth.complete_oauth(
                "claude-oauth",
                provider_oauth.OAuthCompleteRequest(
                    state=started.state,
                    code="THE-CODE",
                ),
                manager=_StubManager(),
            )

        assert not creds_path.exists()
