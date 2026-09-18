# -*- coding: utf-8 -*-
"""Unit tests for the Claude OAuth dead-chain fallback + keepalive.

Background: claude.ai refresh tokens rotate on use and expire on
*idleness*.  copaw's isolated ``CLAUDE_CONFIG_DIR`` chain died on
2026-08-11 after 13 days with no claude-opus traffic, surfacing as a bare
``400 Bad Request`` in channel replies.  The fallback lets copaw keep
running on the interactive CLI's *access* token (read-only, no rotation)
while the human re-logins, and the keepalive stops the chain going idle
in the first place.

The invariant these tests exist to protect: **the borrow path must never
touch the lender's refresh token.**  Refreshing with ``~/.claude``'s
token would rotate it and break the human's Claude Code login — the exact
collision the isolated config dir was introduced to prevent.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from qwenpaw.providers import claude_auth
from qwenpaw.providers.claude_auth import (
    ClaudeAuth,
    ClaudeOAuthChainExpired,
    _is_invalid_grant,
)


# ---------------------------------------------------------------- #
# helpers                                                           #
# ---------------------------------------------------------------- #

HOUR_MS = 60 * 60 * 1000


def _write_creds(
    path: Path,
    *,
    access: str,
    refresh: str,
    expires_in_h: float,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": access,
                    "refreshToken": refresh,
                    "expiresAt": int(time.time() * 1000)
                    + int(expires_in_h * HOUR_MS),
                    "scopes": ["user:inference", "user:profile"],
                    "subscriptionType": "max",
                },
            },
        ),
    )
    return path


DAY_MS = 24 * HOUR_MS


def _write_long_lived(path: Path, *, access: str, expires_in_days: float):
    """What a console login now writes: a ``claude setup-token``-style
    token — one-year lifetime, no refresh chain."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": access,
                    "expiresAt": int(time.time() * 1000)
                    + int(expires_in_days * DAY_MS),
                    "scopes": ["user:inference"],
                },
            },
        ),
    )
    return path


@pytest.fixture(autouse=True)
def _clean_module_state(monkeypatch):
    """``_DEAD_REFRESH_TOKENS`` and the warn throttle are module-level
    (the provider builds a ClaudeAuth per model call), so they leak
    between tests unless reset."""
    claude_auth._DEAD_REFRESH_TOKENS.clear()
    monkeypatch.setattr(claude_auth, "_last_borrow_warn_at", 0.0)
    monkeypatch.delenv("QWENPAW_CLAUDE_OAUTH_CLI_FALLBACK", raising=False)
    yield
    claude_auth._DEAD_REFRESH_TOKENS.clear()


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """A copaw credentials file (dead chain) + a CLI one (healthy)."""
    own = _write_creds(
        tmp_path / "copaw" / ".credentials.json",
        access="sk-ant-oat01-own-EXPIRED",
        refresh="sk-ant-ort01-own-DEAD",
        expires_in_h=-1,  # already expired
    )
    cli = _write_creds(
        tmp_path / "cli" / ".credentials.json",
        access="sk-ant-oat01-cli-FRESH",
        refresh="sk-ant-ort01-cli-PRECIOUS",
        expires_in_h=6,
    )
    monkeypatch.setattr(claude_auth, "_cli_credentials_path", lambda: cli)
    return {"own": own, "cli": cli}


class _StubResponse:
    """Minimal stand-in for ``httpx.Response`` from the token endpoint."""

    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"{self.status_code}",
                request=httpx.Request("POST", "https://claude.ai/x"),
                response=httpx.Response(self.status_code),
            )


def _patch_token_endpoint(
    monkeypatch,
    responses: list[_StubResponse],
    *,
    on_call: dict[int, Any] | None = None,
):
    """Feed ``_refresh`` a scripted sequence of endpoint responses.

    ``on_call`` maps a 0-based call index to a callable run *after* the
    request is recorded but *before* the response is returned — i.e.
    "while the POST is in flight".  That is the only way to simulate a
    concurrent rotation: rewriting the file before ``ensure_fresh`` runs
    would just be picked up by its mtime check.
    """
    calls: list[dict[str, Any]] = []
    queue = list(responses)
    hooks = on_call or {}

    class _StubClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def post(self, url, data=None, headers=None):
            index = len(calls)
            calls.append({"url": url, "data": dict(data or {})})
            hook = hooks.get(index)
            if hook is not None:
                hook()
            return queue.pop(0)

    monkeypatch.setattr(
        claude_auth.httpx,
        "AsyncClient",
        lambda **_kw: _StubClient(),
    )
    return calls


INVALID_GRANT = {
    "error": "invalid_grant",
    "error_description": "Refresh token expired",
}


# ---------------------------------------------------------------- #
# _is_invalid_grant                                                 #
# ---------------------------------------------------------------- #


class TestIsInvalidGrant:
    def test_recognises_the_real_body(self):
        assert _is_invalid_grant(_StubResponse(400, INVALID_GRANT)) is True

    def test_other_oauth_errors_are_not_invalid_grant(self):
        resp = _StubResponse(400, {"error": "invalid_request"})
        assert _is_invalid_grant(resp) is False

    def test_non_json_body_does_not_condemn_the_token(self):
        """A Cloudflare interstitial must not be read as invalid_grant —
        condemning a live refresh token on a WAF page would be worse than
        the failure it's reacting to."""
        resp = _StubResponse(400, ValueError("not json"))
        assert _is_invalid_grant(resp) is False


# ---------------------------------------------------------------- #
# borrow path                                                       #
# ---------------------------------------------------------------- #


class TestBorrowOnDeadChain:
    @pytest.mark.asyncio
    async def test_borrows_cli_access_token_when_chain_is_dead(
        self,
        dirs,
        monkeypatch,
    ):
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert creds.access_token == "sk-ant-oat01-cli-FRESH"
        assert creds.is_borrowed is True
        assert creds.borrowed_from == dirs["cli"]

    @pytest.mark.asyncio
    async def test_lender_credentials_are_never_modified(
        self,
        dirs,
        monkeypatch,
    ):
        """The whole point of the design: read the access token, leave the
        refresh-token chain alone."""
        before = dirs["cli"].read_text()
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert dirs["cli"].read_text() == before

    @pytest.mark.asyncio
    async def test_lenders_refresh_token_is_never_adopted(
        self,
        dirs,
        monkeypatch,
    ):
        """We keep our own dead refresh token so the next expiry re-enters
        the borrow path instead of hijacking the lender's chain."""
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert creds.refresh_token == "sk-ant-ort01-own-DEAD"
        assert "PRECIOUS" not in creds.refresh_token

    @pytest.mark.asyncio
    async def test_own_credentials_file_is_not_rewritten(
        self,
        dirs,
        monkeypatch,
    ):
        """Borrowed tokens live in memory only — persisting one would
        destroy the record of our own (recoverable-by-login) state."""
        before = dirs["own"].read_text()
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert dirs["own"].read_text() == before

    @pytest.mark.asyncio
    async def test_dead_token_is_cached_so_later_instances_skip_the_post(
        self,
        dirs,
        monkeypatch,
    ):
        """``AnthropicProvider`` builds a ClaudeAuth per model call; without
        the module-level cache every call would burn a doomed round-trip."""
        calls = _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        await ClaudeAuth(dirs["own"]).ensure_fresh()
        assert len(calls) == 1

        # A second, independent instance — no further HTTP.
        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()
        assert len(calls) == 1
        assert creds.is_borrowed is True

    @pytest.mark.asyncio
    async def test_reborrow_picks_up_a_newer_cli_token(
        self,
        dirs,
        monkeypatch,
    ):
        """When the borrowed token ages out we re-read the lender's file,
        so a CLI that has since refreshed hands us its newer token."""
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        first = await ClaudeAuth(dirs["own"]).ensure_fresh()
        assert first.access_token == "sk-ant-oat01-cli-FRESH"

        _write_creds(
            dirs["cli"],
            access="sk-ant-oat01-cli-NEWER",
            refresh="sk-ant-ort01-cli-PRECIOUS",
            expires_in_h=8,
        )
        second = await ClaudeAuth(dirs["own"]).ensure_fresh()
        assert second.access_token == "sk-ant-oat01-cli-NEWER"


class TestBorrowRefusals:
    @pytest.mark.asyncio
    async def test_raises_when_cli_token_is_also_stale(
        self,
        dirs,
        monkeypatch,
    ):
        _write_creds(
            dirs["cli"],
            access="sk-ant-oat01-cli-STALE",
            refresh="sk-ant-ort01-cli-PRECIOUS",
            expires_in_h=-2,
        )
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        with pytest.raises(ClaudeOAuthChainExpired) as excinfo:
            await ClaudeAuth(dirs["own"]).ensure_fresh()

        # The error must carry the fix, not just the symptom.
        assert "/login" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_raises_when_fallback_disabled_by_env(
        self,
        dirs,
        monkeypatch,
    ):
        monkeypatch.setenv("QWENPAW_CLAUDE_OAUTH_CLI_FALLBACK", "0")
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        with pytest.raises(ClaudeOAuthChainExpired):
            await ClaudeAuth(dirs["own"]).ensure_fresh()

    @pytest.mark.asyncio
    async def test_no_self_borrow_when_copaw_uses_the_cli_dir(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Without CLAUDE_CONFIG_DIR isolation there is only one chain —
        borrowing from ourselves would just re-adopt the expired token."""
        shared = _write_creds(
            tmp_path / "shared" / ".credentials.json",
            access="sk-ant-oat01-shared-EXPIRED",
            refresh="sk-ant-ort01-shared-DEAD",
            expires_in_h=-1,
        )
        monkeypatch.setattr(
            claude_auth,
            "_cli_credentials_path",
            lambda: shared,
        )
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        with pytest.raises(ClaudeOAuthChainExpired):
            await ClaudeAuth(shared).ensure_fresh()

    @pytest.mark.asyncio
    async def test_transient_500_propagates_and_condemns_nothing(
        self,
        dirs,
        monkeypatch,
    ):
        """A server-side blip must not mark the chain dead — otherwise one
        bad minute permanently downgrades copaw to borrowed mode."""
        _patch_token_endpoint(monkeypatch, [_StubResponse(500, {})])
        with pytest.raises(httpx.HTTPStatusError):
            await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert claude_auth._DEAD_REFRESH_TOKENS == set()


# ---------------------------------------------------------------- #
# rotation race                                                     #
# ---------------------------------------------------------------- #


class TestRotationRace:
    @pytest.mark.asyncio
    async def test_invalid_grant_after_out_of_band_rotation_retries(
        self,
        dirs,
        monkeypatch,
    ):
        """The keepalive loop and a model call can refresh concurrently
        (the lock is per-instance, instances are per-call).  The loser sees
        invalid_grant for a token the winner already rotated away — that is
        recoverable, so re-read disk and retry rather than condemn."""
        def _rotated_by_someone_else():
            _write_creds(
                dirs["own"],
                access="sk-ant-oat01-own-EXPIRED",
                refresh="sk-ant-ort01-own-GEN2",
                expires_in_h=-1,
            )

        calls = _patch_token_endpoint(
            monkeypatch,
            [
                _StubResponse(400, INVALID_GRANT),
                _StubResponse(
                    200,
                    {
                        "access_token": "sk-ant-oat01-own-REFRESHED",
                        "refresh_token": "sk-ant-ort01-own-GEN3",
                        "expires_in": 28799,
                    },
                ),
            ],
            on_call={0: _rotated_by_someone_else},
        )

        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert creds.access_token == "sk-ant-oat01-own-REFRESHED"
        assert creds.is_borrowed is False
        # First attempt used our loaded token, the retry the rotated-in one.
        assert calls[0]["data"]["refresh_token"] == "sk-ant-ort01-own-DEAD"
        assert calls[1]["data"]["refresh_token"] == "sk-ant-ort01-own-GEN2"
        assert claude_auth._DEAD_REFRESH_TOKENS == set()

    @pytest.mark.asyncio
    async def test_retry_happens_at_most_once(self, dirs, monkeypatch):
        """A rotation retry that also fails falls back — it must not loop."""

        def _rotated_by_someone_else():
            _write_creds(
                dirs["own"],
                access="sk-ant-oat01-own-EXPIRED",
                refresh="sk-ant-ort01-own-GEN2",
                expires_in_h=-1,
            )

        calls = _patch_token_endpoint(
            monkeypatch,
            [
                _StubResponse(400, INVALID_GRANT),
                _StubResponse(400, INVALID_GRANT),
            ],
            on_call={0: _rotated_by_someone_else},
        )

        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert len(calls) == 2
        assert creds.is_borrowed is True


# ---------------------------------------------------------------- #
# healthy path is unchanged                                         #
# ---------------------------------------------------------------- #


class TestHealthyChainUnaffected:
    @pytest.mark.asyncio
    async def test_valid_token_does_not_hit_the_endpoint(
        self,
        dirs,
        monkeypatch,
    ):
        _write_creds(
            dirs["own"],
            access="sk-ant-oat01-own-GOOD",
            refresh="sk-ant-ort01-own-LIVE",
            expires_in_h=7,
        )
        calls = _patch_token_endpoint(monkeypatch, [])
        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert calls == []
        assert creds.access_token == "sk-ant-oat01-own-GOOD"
        assert creds.is_borrowed is False

    @pytest.mark.asyncio
    async def test_successful_refresh_persists_rotated_tokens(
        self,
        dirs,
        monkeypatch,
    ):
        _patch_token_endpoint(
            monkeypatch,
            [
                _StubResponse(
                    200,
                    {
                        "access_token": "sk-ant-oat01-own-NEW",
                        "refresh_token": "sk-ant-ort01-own-NEXT",
                        "expires_in": 28799,
                    },
                ),
            ],
        )
        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert creds.access_token == "sk-ant-oat01-own-NEW"
        on_disk = json.loads(dirs["own"].read_text())["claudeAiOauth"]
        assert on_disk["refreshToken"] == "sk-ant-ort01-own-NEXT"
        assert creds.is_borrowed is False


# ---------------------------------------------------------------- #
# keepalive                                                         #
# ---------------------------------------------------------------- #


class TestLoginStatusEndpoint:
    """The console panel reads this; a parseable-but-dead credentials file
    must not render as a healthy login."""

    @pytest.mark.asyncio
    async def test_dead_chain_reports_logged_out_with_a_reason(
        self,
        dirs,
        monkeypatch,
    ):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: dirs["own"],
        )
        _patch_token_endpoint(
            monkeypatch,
            [_StubResponse(400, INVALID_GRANT)],
        )
        await ClaudeAuth(dirs["own"]).ensure_fresh()  # condemns the chain

        status = await claude_oauth_login_status()

        assert status.logged_in is False
        assert "Refresh token expired" in (status.error or "")

    @pytest.mark.asyncio
    async def test_healthy_chain_still_reports_logged_in(
        self,
        dirs,
        monkeypatch,
    ):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_creds(
            dirs["own"],
            access="sk-ant-oat01-own-GOOD",
            refresh="sk-ant-ort01-own-LIVE",
            expires_in_h=7,
        )
        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: dirs["own"],
        )

        status = await claude_oauth_login_status()

        assert status.logged_in is True
        assert status.error is None


class TestLoginStatusBannerState:
    """The console banner keys off ``state``.  ``logged_in`` alone cannot
    drive it: a dead chain that is still limping on a borrowed token and
    one with nothing left to borrow are both ``logged_in=False``, but only
    the second is an outage right now."""

    @pytest.mark.asyncio
    async def test_dead_chain_with_a_fresh_lender_is_borrowed(
        self,
        dirs,
        monkeypatch,
    ):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: dirs["own"],
        )
        claude_auth._DEAD_REFRESH_TOKENS.add("sk-ant-ort01-own-DEAD")

        status = await claude_oauth_login_status()

        assert status.state == "borrowed"
        assert status.borrowed_from == str(dirs["cli"])

    @pytest.mark.asyncio
    async def test_dead_chain_with_a_stale_lender_is_expired(
        self,
        dirs,
        monkeypatch,
    ):
        """This is the state that turns into "Internal error" replies —
        the banner must not call it a stopgap."""
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_creds(
            dirs["cli"],
            access="sk-ant-oat01-cli-STALE",
            refresh="sk-ant-ort01-cli-PRECIOUS",
            expires_in_h=-1,
        )
        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: dirs["own"],
        )
        claude_auth._DEAD_REFRESH_TOKENS.add("sk-ant-ort01-own-DEAD")

        status = await claude_oauth_login_status()

        assert status.state == "expired"
        assert status.borrowed_from is None
        assert "borrowed" not in (status.error or "")

    @pytest.mark.asyncio
    async def test_healthy_chain_is_ok(self, dirs, monkeypatch):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_creds(
            dirs["own"],
            access="sk-ant-oat01-own-GOOD",
            refresh="sk-ant-ort01-own-LIVE",
            expires_in_h=7,
        )
        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: dirs["own"],
        )

        status = await claude_oauth_login_status()

        assert status.state == "ok"

    @pytest.mark.asyncio
    async def test_never_logged_in_is_missing_not_expired(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Installs that never used claude-oauth must not get a red
        banner, so "no file" has to stay distinguishable from "died"."""
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: tmp_path / "nowhere" / ".credentials.json",
        )

        status = await claude_oauth_login_status()

        assert status.state == "missing"

    def test_peeking_the_lender_never_mutates_the_auth(self, dirs):
        """The status endpoint must report, not act: peeking must leave
        the in-memory credentials exactly as loaded."""
        auth = ClaudeAuth(dirs["own"])
        before = auth._creds

        left = claude_auth.cli_borrow_seconds_left(dirs["own"])

        assert left is not None and left > 0
        assert auth._creds is before


class TestLongLivedToken:
    """A ``setup-token``-style login has no refresh chain.  That is the
    point — the chain is what hard-expires every few weeks — so the loader
    must accept it, and nothing may try to refresh it."""

    def test_loads_a_token_that_has_no_refresh_token(self, tmp_path):
        path = _write_long_lived(
            tmp_path / "copaw" / ".credentials.json",
            access="sk-ant-oat01-YEAR",
            expires_in_days=300,
        )

        creds = ClaudeAuth(path)._creds

        assert creds is not None
        assert creds.access_token == "sk-ant-oat01-YEAR"
        assert creds.is_long_lived is True

    @pytest.mark.asyncio
    async def test_a_valid_one_is_served_without_the_token_endpoint(
        self,
        tmp_path,
        monkeypatch,
    ):
        calls = _patch_token_endpoint(monkeypatch, [])
        path = _write_long_lived(
            tmp_path / "copaw" / ".credentials.json",
            access="sk-ant-oat01-YEAR",
            expires_in_days=300,
        )

        creds = await ClaudeAuth(path).ensure_fresh()

        assert creds.access_token == "sk-ant-oat01-YEAR"
        assert calls == []

    @pytest.mark.asyncio
    async def test_an_expired_one_falls_back_instead_of_refreshing(
        self,
        dirs,
        monkeypatch,
    ):
        calls = _patch_token_endpoint(monkeypatch, [])
        _write_long_lived(
            dirs["own"],
            access="sk-ant-oat01-YEAR-OLD",
            expires_in_days=-1,
        )

        creds = await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert creds.is_borrowed is True
        assert calls == []

    @pytest.mark.asyncio
    async def test_an_expired_one_with_nothing_to_borrow_says_relogin(
        self,
        dirs,
        monkeypatch,
    ):
        calls = _patch_token_endpoint(monkeypatch, [])
        _write_long_lived(
            dirs["own"],
            access="sk-ant-oat01-YEAR-OLD",
            expires_in_days=-1,
        )
        _write_creds(
            dirs["cli"],
            access="sk-ant-oat01-cli-STALE",
            refresh="sk-ant-ort01-cli-PRECIOUS",
            expires_in_h=-1,
        )

        with pytest.raises(ClaudeOAuthChainExpired, match="Re-login"):
            await ClaudeAuth(dirs["own"]).ensure_fresh()

        assert calls == []

    def test_a_new_refresh_token_drops_the_old_ones_expiry(self, tmp_path):
        """``refreshTokenExpiresAt`` described the superseded token.  Left
        behind, it dates a live chain as long dead — which misdirects the
        next person reading the file to diagnose an outage."""
        path = _write_creds(
            tmp_path / "copaw" / ".credentials.json",
            access="sk-ant-oat01-OLD",
            refresh="sk-ant-ort01-OLD",
            expires_in_h=-1,
        )
        raw = json.loads(path.read_text())
        raw["claudeAiOauth"]["refreshTokenExpiresAt"] = 1
        path.write_text(json.dumps(raw))

        claude_auth.save_login(
            path,
            access_token="sk-ant-oat01-YEAR",
            refresh_token="sk-ant-ort01-NEW",
            expires_in=31536000,
        )

        oauth = json.loads(path.read_text())["claudeAiOauth"]
        assert oauth["refreshToken"] == "sk-ant-ort01-NEW"
        assert "refreshTokenExpiresAt" not in oauth

    def test_saving_one_drops_the_dead_chain_it_replaces(self, tmp_path):
        """A leftover refreshToken would make the loader treat the new
        token as a refreshable chain — and the old token is dead, so it
        would drop straight back into the borrow path."""
        path = _write_creds(
            tmp_path / "copaw" / ".credentials.json",
            access="sk-ant-oat01-OLD",
            refresh="sk-ant-ort01-OLD-DEAD",
            expires_in_h=-1,
        )
        raw = json.loads(path.read_text())
        raw["claudeAiOauth"]["refreshTokenExpiresAt"] = 1
        path.write_text(json.dumps(raw))

        claude_auth.save_login(
            path,
            access_token="sk-ant-oat01-YEAR",
            refresh_token=None,
            expires_in=31536000,
        )

        oauth = json.loads(path.read_text())["claudeAiOauth"]
        assert "refreshToken" not in oauth
        assert "refreshTokenExpiresAt" not in oauth
        assert ClaudeAuth(path)._creds.is_long_lived is True


class TestLongLivedLoginStatus:
    """Without a chain there is nothing to keep alive, so the only thing
    worth warning about is the calendar."""

    @staticmethod
    def _point_at(monkeypatch, path):
        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: path,
        )

    @pytest.mark.asyncio
    async def test_far_from_expiry_is_ok(self, dirs, monkeypatch):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_long_lived(dirs["own"], access="a", expires_in_days=300)
        self._point_at(monkeypatch, dirs["own"])

        status = await claude_oauth_login_status()

        assert status.state == "ok"
        assert status.logged_in is True

    @pytest.mark.asyncio
    async def test_within_two_weeks_is_expiring(self, dirs, monkeypatch):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_long_lived(dirs["own"], access="a", expires_in_days=10)
        self._point_at(monkeypatch, dirs["own"])

        status = await claude_oauth_login_status()

        assert status.state == "expiring"
        assert status.logged_in is True
        assert 9 * 86400 < status.expires_in_s <= 10 * 86400

    @pytest.mark.asyncio
    async def test_a_year_token_that_also_got_a_refresh_token_still_warns(
        self,
        dirs,
        monkeypatch,
    ):
        """Anthropic answered the first real console login with a one-year
        access token *and* a refresh token.  The warning has to key off the
        remaining lifetime, not off the refresh token being absent."""
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_creds(
            dirs["own"],
            access="sk-ant-oat01-YEAR",
            refresh="sk-ant-ort01-ALSO-ISSUED",
            expires_in_h=10 * 24,
        )
        self._point_at(monkeypatch, dirs["own"])

        status = await claude_oauth_login_status()

        assert status.state == "expiring"

    @pytest.mark.asyncio
    async def test_past_expiry_with_a_fresh_lender_is_borrowed(
        self,
        dirs,
        monkeypatch,
    ):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_long_lived(dirs["own"], access="a", expires_in_days=-1)
        self._point_at(monkeypatch, dirs["own"])

        status = await claude_oauth_login_status()

        assert status.state == "borrowed"

    @pytest.mark.asyncio
    async def test_past_expiry_with_a_stale_lender_is_expired(
        self,
        dirs,
        monkeypatch,
    ):
        from qwenpaw.app.routers.providers import claude_oauth_login_status

        _write_long_lived(dirs["own"], access="a", expires_in_days=-1)
        _write_creds(
            dirs["cli"],
            access="sk-ant-oat01-cli-STALE",
            refresh="sk-ant-ort01-cli-PRECIOUS",
            expires_in_h=-1,
        )
        self._point_at(monkeypatch, dirs["own"])

        status = await claude_oauth_login_status()

        assert status.state == "expired"
        assert "Refresh token" not in (status.error or "")


class TestKeepalive:
    @pytest.mark.asyncio
    async def test_disabled_interval_returns_immediately(self):
        # Must not hang; a 0/negative interval is the documented off switch.
        await claude_auth.keepalive_loop(0)

    @pytest.mark.asyncio
    async def test_refreshes_an_expiring_token_without_inference(
        self,
        dirs,
        monkeypatch,
    ):
        """The keepalive's job is to rotate the chain, and it must do so
        via the token endpoint alone — no model quota burned."""
        calls = _patch_token_endpoint(
            monkeypatch,
            [
                _StubResponse(
                    200,
                    {
                        "access_token": "sk-ant-oat01-own-KEPT",
                        "refresh_token": "sk-ant-ort01-own-KEPT",
                        "expires_in": 28799,
                    },
                ),
            ],
        )
        monkeypatch.setattr(
            claude_auth,
            "_resolve_credentials_path",
            lambda: dirs["own"],
        )

        class _StopLoop(BaseException):
            """Breaks the infinite loop after one iteration.  BaseException
            so the loop's ``except Exception`` doesn't swallow it."""

        slept: list[float] = []

        async def _fake_sleep(delay):
            slept.append(delay)
            raise _StopLoop

        monkeypatch.setattr(claude_auth.asyncio, "sleep", _fake_sleep)

        with pytest.raises(_StopLoop):
            await claude_auth.keepalive_loop(3600)

        assert len(calls) == 1
        assert calls[0]["url"].endswith("/v1/oauth/token")
        assert slept == [3600]


# ---------------------------------------------------------------- #
# save_login (console-driven /login)                                #
# ---------------------------------------------------------------- #


class TestSaveLogin:
    """``save_login`` is what the console's OAuth panel calls after it
    exchanges a pasted authorization code.  It must land a file that the
    *running* ClaudeAuth picks up with no restart, which means writing
    every field ``_load()`` hard-requires."""

    def test_writes_a_file_the_loader_accepts(self, tmp_path):
        path = tmp_path / "copaw" / ".credentials.json"

        claude_auth.save_login(
            path,
            access_token="sk-ant-oat01-NEW",
            refresh_token="sk-ant-ort01-NEW",
            expires_in=28799,
            scopes=["user:inference", "user:profile"],
            subscription_type="max",
        )

        creds = claude_auth.ClaudeAuth(path)._creds
        assert creds is not None
        assert creds.access_token == "sk-ant-oat01-NEW"
        assert creds.refresh_token == "sk-ant-ort01-NEW"
        assert creds.seconds_until_expiry > 28000

    def test_credentials_file_is_not_world_readable(self, tmp_path):
        path = tmp_path / "copaw" / ".credentials.json"

        claude_auth.save_login(
            path,
            access_token="sk-ant-oat01-NEW",
            refresh_token="sk-ant-ort01-NEW",
            expires_in=28799,
        )

        assert (path.stat().st_mode & 0o077) == 0

    def test_retires_the_condemned_token_it_replaces(self, tmp_path):
        """``_DEAD_REFRESH_TOKENS`` is module-level and never pruned, so a
        login that supersedes a condemned token must retire it — otherwise
        every re-login leaks an entry and a token the endpoint later
        re-issues would be refused without ever being tried."""
        path = tmp_path / "copaw" / ".credentials.json"
        _write_creds(
            path,
            access="sk-ant-oat01-OLD",
            refresh="sk-ant-ort01-OLD-DEAD",
            expires_in_h=-1,
        )
        claude_auth._DEAD_REFRESH_TOKENS.add("sk-ant-ort01-OLD-DEAD")

        claude_auth.save_login(
            path,
            access_token="sk-ant-oat01-NEW",
            refresh_token="sk-ant-ort01-NEW",
            expires_in=28799,
        )

        assert (
            "sk-ant-ort01-OLD-DEAD" not in claude_auth._DEAD_REFRESH_TOKENS
        )

    def test_preserves_unrelated_fields_already_in_the_file(self, tmp_path):
        """Anthropic writes fields we do not model (rateLimitTier,
        refreshTokenExpiresAt).  Dropping them on login would silently
        degrade what the CLI and copaw can read back."""
        path = tmp_path / "copaw" / ".credentials.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "claudeAiOauth": {
                        "accessToken": "old",
                        "refreshToken": "old",
                        "expiresAt": 1,
                        "rateLimitTier": "default_max",
                    },
                },
            ),
        )

        claude_auth.save_login(
            path,
            access_token="sk-ant-oat01-NEW",
            refresh_token="sk-ant-ort01-NEW",
            expires_in=28799,
        )

        oauth = json.loads(path.read_text())["claudeAiOauth"]
        assert oauth["rateLimitTier"] == "default_max"
