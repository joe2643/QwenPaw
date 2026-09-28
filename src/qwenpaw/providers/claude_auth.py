# -*- coding: utf-8 -*-
"""Claude Code OAuth credential loader + refresher.

Reads the shared ``~/.claude/.credentials.json`` file written by the
official ``claude`` CLI (Claude Code) and keeps the ``accessToken``
fresh by calling Anthropic's OAuth token endpoint when the token is
near expiry.  Mirrors ``codex_auth.py`` so the two OAuth paths stay
symmetric.

The file layout we expect (written by Claude Code login) ::

    {
      "claudeAiOauth": {
        "accessToken":      "sk-ant-oat01-...",
        "refreshToken":     "sk-ant-ort01-...",
        "expiresAt":        1756162077244,       # epoch ms
        "scopes":           ["user:inference", "user:profile"],
        "subscriptionType": "max"
      }
    }

Claude Code's OAuth requires the request to include ``Authorization:
Bearer ...`` (NOT ``x-api-key``) plus a specific ``anthropic-beta``
flag set, and the first ``system`` content block MUST be the literal
Claude Code identity string — without it, the Anthropic API rejects
the call as not coming from a trusted CLI.  See
``AnthropicProvider``'s OAuth mode for the system-prompt injection.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Public OAuth client id used by the official Claude Code CLI.  Not a
# secret — it's present in every public Claude-OAuth adapter (openclaw,
# opencode-claude-auth, ben-vargas gist).
CLAUDE_OAUTH_CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"

# Primary refresh endpoint.  ``console.anthropic.com/v1/oauth/token``
# and ``platform.claude.com/v1/oauth/token`` are known fallbacks but
# Cloudflare WAF blocks them from some headless egress IPs; claude.ai
# is the one the current ``opencode-claude-auth`` targets, so lead with
# that and let an env var override if a deployment needs otherwise.
DEFAULT_TOKEN_ENDPOINT = "https://claude.ai/v1/oauth/token"

# String that MUST appear as the first ``system`` content block when
# calling ``/v1/messages`` with an OAuth token.  Anthropic validates
# byte-equality, so do not edit this line.
CLAUDE_CODE_IDENTITY = (
    "You are Claude Code, Anthropic's official CLI for Claude."
)

# A recent Claude Code CLI version string, sent as ``claude-cli/<semver>``.
# Upstream DOES gate on it per model: newer models reject older clients
# with "Claude Code X does not support this model; version Y or newer is
# required" (claude-opus-5-5 needs >= 2.1.280).  Keep it at or near the
# current CLI release.
CLAUDE_CLI_VERSION = "2.1.283"

# Minimum required beta flags.  ``oauth-2025-04-20`` marks the request
# as OAuth-authed, ``claude-code-20250219`` marks it as coming from the
# CLI.  Missing either one → 401.  Other betas (interleaved-thinking,
# prompt-caching-scope, context-management) are feature-gates we stay
# out of unless a caller opts in.
CLAUDE_BASE_BETAS = (
    "claude-code-20250219,"
    "oauth-2025-04-20,"
    # Unlocks the 1-hour ``cache_control: {"ttl": "1h"}`` shape used by
    # ``ClaudeOAuthChatModel``.  Without this beta the SDK still accepts
    # the field but Anthropic silently degrades it back to the 5-minute
    # default — the breakpoints work, you just pay 1.25× write cost on
    # every 5-min boundary instead of every 1-hour boundary.
    "extended-cache-ttl-2025-04-11"
)

# Refresh the access_token this many seconds BEFORE ``expiresAt`` so an
# in-flight request never races the expiration edge.
REFRESH_SAFETY_MARGIN_S = 5 * 60

# A long-lived (``claude setup-token``-style) token has no chain to keep
# alive, so the only failure left is the calendar: start warning this long
# before it lapses.
LONG_LIVED_WARN_S = 14 * 24 * 60 * 60

# A refresh-chain access token never lives longer than this (observed 8h;
# ``_refresh`` assumes 10h when the endpoint omits ``expires_in``).  More
# time left than this means a long-lived token, even when Anthropic also
# issued a refresh token alongside it.
CHAIN_ACCESS_TOKEN_MAX_S = 12 * 60 * 60

# How often the keepalive loop pokes ``ensure_fresh()``.  Rationale: the
# access_token lives 8h (observed ``expires_in`` is always 28799s) while
# the *refresh* token dies after some days of non-use — measured on this
# deployment as "survives 2d3h idle, dead after 13d idle" (2026-08-11).
# Refresh tokens rotate on every use, so any traffic at all keeps the
# chain alive; the outage happened because nothing called claude-opus for
# 13 days.  A 4h tick means the token is refreshed within 4h of expiring,
# i.e. the chain rotates 2-3x/day for ~3 HTTP calls/day of cost.
KEEPALIVE_INTERVAL_S = 4 * 60 * 60

# ``ensure_fresh`` gives up this many seconds after a keepalive failure
# before trying again, so a transient network blip doesn't wait 4h.
KEEPALIVE_RETRY_INTERVAL_S = 15 * 60

# Refresh tokens the OAuth endpoint has told us are dead (``invalid_grant``).
# Module-level because ``AnthropicProvider._get_oauth()`` builds a *fresh*
# ``ClaudeAuth`` per model call — without this every call would burn a
# doomed HTTP round-trip before falling back.
_DEAD_REFRESH_TOKENS: set[str] = set()

# Throttle for the "running on a borrowed token" warning; same reason as
# above — per-call instances would otherwise log it on every single turn.
_BORROW_WARN_INTERVAL_S = 10 * 60
_last_borrow_warn_at: float = 0.0


class ClaudeOAuthChainExpired(RuntimeError):
    """copaw's own refresh-token chain is dead and nothing could be
    borrowed.  Carries the exact re-login command so the error surfaced
    in a channel reply is actionable instead of a bare ``400``.
    """


def _resolve_credentials_path() -> Path:
    """Resolve the credentials file, honouring ``CLAUDE_CONFIG_DIR``."""
    home = os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude"
    return Path(os.path.expanduser(home)) / ".credentials.json"


def _cli_credentials_path() -> Path:
    """The *interactive* Claude Code CLI's credentials file — always
    ``~/.claude``, ignoring ``CLAUDE_CONFIG_DIR`` (which points at
    copaw's own isolated dir)."""
    return Path(os.path.expanduser("~/.claude")) / ".credentials.json"


def _cli_fallback_enabled() -> bool:
    return os.environ.get(
        "QWENPAW_CLAUDE_OAUTH_CLI_FALLBACK",
        "1",
    ).strip().lower() not in {"0", "false", "no", "off"}


def _relogin_hint(path: Path) -> str:
    return (
        f"CLAUDE_CONFIG_DIR={path.parent} claude   # then /login "
        "(NOT `claude setup-token` — it writes no refreshToken)"
    )


def _is_invalid_grant(resp: httpx.Response) -> bool:
    """True when a 400 from the token endpoint means "this refresh token
    is no good" rather than a transient/server-side failure.

    Observed body (2026-08-11)::

        {"error": "invalid_grant",
         "error_description": "Refresh token expired"}

    A malformed/HTML body (Cloudflare interstitial) is deliberately NOT
    treated as invalid_grant — we must not condemn a live refresh token
    on the strength of a WAF page.
    """
    try:
        return (resp.json() or {}).get("error") == "invalid_grant"
    except (ValueError, json.JSONDecodeError):
        return False


@dataclass
class _LenderPeek:
    """What borrowing from the CLI's credentials file *would* yield.

    ``problem`` is set when the lender exists but cannot be used; it is
    phrased for a log line.  Kept side-effect free so the console's
    status poll can ask "could we borrow?" without logging or mutating.
    """

    path: Path
    access_token: str = ""
    expires_at_ms: int = 0
    seconds_left: int = 0
    problem: str | None = None


def _peek_cli_lender(own_path: Path) -> _LenderPeek | None:
    """Inspect ``~/.claude``'s token for borrowing, without borrowing.

    Returns ``None`` when there is silently nothing to borrow from
    (fallback disabled, copaw *is* the CLI dir, no file, no token).
    """
    if not _cli_fallback_enabled():
        return None

    cli_path = _cli_credentials_path()
    try:
        # If copaw *is* the CLI dir there is nothing to borrow from —
        # the dead chain is the only chain.
        if cli_path.resolve() == own_path.resolve():
            return None
    except OSError:
        return None
    if not cli_path.exists():
        return None

    try:
        oauth = json.loads(cli_path.read_text()).get("claudeAiOauth") or {}
    except (OSError, json.JSONDecodeError) as exc:
        return _LenderPeek(
            path=cli_path,
            problem=f"cannot read fallback credentials {cli_path}: {exc}",
        )

    access = oauth.get("accessToken")
    expires_at = oauth.get("expiresAt")
    if not access or not isinstance(expires_at, (int, float)):
        return None

    left = int((int(expires_at) - time.time() * 1000) / 1000)
    if left <= REFRESH_SAFETY_MARGIN_S:
        return _LenderPeek(
            path=cli_path,
            seconds_left=left,
            problem=(
                f"fallback credentials {cli_path} are stale too "
                f"({left}s left) — cannot borrow.  Re-login: "
                f"{_relogin_hint(own_path)}"
            ),
        )
    return _LenderPeek(
        path=cli_path,
        access_token=str(access),
        expires_at_ms=int(expires_at),
        seconds_left=left,
    )


def cli_borrow_seconds_left(own_path: Path) -> int | None:
    """Seconds of life in the token copaw could borrow right now, or
    ``None`` if a dead chain would have nothing to fall back on."""
    lender = _peek_cli_lender(own_path)
    if lender is None or lender.problem:
        return None
    return lender.seconds_left


@dataclass
class ClaudeCredential:
    access_token: str
    refresh_token: str
    expires_at_ms: int
    credentials_path: Path
    scopes: list[str]
    subscription_type: str | None = None
    # Set when ``access_token`` was borrowed read-only from another
    # credentials file because our own chain expired.  Purely
    # informational — the borrow path never writes and never refreshes,
    # so the lender's chain is untouched.
    borrowed_from: Path | None = None

    @property
    def seconds_until_expiry(self) -> int:
        return max(0, int((self.expires_at_ms - time.time() * 1000) / 1000))

    @property
    def needs_refresh(self) -> bool:
        return self.seconds_until_expiry <= REFRESH_SAFETY_MARGIN_S

    @property
    def is_borrowed(self) -> bool:
        return self.borrowed_from is not None

    @property
    def is_long_lived(self) -> bool:
        """No refresh chain: a ``setup-token``-style token that simply
        runs until ``expires_at`` and is never refreshed."""
        return not self.refresh_token


class ClaudeAuth:
    """Stateful manager for ``~/.claude/.credentials.json``.

    Usage::

        auth = ClaudeAuth()                   # raises if not logged in
        headers = await auth.auth_headers()   # refreshes on demand
        kwargs  = await auth.client_kwargs()  # for anthropic.AsyncAnthropic
    """

    def __init__(self, credentials_path: Path | None = None) -> None:
        self._path = credentials_path or _resolve_credentials_path()
        # ``asyncio.Lock`` so concurrent ``ensure_fresh()`` callers in
        # the same event loop coalesce into one refresh round-trip —
        # otherwise they both see the token as ``needs_refresh``,
        # both POST to the OAuth endpoint, and the loser's rotated
        # refresh_token lands on disk, invalidating the winner's.
        self._lock = asyncio.Lock()
        self._creds: ClaudeCredential | None = None
        # mtime of credentials_path at the moment _load last read it.
        # ``ensure_fresh`` compares against current mtime so an
        # out-of-band rewrite by ``claude login`` / ``acpx claude``
        # (both rotate refreshToken) is picked up automatically —
        # without the check we keep using the rotated-away token and
        # the next refresh attempt 400s with ``invalid_grant``.
        self._loaded_mtime_ns: int = 0
        self._load()

    # ------------------------------------------------------------- #
    # Disk I/O                                                       #
    # ------------------------------------------------------------- #

    def _load(self) -> None:
        if not self._path.exists():
            raise FileNotFoundError(
                f"Claude Code credentials file not found: {self._path}. "
                "Run `claude login` once to populate it.",
            )
        self._loaded_mtime_ns = self._path.stat().st_mtime_ns
        raw = json.loads(self._path.read_text())
        oauth = raw.get("claudeAiOauth") or {}
        access = oauth.get("accessToken")
        # Optional: a long-lived (setup-token-style) login has no chain.
        refresh = oauth.get("refreshToken") or ""
        expires_at = oauth.get("expiresAt")
        if not access or not isinstance(expires_at, (int, float)):
            raise ValueError(
                f"Claude Code credentials file {self._path} is missing "
                "accessToken / expiresAt under 'claudeAiOauth' "
                "(re-run `claude login`?).",
            )

        self._creds = ClaudeCredential(
            access_token=str(access),
            refresh_token=str(refresh),
            expires_at_ms=int(expires_at),
            credentials_path=self._path,
            scopes=list(oauth.get("scopes") or []),
            subscription_type=oauth.get("subscriptionType"),
        )

    def _save(self, *, tokens: dict[str, Any]) -> None:
        """Write refreshed tokens back atomically, preserving other fields."""
        raw = json.loads(self._path.read_text())
        raw.setdefault("claudeAiOauth", {})
        raw["claudeAiOauth"].update(tokens)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(raw, indent=2))
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._path)
        # Track our own write so the next ensure_fresh doesn't see
        # the new mtime as foreign and force a reload of what we
        # just wrote (functionally harmless but wastes a load).
        try:
            self._loaded_mtime_ns = self._path.stat().st_mtime_ns
        except OSError:
            pass

    # ------------------------------------------------------------- #
    # Refresh                                                        #
    # ------------------------------------------------------------- #

    def _peek_disk_refresh_token(self) -> str | None:
        """Read just the refreshToken off disk without mutating state."""
        try:
            raw = json.loads(self._path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        token = (raw.get("claudeAiOauth") or {}).get("refreshToken")
        return str(token) if token else None

    def _borrow_cli_access_token(self) -> bool:
        """Last resort when our own chain is dead: run on the *interactive*
        Claude Code CLI's access_token.

        Strictly read-only — we copy the access_token into memory and never
        touch the lender's refresh_token.  That distinction is the whole
        point: claude.ai OAuth rotates refresh tokens, so *refreshing* with
        ``~/.claude``'s token would invalidate it and force the human to
        re-login their CLI (the exact collision the isolated
        ``CLAUDE_CONFIG_DIR`` exists to prevent).  Reading a still-valid
        access_token rotates nothing.

        Returns True when a usable token was adopted.
        """
        global _last_borrow_warn_at

        assert self._creds is not None
        lender = _peek_cli_lender(self._path)
        if lender is None:
            return False
        if lender.problem:
            logger.warning("[ClaudeAuth] %s", lender.problem)
            return False
        cli_path = lender.path
        left = lender.seconds_left

        self._creds = ClaudeCredential(
            access_token=lender.access_token,
            # Deliberately keep OUR (dead) refresh_token, never the
            # lender's: it keeps us in the borrow path on the next
            # expiry instead of silently hijacking their chain.
            refresh_token=self._creds.refresh_token,
            expires_at_ms=lender.expires_at_ms,
            credentials_path=self._path,
            scopes=self._creds.scopes,
            subscription_type=self._creds.subscription_type,
            borrowed_from=cli_path,
        )

        now = time.time()
        if now - _last_borrow_warn_at >= _BORROW_WARN_INTERVAL_S:
            _last_borrow_warn_at = now
            logger.warning(
                "[ClaudeAuth] %s has an expired refresh-token chain — "
                "running on a borrowed access_token from %s (%ds left, "
                "read-only, nothing rotated).  This is a stopgap: "
                "re-login with  %s",
                self._path,
                cli_path,
                left,
                _relogin_hint(self._path),
            )
        return True

    def _fall_back_or_raise(self) -> None:
        assert self._creds is not None
        long_lived = self._creds.is_long_lived
        if self._borrow_cli_access_token():
            return
        what = (
            "long-lived OAuth token" if long_lived else "OAuth refresh token"
        )
        why = (
            "it reached the end of its lifetime"
            if long_lived
            else "its hard expiry passed, or it sat idle too long"
        )
        raise ClaudeOAuthChainExpired(
            f"Claude {what} in {self._path} has expired ({why}) and no "
            f"usable token could be borrowed from {_cli_credentials_path()}. "
            f"Re-login with:  {_relogin_hint(self._path)}",
        )

    async def _on_invalid_grant(
        self,
        attempted: str,
        *,
        retry_on_rotation: bool,
    ) -> None:
        """Decide whether an ``invalid_grant`` means "someone else rotated
        under us" (recoverable) or "our chain is dead" (fall back).

        The first case is real: ``AnthropicProvider`` builds a fresh
        ``ClaudeAuth`` per model call, so the per-instance ``_lock`` cannot
        coalesce a model call racing the keepalive loop.  The loser sees
        ``invalid_grant`` for a token the winner already rotated away.
        Condemning the chain there would be a false positive, so re-read
        disk first and retry once with whatever landed.
        """
        assert self._creds is not None
        if retry_on_rotation:
            disk_token = self._peek_disk_refresh_token()
            if disk_token and disk_token != attempted:
                logger.info(
                    "[ClaudeAuth] invalid_grant on a refresh_token that has "
                    "since been rotated on disk by another refresher — "
                    "reloading and retrying once",
                )
                self._load()
                await self._refresh(retry_on_rotation=False)
                return

        logger.error(
            "[ClaudeAuth] refresh token in %s is expired/revoked "
            "(invalid_grant).  Re-login: %s",
            self._path,
            _relogin_hint(self._path),
        )
        _DEAD_REFRESH_TOKENS.add(attempted)
        self._fall_back_or_raise()

    async def _refresh(self, *, retry_on_rotation: bool = True) -> None:
        assert self._creds is not None
        endpoint = os.environ.get(
            "QWENPAW_CLAUDE_OAUTH_TOKEN_URL",
            DEFAULT_TOKEN_ENDPOINT,
        )
        logger.info(
            "[ClaudeAuth] refreshing access_token via %s (expires in %ds)",
            endpoint,
            self._creds.seconds_until_expiry,
        )
        attempted = self._creds.refresh_token
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                endpoint,
                data={
                    "grant_type": "refresh_token",
                    "client_id": CLAUDE_OAUTH_CLIENT_ID,
                    "refresh_token": attempted,
                },
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            if resp.status_code == 400 and _is_invalid_grant(resp):
                await self._on_invalid_grant(
                    attempted,
                    retry_on_rotation=retry_on_rotation,
                )
                return
            resp.raise_for_status()
            body = resp.json()

        new_access = body.get("access_token")
        new_refresh = body.get("refresh_token") or self._creds.refresh_token
        expires_in = body.get("expires_in")
        if not new_access:
            raise RuntimeError(
                "Claude OAuth refresh succeeded but no access_token in "
                f"response: {body!r}",
            )
        # ``expires_in`` is seconds; default to 10h (the value Claude
        # Code observes in practice) when missing.
        exp_ms = int(time.time() * 1000) + int(
            (expires_in if isinstance(expires_in, (int, float)) else 36_000)
            * 1000,
        )

        # Caller holds ``self._lock``; we update disk + in-memory
        # state together so the next ``needs_refresh`` check sees the
        # fresh token.
        self._save(
            tokens={
                "accessToken": new_access,
                "refreshToken": new_refresh,
                "expiresAt": exp_ms,
            },
        )
        self._creds = ClaudeCredential(
            access_token=new_access,
            refresh_token=new_refresh,
            expires_at_ms=exp_ms,
            credentials_path=self._path,
            scopes=self._creds.scopes,
            subscription_type=self._creds.subscription_type,
        )
        logger.info(
            "[ClaudeAuth] refreshed — new expiry in %ds",
            self._creds.seconds_until_expiry,
        )

    # ------------------------------------------------------------- #
    # Public API                                                     #
    # ------------------------------------------------------------- #

    async def ensure_fresh(self) -> ClaudeCredential:
        if self._creds is None:
            self._load()
        else:
            # Pick up out-of-band rewrites by the ``claude`` CLI or the
            # ACPX subprocess.  Both rotate ``refreshToken`` whenever
            # they refresh, so a stale in-memory copy would attempt
            # the next refresh with a now-invalid token and hit 400.
            try:
                disk_mtime = self._path.stat().st_mtime_ns
            except OSError:
                disk_mtime = self._loaded_mtime_ns
            if disk_mtime != self._loaded_mtime_ns:
                logger.info(
                    "[ClaudeAuth] credentials file mtime changed "
                    "(was %d, now %d) — reloading",
                    self._loaded_mtime_ns,
                    disk_mtime,
                )
                self._load()
        assert self._creds is not None
        # Lock the "check + refresh" pair so concurrent callers in the
        # same event loop coalesce into one refresh round-trip.
        async with self._lock:
            if self._creds.needs_refresh:
                if (
                    self._creds.is_long_lived
                    or self._creds.refresh_token in _DEAD_REFRESH_TOKENS
                ):
                    # Nothing to refresh with.  A long-lived token has no
                    # chain; a condemned one was refused by an earlier
                    # attempt — possibly in another ClaudeAuth instance,
                    # which is exactly why the set is module-level (the
                    # provider builds one per model call).  Skip the doomed
                    # round-trip and re-read the lender's file so we pick up
                    # whatever it last refreshed.
                    self._fall_back_or_raise()
                else:
                    await self._refresh()
            return self._creds

    def default_headers(self) -> dict[str, str]:
        """OAuth-specific headers that must be merged into every
        ``/v1/messages`` call.  Does NOT include ``Authorization``
        (the anthropic SDK builds that from ``auth_token``).
        """
        return {
            "anthropic-beta": CLAUDE_BASE_BETAS,
            "x-app": "cli",
            "user-agent": f"claude-cli/{CLAUDE_CLI_VERSION} (external, cli)",
        }

    async def auth_headers(self) -> dict[str, str]:
        """Full header bundle including ``Authorization``.  Use this
        when calling the API directly via httpx (e.g., smoke tests);
        when going through the anthropic SDK, prefer ``client_kwargs``
        + ``auth_token`` on the SDK client.
        """
        creds = await self.ensure_fresh()
        h = {
            "Authorization": f"Bearer {creds.access_token}",
            "anthropic-version": "2023-06-01",
        }
        h.update(self.default_headers())
        return h

    async def client_kwargs(self) -> dict[str, Any]:
        """kwargs to hand to ``anthropic.AsyncAnthropic(**kwargs)`` so
        every request is OAuth-authed with the correct headers."""
        creds = await self.ensure_fresh()
        return {
            "api_key": None,
            "auth_token": creds.access_token,
            "default_headers": self.default_headers(),
        }

    @property
    def access_token(self) -> str | None:
        return self._creds.access_token if self._creds else None


# -------------------------------------------------------------------------
# Login (console-driven)
# -------------------------------------------------------------------------


def save_login(
    path: Path,
    *,
    access_token: str,
    refresh_token: str | None,
    expires_in: float,
    scopes: list[str] | None = None,
    subscription_type: str | None = None,
) -> None:
    """Persist a freshly-authorized OAuth chain to ``path``.

    Written the same shape the ``claude`` CLI writes so both consumers
    can read it, and atomically so a reader never sees a half-file.
    ``ensure_fresh`` picks the result up via its mtime check, which is
    why a console login takes effect with **no service restart**.
    """
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    oauth = raw.get("claudeAiOauth")
    if not isinstance(oauth, dict):
        oauth = {}

    # The token this login supersedes may be sitting in the module-level
    # condemned set; leaving it there leaks an entry per re-login.
    superseded = oauth.get("refreshToken")
    if superseded:
        _DEAD_REFRESH_TOKENS.discard(str(superseded))

    oauth.update(
        {
            "accessToken": access_token,
            "expiresAt": int(time.time() * 1000) + int(expires_in * 1000),
        },
    )
    if refresh_token:
        oauth["refreshToken"] = refresh_token
    else:
        # A long-lived login replaces the chain outright.  A leftover dead
        # refreshToken would make the loader treat the new token as a
        # refreshable chain and route it straight into the borrow path.
        oauth.pop("refreshToken", None)
    # Whatever expiry is on disk described the superseded refresh token;
    # kept, it would date the new login as long dead.
    oauth.pop("refreshTokenExpiresAt", None)
    if scopes is not None:
        oauth["scopes"] = list(scopes)
    if subscription_type is not None:
        oauth["subscriptionType"] = subscription_type
    raw["claudeAiOauth"] = oauth

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(raw, indent=2))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    logger.info("[ClaudeAuth] login saved to %s", path)


# -------------------------------------------------------------------------
# Keepalive
# -------------------------------------------------------------------------


async def keepalive_loop(interval_s: int | None = None) -> None:
    """Poke ``ensure_fresh()`` on a timer so the refresh chain never idles out.

    Refresh tokens rotate on use and expire after some days *without* use,
    so the chain's health is a function of traffic, not of wall time.  This
    deployment lost it exactly that way: a nightly job happened to call
    claude-opus every day at 23:00, which incidentally kept the chain warm;
    when that job stopped routing to claude-opus on 2026-07-26 nothing else
    called it, and 13 days later the refresh token was dead.

    This makes the keepalive explicit rather than an accident of the model
    fallback order.  It costs one token-endpoint POST per expiry (~3/day)
    and never runs inference, so it burns no model quota.
    """
    interval = (
        interval_s
        if interval_s is not None
        else int(
            os.environ.get(
                "QWENPAW_CLAUDE_OAUTH_KEEPALIVE_S",
                KEEPALIVE_INTERVAL_S,
            ),
        )
    )
    if interval <= 0:
        logger.info("[ClaudeAuth] keepalive disabled (interval=%s)", interval)
        return

    logger.info("[ClaudeAuth] keepalive started (every %ds)", interval)
    warned_missing = False
    while True:
        delay = interval
        try:
            creds = await ClaudeAuth().ensure_fresh()
            warned_missing = False
            if creds.is_borrowed:
                logger.warning(
                    "[ClaudeAuth] keepalive: own chain still dead, running "
                    "borrowed from %s — re-login to restore: %s",
                    creds.borrowed_from,
                    _relogin_hint(creds.credentials_path),
                )
            else:
                logger.debug(
                    "[ClaudeAuth] keepalive ok — expires in %ds",
                    creds.seconds_until_expiry,
                )
        except (FileNotFoundError, ValueError) as exc:
            # Not logged in (or the file is malformed).  Keep looping at
            # the shorter cadence so a later `/login` is picked up, but
            # only say so once per outage.
            if not warned_missing:
                warned_missing = True
                logger.info("[ClaudeAuth] keepalive idle: %s", exc)
            delay = KEEPALIVE_RETRY_INTERVAL_S
        except ClaudeOAuthChainExpired as exc:
            # Dead chain and nothing to borrow — nothing a retry can fix,
            # so stay on the slow cadence and keep the reason visible.
            logger.error("[ClaudeAuth] keepalive: %s", exc)
        except Exception:  # pragma: no cover - defensive
            logger.warning(
                "[ClaudeAuth] keepalive refresh failed; retrying in %ds",
                KEEPALIVE_RETRY_INTERVAL_S,
                exc_info=True,
            )
            delay = KEEPALIVE_RETRY_INTERVAL_S
        await asyncio.sleep(delay)


def start_keepalive(interval_s: int | None = None) -> asyncio.Task:
    """Spawn :func:`keepalive_loop` as a background task."""
    return asyncio.create_task(
        keepalive_loop(interval_s),
        name="claude-oauth-keepalive",
    )


# -------------------------------------------------------------------------
# CLI smoke test — `python -m qwenpaw.providers.claude_auth`
# -------------------------------------------------------------------------


async def _smoke() -> None:
    auth = ClaudeAuth()
    creds = await auth.ensure_fresh()
    headers = await auth.auth_headers()
    masked = {
        k: (
            v[:12] + "..." + v[-6:]
            if k == "Authorization" and len(v) > 30
            else v
        )
        for k, v in headers.items()
    }
    print(f"credentials_path: {creds.credentials_path}")
    print(f"subscription:     {creds.subscription_type}")
    print(f"scopes:           {creds.scopes}")
    print(f"expires_in:       {creds.seconds_until_expiry}s")
    if creds.is_borrowed:
        print(f"BORROWED FROM:    {creds.borrowed_from}  (own chain expired)")
        print(f"re-login:         {_relogin_hint(creds.credentials_path)}")
    print(f"headers:          {masked}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_smoke())
