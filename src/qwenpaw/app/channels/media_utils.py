# -*- coding: utf-8 -*-
"""Shared media URL utilities for channels.

Channels and tools call :func:`resolve_media_url` to turn a local media
path into whatever string the formatter / agent should see.  When the
QwenPaw media server is running (with or without a Cloudflare tunnel)
the function asks it to sign the path and returns a public (or loopback)
HTTPS URL that remote LLM endpoints can fetch without base64-encoding
the whole file.  When the server is unreachable or refuses the path
(outside its allowed directories), we fall back to the raw local path —
same as the historic behaviour, so existing callers never regress.

Single indirection point: view_video's fallback-model path uses this
too, keeping signing logic in one place.
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import httpx

logger = logging.getLogger(__name__)

# Env overrides for atypical deploys / tests.  Defaults target the
# local media server at its conventional port.
_MEDIA_SERVER_URL_ENV = "QWENPAW_MEDIA_SERVER_URL"
_MEDIA_SERVER_DEFAULT = "http://127.0.0.1:8089"
_MEDIA_SECRET_ENV = "QWENPAW_MEDIA_SECRET"
# Default sign TTL: 7 days.  Signed URLs end up in the assistant's
# conversation history, so any request that replays that history
# (server-side stores like ChatGPT's Responses API, or our own re-
# send paths) re-fetches the same URL on later turns.  1 hour broke
# same-day chats; 24 hours still broke multi-day sessions once
# view_image/view_video started putting signed URLs in context.
# HMAC-protected, so longer expiry isn't a public exposure: only
# callers with the URL can fetch.  Tunable via the
# ``QWENPAW_MEDIA_TTL_S`` env var for tighter / looser policies.
_DEFAULT_SIGN_TTL_S = int(
    os.environ.get("QWENPAW_MEDIA_TTL_S") or str(7 * 86400),
)


def _media_server_base() -> str:
    """Resolve the media-server origin for outbound ``/sign`` calls.

    Priority: env override (tests / atypical deploys) → CoPaw's
    loaded config (``media_server.server_url``) → hard-coded
    loopback default.  Reading from config means the resolver
    follows whatever port / host the operator configures without
    code changes.
    """
    env = os.environ.get(_MEDIA_SERVER_URL_ENV)
    if env:
        return env.rstrip("/")
    try:
        from ...config import load_config, get_config_path

        url = load_config(get_config_path()).media_server.server_url
        if url:
            return url.rstrip("/")
    except Exception:
        pass
    return _MEDIA_SERVER_DEFAULT.rstrip("/")


def _media_secret() -> str:
    """Resolve the media server auth secret.

    Priority: env override first (handy for tests), then whatever
    CoPaw has in its loaded config (``media_server.media_secret``).
    Empty string when unset — the server will reject but we still
    attempt the call so the caller sees the real 403 in debug logs.
    """
    env = os.environ.get(_MEDIA_SECRET_ENV)
    if env:
        return env
    try:
        from ...config import load_config, get_config_path

        return load_config(get_config_path()).media_server.media_secret or ""
    except Exception:
        return ""


async def sign_media_path(
    local_path: str,
    ttl_s: int = _DEFAULT_SIGN_TTL_S,
    auth: Optional[str] = None,
    timeout: float = 5.0,
) -> Optional[str]:
    """Ask the media server to sign an absolute file path and return a
    URL that fits within the server's tunnel policy (public HTTPS
    when a Cloudflare tunnel is active; ``http://127.0.0.1:8089/...``
    loopback otherwise).

    Returns ``None`` when the server isn't reachable, refuses the
    path (outside allowed directories, too large, wrong extension),
    or any other HTTP error — callers can then decide whether to
    fall through to the raw local path or abort.
    """
    if not local_path:
        return None
    try:
        params: dict = {"path": str(local_path), "ttl": ttl_s}
        if auth:
            params["auth"] = auth
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(
                f"{_media_server_base()}/sign",
                params=params,
            )
        if resp.status_code != 200:
            logger.debug(
                "sign_media_path: media_server /sign returned %d for %s: %s",
                resp.status_code,
                local_path,
                resp.text[:200],
            )
            return None
        body = resp.json()
        url = body.get("url")
        return url if isinstance(url, str) and url else None
    except Exception as e:
        logger.debug(
            "sign_media_path: media_server unreachable for %s: %s",
            local_path,
            e,
        )
        return None


async def resolve_media_url(local_path: str) -> str:
    """Return the media URL the agent should see for ``local_path``.

    Strategy:

    1. If the input already looks like an HTTP(S) or data URL, return
       it unchanged — nothing to sign.
    2. Otherwise try :func:`sign_media_path` with the auth secret
       from CoPaw's loaded config.  If the media server returns a
       URL, use it (the server's tunnel config decides whether it's
       public vs loopback).
    3. On any failure, return the raw local path — maintains the
       pre-signing behaviour so existing callers don't regress.

    The caller can still tell a remote URL from a local path by
    checking the ``http://`` / ``https://`` prefix on the return
    value, which is what :func:`view_video`'s Qwen-family path does
    to decide whether to route through the fallback model.
    """
    if not local_path:
        return str(local_path)
    text = str(local_path)

    # Already a URL or data URL — passthrough.
    if text.startswith(("http://", "https://", "data:")):
        return text

    # Signing is best-effort.  Back-compat: missing file still
    # returns the path (channels may upload it through other means
    # before the request goes out).
    if not os.path.exists(text):
        logger.debug("resolve_media_url: path does not exist: %s", text)
        return text

    signed = await sign_media_path(text, auth=_media_secret() or None)
    return signed or text


def _media_token_store_path() -> Path:
    """Return the path of the media server's persisted token store."""
    from ...constant import WORKING_DIR

    return Path(WORKING_DIR).expanduser() / "media_token_store.json"


def resolve_local_media_url(url: str) -> Optional[str]:
    """Reverse-lookup a signed QwenPaw media-server URL to its local path.

    Channels such as Signal and WhatsApp call :func:`resolve_media_url` to
    replace local media paths with ``https://<tunnel>/media?t=<token>&...``
    URLs.  Local-only consumers (e.g. third-party harness adapters) need the
    backing file on disk rather than a remote URL.

    Reads ``WORKING_DIR/media_token_store.json`` (written atomically by
    ``MediaServer``).  Returns the existing local file path when ``url`` is
    an HTTP(S) ``/media`` URL whose ``t`` token maps to an existing file,
    or ``None`` otherwise.
    """
    if not url or not isinstance(url, str):
        return None
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return None
    if parsed.path.rstrip("/") != "/media":
        return None
    tokens = parse_qs(parsed.query).get("t")
    token = tokens[0] if tokens else None
    if not token:
        return None
    try:
        store_path = _media_token_store_path()
        if not store_path.is_file():
            return None
        store = json.loads(store_path.read_text(encoding="utf-8"))
        if not isinstance(store, dict):
            return None
        entry = store.get(token)
        if not entry:
            return None
        path = (
            entry[0]
            if isinstance(entry, (list, tuple)) and entry
            else (entry if isinstance(entry, str) else None)
        )
        if isinstance(path, str) and path and Path(path).is_file():
            return path
        return None
    except (OSError, json.JSONDecodeError, ValueError):
        return None
