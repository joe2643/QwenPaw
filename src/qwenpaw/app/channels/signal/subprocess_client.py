# -*- coding: utf-8 -*-
"""Signal subprocess client: signal-cli jsonRpc over stdin/stdout.

Spawns `signal-cli -a <account> --output=json jsonRpc` as a child process and
speaks newline-delimited JSON-RPC 2.0 over its pipes. Replaces the previous
HTTP+SSE `SignalDaemon` (which required signal-cli running as an external
HTTP service).

Design notes:
- One subprocess per SignalChannel instance; lifecycle owned here.
- Requests keyed by auto-incrementing id, correlated via asyncio.Futures.
- Inbound notifications (method="receive") dispatched to on_notify callback.
- On process exit, supervisor respawns with backoff 5s → 60s.
"""
from __future__ import annotations

import asyncio
import base64
import glob
import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

NotifyCallback = Callable[[Dict[str, Any]], Awaitable[None]]

_RPC_TIMEOUT = 15.0
# ``send`` with a sticker and ``addStickerPack`` can block while
# signal-cli fetches a whole pack from the sticker CDN (the first send
# from a freshly uploaded 18-sticker pack took longer than 15 s).
# signal-cli still finishes such a request in the background, so a
# short timeout reported a failure for a sticker that was delivered
# and the agent's retry sent it twice.
_STICKER_RPC_TIMEOUT = 120.0
_BACKOFF_START = 5.0
_BACKOFF_MAX = 60.0
_TERM_GRACE_SEC = 3.0


def _iter_signal_cli_pids(
    account: str,
    *,
    _proc_dir_override: Optional[Path] = None,
) -> "list[int]":
    """Find signal-cli processes belonging to the current user that
    target ``account``.  Uses /proc (Linux only) so there's no new
    dependency on psutil.  Returns an empty list on non-Linux or
    when /proc is unreadable — safer to skip the probe than to
    raise and block spawn entirely.
    """
    import sys

    if not sys.platform.startswith("linux"):
        return []
    # ``_proc_dir_override`` is a test seam — production passes
    # nothing and we read the real ``/proc``.  Tests inject a
    # fake directory tree shaped like /proc to exercise the
    # account/PPid/cmdline filters without touching real procs.
    proc_dir_path = (
        _proc_dir_override if _proc_dir_override is not None else Path("/proc")
    )
    if not proc_dir_path.is_dir():
        return []
    my_uid = os.getuid()
    my_pid = os.getpid()
    hits: list[int] = []
    for entry in proc_dir_path.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            # Match UID first so we never touch another user's
            # processes even when the cmdline coincidentally looks
            # right.
            status = (entry / "status").read_text(encoding="utf-8")
        except OSError:
            continue
        if f"Uid:\t{my_uid}" not in status:
            continue
        # PPid filter: the only thing that should EVER be reaped is
        # a *true* orphan — i.e. signal-cli reparented to init (PPid
        # == 1) after a crash of its parent copaw.  Skip any
        # signal-cli whose parent is the current copaw process.
        # Without this filter, two concurrent supervise tasks (one
        # from a fresh agent hot-reload, one from the previous
        # workspace instance still finishing cleanup) reap each
        # other's freshly-spawned child as "foreign", producing the
        # tight respawn loop seen in prod (cycle <1s, exit 143).
        ppid: Optional[int] = None
        for line in status.splitlines():
            if line.startswith("PPid:"):
                try:
                    ppid = int(line.split()[1])
                except (IndexError, ValueError):
                    ppid = None
                break
        if ppid == my_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not cmdline:
            continue
        args = cmdline.split(b"\x00")
        if not any(b"signal-cli" in a for a in args):
            continue
        # ``-a <account>`` must appear so we only target the
        # contested account — a jsonRpc on a different phone number
        # is unrelated and must not be killed.
        arg_list = [a.decode("utf-8", "replace") for a in args if a]
        try:
            idx = arg_list.index("-a")
            if idx + 1 >= len(arg_list) or arg_list[idx + 1] != account:
                continue
        except ValueError:
            continue
        hits.append(pid)
    return hits


_SAFE_PACK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_STICKER_CACHE_EXTS = ("webp", "png", "gif", "jpg")


def _detect_sticker_ext(data: bytes) -> str:
    """Detect image file extension from magic bytes, defaulting to ``webp``."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    return "webp"


def _sticker_pack_uri(pack_id: str, pack_key: str) -> str:
    """Canonical sticker-pack install URI signal-cli's ``addStickerPack``
    expects.  Same fragment layout Signal Desktop ships in ``signal.art``
    share links — the RPC parses ``pack_id`` / ``pack_key`` from the
    fragment rather than taking them as separate fields.
    """
    return f"https://signal.art/addstickers/#pack_id={pack_id}&pack_key={pack_key}"


class SignalSubprocessClient:
    """signal-cli subprocess client speaking JSON-RPC over stdin/stdout."""

    def __init__(
        self,
        account: str,
        signal_cli_path: str = "signal-cli",
        extra_args: Optional[List[str]] = None,
        data_dir: Optional[Path | str] = None,
        java_home: str = "",
    ):
        self._account = account
        self._signal_cli_path = signal_cli_path
        self._java_home = java_home
        self._extra_args = list(extra_args or [])
        if data_dir is None or data_dir == "":
            self._data_dir: Optional[Path] = None
        else:
            self._data_dir = Path(data_dir).expanduser()
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._supervisor_task: Optional[asyncio.Task] = None
        self._notify_queue: Optional[asyncio.Queue[Dict[str, Any]]] = None
        self._notify_task: Optional[asyncio.Task] = None
        self._pending: Dict[int, asyncio.Future] = {}
        self._next_id = 1
        self._on_notify: Optional[NotifyCallback] = None
        self._connected = asyncio.Event()
        self._stopping = False
        self._write_lock = asyncio.Lock()

    # ── Public API ────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def account(self) -> str:
        return self._account

    async def connect(self, on_notify: NotifyCallback) -> bool:
        """Start supervisor; returns True if initial spawn succeeded."""
        if self._supervisor_task and not self._supervisor_task.done():
            return self._connected.is_set()
        self._on_notify = on_notify
        self._stopping = False
        if not self._binary_available():
            logger.error(
                "signal-cli not found (looked for %r). Signal channel disabled.\n"
                "  Install — pick the distribution for your platform:\n"
                "    Linux x86_64: download signal-cli-X.Y.Z-Linux-native.tar.gz\n"
                "                  (~97 MB, self-contained, no Java runtime needed)\n"
                "                  https://github.com/AsamK/signal-cli/releases\n"
                "    Linux ARM64 / macOS / Windows: download signal-cli-X.Y.Z.tar.gz\n"
                "                  (~98 MB JAR bundle, requires Java 21+)\n"
                "                  + brew install openjdk@21 (mac) /\n"
                "                    apt install openjdk-21-jre (Debian/Ubuntu) /\n"
                "                    MSI installer (Windows)\n"
                "  Then either put signal-cli on your $PATH or set\n"
                "  channels.signal.signal_cli_path to an absolute path in config.",
                self._signal_cli_path,
            )
            return False
        await self._preflight_version()
        self._supervisor_task = asyncio.create_task(
            self._supervise(),
            name="signal_supervisor",
        )
        # Wait for first successful spawn (or initial failure)
        try:
            await asyncio.wait_for(self._connected.wait(), timeout=10.0)
            return True
        except asyncio.TimeoutError:
            logger.error(
                "signal: subprocess failed to become ready within 10s",
            )
            return False

    async def disconnect(self) -> None:
        """Stop supervisor and terminate subprocess."""
        self._stopping = True
        if self._supervisor_task:
            self._supervisor_task.cancel()
            try:
                await self._supervisor_task
            except (asyncio.CancelledError, Exception):
                pass
            self._supervisor_task = None
        await self._terminate_proc()
        if self._notify_task:
            self._notify_task.cancel()
            try:
                await self._notify_task
            except (asyncio.CancelledError, Exception):
                pass
            self._notify_task = None
        self._notify_queue = None
        self._connected.clear()
        # Fail any remaining pending futures
        self._fail_pending(
            ConnectionResetError("signal subprocess disconnected"),
        )
        logger.info("signal: subprocess client stopped")

    async def call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = _RPC_TIMEOUT,
    ) -> Any:
        """Issue a JSON-RPC request and await the response."""
        if (
            not self._connected.is_set()
            or not self._proc
            or self._proc.returncode is not None
        ):
            raise ConnectionError("signal subprocess not connected")
        req_id = self._next_id
        self._next_id += 1
        payload: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params:
            payload["params"] = params
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[req_id] = fut
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            async with self._write_lock:
                assert self._proc.stdin is not None
                self._proc.stdin.write(line.encode("utf-8"))
                await self._proc.stdin.drain()
        except Exception as e:
            self._pending.pop(req_id, None)
            raise ConnectionError(f"signal stdin write failed: {e}") from e
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise
        finally:
            self._pending.pop(req_id, None)

    # ── Convenience RPCs ──────────────────────────────────────────────

    async def send_message(
        self,
        target: str,
        text: str,
        is_group: bool = False,
        quote_timestamp: int = 0,
        quote_author: str = "",
        attachments: Optional[List[str]] = None,
        text_style: Optional[List[str]] = None,
        mentions: Optional[List[str]] = None,
    ) -> Optional[int]:
        """Send a Signal message. Returns sent timestamp on success."""
        params: Dict[str, Any] = {"account": self._account}
        if text:
            params["message"] = text
        if text_style:
            params["text-style"] = text_style
        if mentions:
            params["mention"] = mentions
        if is_group:
            params["groupId"] = target
        else:
            params["recipients"] = [target]
        if quote_timestamp and quote_author:
            params["quoteTimestamp"] = quote_timestamp
            params["quoteAuthor"] = quote_author
        if attachments:
            params["attachments"] = attachments
        try:
            result = await self.call("send", params)
        except Exception as e:
            logger.error("signal: send failed to %s: %s", target, e)
            return None
        if isinstance(result, dict) and "timestamp" in result:
            return int(result["timestamp"])
        logger.error("signal: unexpected send result: %r", result)
        return None

    async def send_reaction(
        self,
        target: str,
        emoji: str,
        target_author: str,
        target_timestamp: int,
        is_group: bool = False,
        remove: bool = False,
    ) -> bool:
        params: Dict[str, Any] = {
            "account": self._account,
            "emoji": emoji,
            "targetAuthor": target_author,
            "targetTimestamp": target_timestamp,
        }
        if remove:
            params["remove"] = True
        if is_group:
            params["groupId"] = target
        else:
            params["recipients"] = [target]
        try:
            await self.call("sendReaction", params)
            return True
        except Exception as e:
            logger.error("signal: sendReaction failed: %s", e)
            return False

    async def send_typing(
        self,
        target: str,
        start: bool = True,
        is_group: bool = False,
    ) -> None:
        method = "sendTyping" if start else "stopTyping"
        params: Dict[str, Any] = {"account": self._account}
        if is_group:
            params["groupId"] = target
        else:
            params["recipients"] = [target]
        try:
            await self.call(method, params)
        except Exception:
            # Typing is best-effort
            pass

    def _signal_cli_data_dir(self) -> Path:
        """Return signal-cli's active config/data directory."""
        if self._data_dir is not None:
            return self._data_dir
        return Path.home() / ".local" / "share" / "signal-cli"

    def _copy_local_sticker(
        self,
        pack_id: str,
        sticker_id: int,
        dest_dir: Path,
    ) -> Optional[Path]:
        """Fast path: copy a sticker already cached by signal-cli under
        ``<data_dir>/stickers/<pack_id>/<sticker_id>`` into ``dest_dir``.

        signal-cli auto-downloads inbound sticker packs to its local store
        before emitting the ``receive`` notification.  Copying into
        ``dest_dir`` keeps media-server signing working while avoiding a
        redundant base64 ``getSticker`` JSON-RPC round-trip.
        """
        if sticker_id < 0 or not _SAFE_PACK_ID_RE.fullmatch(pack_id):
            return None
        stickers_dir = self._signal_cli_data_dir() / "stickers"
        candidate = stickers_dir / pack_id / str(sticker_id)
        try:
            if not candidate.is_file():
                return None
            if not candidate.resolve().is_relative_to(stickers_dir.resolve()):
                return None
            raw = candidate.read_bytes()
        except OSError as e:
            logger.warning(
                "signal: failed reading local sticker %s:%s: %r",
                pack_id[:12],
                sticker_id,
                e,
            )
            return None
        if not raw:
            return None
        ext = _detect_sticker_ext(raw)
        dest = dest_dir / f"signal_sticker_{pack_id[:8]}_{sticker_id}.{ext}"
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            if not dest.is_file() or dest.stat().st_size != len(raw):
                dest.write_bytes(raw)
            return dest
        except OSError as e:
            logger.warning(
                "signal: failed copying local sticker %s:%s into %s: %r",
                pack_id[:12],
                sticker_id,
                dest_dir,
                e,
            )
            return None

    async def download_attachment(
        self,
        attachment_id: str,
        dest_dir: Path,
    ) -> Optional[Path]:
        """Download an attachment. signal-cli >=0.13 autosaves to
        <data_dir>/attachments/<id>; we try that first, then
        fall back to the getAttachment RPC (which returns base64 data).

        The returned path is **always** placed under ``dest_dir`` —
        the callers rely on the media server being able to sign it,
        and the media server's ``allowed_dirs`` allow-list covers
        CoPaw's channel dirs but not signal-cli's default autosave
        location.  When signal-cli has already decoded the blob to
        its own attachments dir we copy it across rather than
        pointing at the original; the signal-cli directory still
        acts as a secondary cache.
        """
        # Fast path: file already saved by signal-cli — copy into
        # dest_dir so media-server signing + resolve_media_url work.
        default_dir = self._signal_cli_data_dir() / "attachments"
        candidate = default_dir / attachment_id
        if candidate.is_file():
            try:
                dest_dir.mkdir(parents=True, exist_ok=True)
                # Preserve the signal-cli filename (already includes
                # extension for modern signal-cli versions — e.g.
                # ``<id>.jpg``).  Fall back to the bare id when not.
                dest = dest_dir / candidate.name
                if (
                    not dest.exists()
                    or dest.stat().st_size != candidate.stat().st_size
                ):
                    import shutil

                    shutil.copy2(candidate, dest)
                return dest
            except Exception as e:
                logger.warning(
                    "signal: failed to copy attachment %s into %s: %s "
                    "— falling back to signal-cli path",
                    attachment_id,
                    dest_dir,
                    e,
                )
                return candidate
        # RPC fallback
        try:
            result = await self.call(
                "getAttachment",
                {"account": self._account, "id": attachment_id},
            )
        except Exception as e:
            logger.error("signal: getAttachment failed: %s", e)
            return None
        if isinstance(result, str):
            p = Path(result)
            return p if p.is_file() else None
        if isinstance(result, dict) and result.get("data"):
            dest_dir.mkdir(parents=True, exist_ok=True)
            ctype = result.get("contentType", "application/octet-stream")
            ext = ctype.split("/")[-1] or "bin"
            dest = dest_dir / f"signal_att_{attachment_id[:8]}.{ext}"
            try:
                dest.write_bytes(base64.b64decode(result["data"]))
            except Exception as e:
                logger.error("signal: attachment decode failed: %s", e)
                return None
            return dest
        return None

    async def list_sticker_packs(self) -> List[Dict[str, Any]]:
        """List known sticker packs (installed + uploaded by this account).

        signal-cli's ``listStickerPacks`` returns an array of
        ``{packId, packKey, title, author, installed, stickers:
        [{id, emoji, contentType, fileName}]}`` objects.  We
        forward the raw list verbatim — the tool wrapper shapes it
        into something the agent can reason about.  Empty list on
        error (the RPC is read-only, so callers treat it as "no
        packs" rather than surfacing the subprocess failure).
        """
        try:
            result = await self.call("listStickerPacks")
        except Exception as e:
            logger.warning("signal: listStickerPacks failed: %s", e)
            return []
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            packs = result.get("packs")
            if isinstance(packs, list):
                return packs
        logger.warning(
            "signal: listStickerPacks returned unexpected shape: %r",
            type(result).__name__,
        )
        return []

    async def add_sticker_pack(
        self,
        pack_id: str,
        pack_key: str,
    ) -> bool:
        """Install a sticker pack by id + key.  Equivalent to
        tapping a signal.art share link.  Idempotent — re-installing
        an already-installed pack returns success.

        Raises ``TimeoutError`` when signal-cli does not answer within
        ``_STICKER_RPC_TIMEOUT``: the install may still complete in
        the background, so callers must not report it as a plain
        failure.
        """
        try:
            await self.call(
                "addStickerPack",
                {"uri": _sticker_pack_uri(pack_id, pack_key)},
                timeout=_STICKER_RPC_TIMEOUT,
            )
            return True
        except TimeoutError:
            logger.warning(
                "signal: addStickerPack %s timed out after %.0fs "
                "(signal-cli may still finish it)",
                pack_id[:12],
                _STICKER_RPC_TIMEOUT,
            )
            raise
        except Exception as e:
            logger.error(
                "signal: addStickerPack %s failed: %r",
                pack_id[:12],
                e,
            )
            return False

    async def upload_sticker_pack(self, manifest_path: str) -> Optional[str]:
        """Upload a sticker pack from a directory (containing
        ``manifest.json`` + numbered ``<id>.webp`` files) or a zip.

        Returns the signal.art share URL on success — callers parse
        that URL for ``pack_id`` + ``pack_key``.  Returns ``None`` on
        any RPC failure; the caller is expected to surface that to
        the agent so it can retry or show the user a specific error.
        """
        try:
            result = await self.call(
                "uploadStickerPack",
                {"path": manifest_path},
                timeout=120.0,
            )
        except Exception as e:
            # ``repr(e)`` so a bare ``asyncio.TimeoutError()`` (empty
            # str) doesn't silently log ``signal: uploadStickerPack
            # failed: `` with no diagnostic — the symptom we hit when
            # two subprocess daemons raced for the account lock.
            logger.error(
                "signal: uploadStickerPack failed: %s",
                repr(e),
            )
            return None
        # signal-cli returns either a bare URL string or
        # ``{"url": "..."}`` depending on version.  Tolerate both.
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            url = result.get("url") or result.get("packUrl")
            if isinstance(url, str):
                return url
        logger.warning(
            "signal: uploadStickerPack returned unexpected shape: %r",
            type(result).__name__,
        )
        return None

    async def send_sticker_message(
        self,
        target: str,
        pack_id: str,
        sticker_id: int,
        is_group: bool = False,
    ) -> Optional[int]:
        """Send a sticker by pack reference.  ``pack_id`` + ``sticker_id``
        must correspond to a pack the *sender* has access to (either
        installed or uploaded by this account); the recipient auto-
        fetches the sticker from Signal's sticker CDN on receipt.

        Raises ``TimeoutError`` when signal-cli does not answer within
        ``_STICKER_RPC_TIMEOUT``: the sticker may already have been
        delivered, so callers must not retry the send.
        """
        params: Dict[str, Any] = {
            "account": self._account,
            "sticker": f"{pack_id}:{sticker_id}",
        }
        if is_group:
            params["groupId"] = target
        else:
            # signal-cli JSON-RPC docs/examples use singular
            # ``recipient`` (array) for the ``send`` method.  The
            # server-side JsonRpcNamespace also accepts plural
            # ``recipients`` as a compatibility fallback, but using
            # the documented key avoids version-specific ambiguity
            # around sticker sends.
            params["recipient"] = [target]
        # Log the raw RPC params (minus account) at INFO so we can
        # tell from copaw.log alone whether a "voice message instead
        # of sticker" report originated here or in some other code
        # path (e.g. ``send_message`` falling through with an
        # attachment the agent passed by mistake).
        logger.info(
            "signal: sending sticker via 'send' RPC: target=%s "
            "is_group=%s sticker=%s",
            target[:24],
            is_group,
            params["sticker"],
        )
        try:
            result = await self.call(
                "send",
                params,
                timeout=_STICKER_RPC_TIMEOUT,
            )
        except TimeoutError:
            logger.warning(
                "signal: send sticker %s:%s to %s timed out after %.0fs "
                "(it may still be delivered)",
                pack_id[:12],
                sticker_id,
                target[:20],
                _STICKER_RPC_TIMEOUT,
            )
            raise
        except Exception as e:
            logger.error(
                "signal: send sticker %s:%s to %s failed: %r",
                pack_id[:12],
                sticker_id,
                target[:20],
                e,
            )
            return None
        if isinstance(result, dict) and "timestamp" in result:
            return int(result["timestamp"])
        return None

    async def get_sticker(
        self,
        pack_id: str,
        sticker_id: int,
        dest_dir: Path,
        *,
        pack_key: Optional[str] = None,
        refresh: bool = False,
    ) -> Optional[Path]:
        """Fetch a single sticker by ``packId:stickerId``.

        Uses signal-cli's ``getSticker`` RPC, which returns the image
        base64-encoded.  When the pack isn't locally installed yet
        (``getSticker`` 500s with "StickerPackNotFoundException" or
        similar) and a ``pack_key`` is supplied, we try
        ``addStickerPack`` once and retry — this is the common case
        for an inbound sticker from a pack the bot has never seen.

        The sticker is persisted as
        ``signal_sticker_<pack_prefix>_<id>.webp`` under ``dest_dir``
        (lined up with :meth:`download_attachment` so the media
        server's ``allowed_dirs`` signing covers the path).  Returns
        ``None`` when the RPC can't produce bytes after both
        attempts.

        Caching: Signal sticker packs are **protocol-immutable**
        (``pack_id`` is the content hash), so a (pack_id, sticker_id)
        tuple always refers to the same webp bytes.  If the
        destination file already exists and is non-empty, we skip
        the RPC entirely — saves 50-300 KB of base64 + a round-trip
        per cached preview.  Pass ``refresh=True`` to force a
        re-download (useful only when a previous cache write was
        truncated for some reason).
        """
        if not refresh:
            for ext in _STICKER_CACHE_EXTS:
                cached = (
                    dest_dir
                    / f"signal_sticker_{pack_id[:8]}_{sticker_id}.{ext}"
                )
                if cached.is_file() and cached.stat().st_size > 0:
                    logger.debug(
                        "signal: sticker cache hit %s:%s → %s",
                        pack_id[:12],
                        sticker_id,
                        cached,
                    )
                    return cached

            local_dest = self._copy_local_sticker(
                pack_id,
                sticker_id,
                dest_dir,
            )
            if local_dest is not None:
                logger.debug(
                    "signal: sticker local cache hit %s:%s → %s",
                    pack_id[:12],
                    sticker_id,
                    local_dest,
                )
                return local_dest

        params = {"packId": pack_id, "stickerId": sticker_id}

        async def _rpc() -> Any:
            return await self.call("getSticker", params)

        try:
            result = await _rpc()
        except Exception as e:
            # Retry path: install-then-fetch when we have the key.
            if pack_key:
                try:
                    await self.call(
                        "addStickerPack",
                        {"uri": _sticker_pack_uri(pack_id, pack_key)},
                    )
                    result = await _rpc()
                except Exception as retry_exc:
                    local_dest = self._copy_local_sticker(
                        pack_id,
                        sticker_id,
                        dest_dir,
                    )
                    if local_dest is not None:
                        return local_dest
                    logger.warning(
                        "signal: getSticker %s:%s failed even after "
                        "addStickerPack: %r",
                        pack_id[:12],
                        sticker_id,
                        retry_exc,
                    )
                    return None
            else:
                logger.warning(
                    "signal: getSticker %s:%s failed: %r",
                    pack_id[:12],
                    sticker_id,
                    e,
                )
                return None

        # signal-cli may return the raw base64 string or a dict with
        # ``data`` key — mirror ``getAttachment`` handling.
        if isinstance(result, dict):
            payload = result.get("data") or result.get("sticker")
        else:
            payload = result
        if not isinstance(payload, str) or not payload:
            logger.warning(
                "signal: getSticker %s:%s returned no data: %r",
                pack_id[:12],
                sticker_id,
                type(result).__name__,
            )
            return None

        try:
            raw = base64.b64decode(payload)
        except Exception as e:
            logger.error("signal: sticker base64 decode failed: %r", e)
            return None

        ext = _detect_sticker_ext(raw)
        dest = dest_dir / f"signal_sticker_{pack_id[:8]}_{sticker_id}.{ext}"
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            if refresh:
                for old_ext in _STICKER_CACHE_EXTS:
                    if old_ext != ext:
                        stale = (
                            dest_dir
                            / f"signal_sticker_{pack_id[:8]}_{sticker_id}.{old_ext}"
                        )
                        stale.unlink(missing_ok=True)
            return dest
        except OSError as e:
            logger.error("signal: sticker write failed: %r", e)
            return None

    async def whoami(self) -> Optional[Dict[str, Any]]:
        try:
            return await self.call("version")
        except Exception:
            return None

    # ── Subprocess supervision ────────────────────────────────────────

    # Where an unpacked signal-cli release usually ends up. The release
    # tarball already ships ``bin/signal-cli``, a launcher that honours
    # ``JAVA_HOME`` — so finding it is enough, and users do not need to
    # hand-write a wrapper script just to point us at the JAR.
    _CLI_SEARCH_GLOBS = (
        "~/opt/signal-cli-*/bin/signal-cli",
        "~/.local/opt/signal-cli-*/bin/signal-cli",
        "~/.local/share/signal-cli/bin/signal-cli",
        "/opt/signal-cli-*/bin/signal-cli",
        "/opt/signal-cli/bin/signal-cli",
        "/usr/local/opt/signal-cli-*/bin/signal-cli",
        "/usr/local/bin/signal-cli",
    )

    @staticmethod
    def _version_key(path: Path) -> tuple:
        """Sort key that orders signal-cli-0.14.5 above signal-cli-0.9.x."""
        match = re.search(r"signal-cli-(\d+(?:\.\d+)*)", str(path))
        if not match:
            return (0,)
        return tuple(int(p) for p in match.group(1).split("."))

    @classmethod
    def discover_signal_cli(cls) -> Optional[str]:
        """Return the newest signal-cli found in the usual install spots.

        Only used when the configured path does not resolve, so an
        explicit ``signal_cli_path`` always wins.
        """
        found: List[Path] = []
        for pattern in cls._CLI_SEARCH_GLOBS:
            expanded = os.path.expanduser(pattern)
            for hit in glob.glob(expanded):
                path = Path(hit)
                if path.is_file() and os.access(path, os.X_OK):
                    found.append(path)
        if not found:
            return None
        return str(max(found, key=cls._version_key))

    def _binary_available(self) -> bool:
        # Allow absolute paths; otherwise look on PATH
        if (
            os.path.sep in self._signal_cli_path
            or self._signal_cli_path.startswith("./")
        ):
            if Path(self._signal_cli_path).is_file():
                return True
        elif shutil.which(self._signal_cli_path) is not None:
            return True

        # Fall back to the standard install locations before giving up —
        # an unpacked release that is simply not on $PATH is by far the
        # most common setup failure.
        discovered = self.discover_signal_cli()
        if discovered:
            logger.info(
                "signal: %r not resolvable; using discovered %s",
                self._signal_cli_path,
                discovered,
            )
            self._signal_cli_path = discovered
            return True
        return False

    # Structured group mentions (``mentions`` / ``bodyRanges`` in the
    # receive envelope) only arrive from 0.14 onwards.
    _MIN_MENTION_VERSION = (0, 14)

    async def _preflight_version(self) -> None:
        """Log the signal-cli version, and say so when it is too old.

        Best-effort and never raises. An old build does not fail — it
        silently omits the ``mentions`` array, so ``require_mention``
        drops every group message with no visible cause. Surfacing the
        version once at startup turns that into something diagnosable.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                self._signal_cli_path,
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self._spawn_env(),
            )
            raw, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
        except Exception:
            logger.debug("signal: version preflight failed", exc_info=True)
            return

        text = (raw or b"").decode("utf-8", "replace").strip()
        match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text)
        if not match:
            logger.info("signal: signal-cli version unknown (%r)", text[:80])
            return
        version = (int(match.group(1)), int(match.group(2)))
        if version < self._MIN_MENTION_VERSION:
            logger.warning(
                "signal: signal-cli %s is older than %s — it omits the "
                "'mentions' array, so require_mention will drop every group "
                "message. Upgrade the release, or set channels.signal."
                "java_home if a newer JAR fails to start on the default JDK.",
                ".".join(str(p) for p in version),
                ".".join(str(p) for p in self._MIN_MENTION_VERSION),
            )
        else:
            logger.info("signal: %s", text.splitlines()[0][:80])

    def _spawn_env(self) -> Optional[dict]:
        """Environment for the child, or None to inherit ours unchanged.

        The release launcher runs ``$JAVA_HOME/bin/java`` when JAVA_HOME
        is set. Pinning it here is what removes the wrapper script from
        setup: a v0.14.x JAR needs a newer JDK than many distros default
        to, and running it on an old one fails at class-file version.
        """
        if not self._java_home:
            return None
        env = os.environ.copy()
        env["JAVA_HOME"] = self._java_home
        return env

    def _build_cmd(self) -> List[str]:
        cmd = [self._signal_cli_path]
        # signal-cli requires -c BEFORE account-scoped flags like -a.
        if self._data_dir is not None:
            cmd += ["-c", str(self._data_dir)]
        if self._account:
            cmd += ["-a", self._account]
        cmd += ["--output=json", "jsonRpc"]
        cmd += self._extra_args
        return cmd

    async def _supervise(self) -> None:
        backoff = _BACKOFF_START
        while not self._stopping:
            spawned = await self._spawn_once()
            if not spawned:
                if self._stopping:
                    return
                logger.warning(
                    "signal: subprocess spawn failed; retrying in %.0fs",
                    backoff,
                )
                try:
                    await asyncio.sleep(backoff)
                except asyncio.CancelledError:
                    return
                backoff = min(backoff * 2, _BACKOFF_MAX)
                continue
            backoff = _BACKOFF_START
            # Wait for the process to exit
            assert self._proc is not None
            try:
                rc = await self._proc.wait()
            except asyncio.CancelledError:
                await self._terminate_proc()
                return
            logger.warning("signal: subprocess exited with code %s", rc)
            self._connected.clear()
            self._fail_pending(
                ConnectionResetError("signal subprocess exited"),
            )
            if self._stopping:
                return
            logger.info("signal: respawning in %.0fs", backoff)
            try:
                await asyncio.sleep(backoff)
            except asyncio.CancelledError:
                return
            backoff = min(backoff * 2, _BACKOFF_MAX)

    async def _reap_account_orphans(self) -> None:
        """Look for foreign signal-cli processes bound to this account
        and request them to quit before we spawn our own.

        "Foreign" = this user's UID, targets our ``-a <account>``,
        but is not the current ``self._proc`` subprocess.  Covers
        the orphan-from-crash case: a prior copaw exited (port
        bind failure, OOM, SIGKILL) but its signal-cli child got
        reparented to init and is still holding the Java
        ``FileChannel`` lock on the account db.

        Two-stage kill: SIGTERM + ~3s grace, then SIGKILL so we
        still make progress even if the orphan is wedged.  The
        alternative — waiting for signal-cli's own lock contention
        prompt to time out — silently manifests as 2-min
        ``uploadStickerPack`` stalls.
        """
        import signal as _sig
        import sys

        if not sys.platform.startswith("linux"):
            return
        my_child = self._proc.pid if self._proc else -1
        candidates = [
            pid
            for pid in _iter_signal_cli_pids(self._account)
            if pid != my_child
        ]
        if not candidates:
            return
        logger.warning(
            "signal: reaping %d orphan signal-cli pid(s) on account %s: %s",
            len(candidates),
            self._account,
            candidates,
        )
        for pid in candidates:
            try:
                os.kill(pid, _sig.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                logger.warning(
                    "signal: cannot SIGTERM orphan pid %d (EPERM) — "
                    "skipping",
                    pid,
                )
        # Give them a moment to unwind the lock cleanly.
        for _ in range(30):  # up to 3s in 100ms steps
            still = [
                pid
                for pid in _iter_signal_cli_pids(self._account)
                if pid != my_child
            ]
            if not still:
                return
            await asyncio.sleep(0.1)
        # Still alive — force.  This is the fallback path; most
        # signal-cli versions honour SIGTERM within a second.
        still = [
            pid
            for pid in _iter_signal_cli_pids(self._account)
            if pid != my_child
        ]
        for pid in still:
            logger.warning(
                "signal: orphan pid %d did not exit on SIGTERM, sending "
                "SIGKILL",
                pid,
            )
            try:
                os.kill(pid, _sig.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    async def _spawn_once(self) -> bool:
        # Ensure the data-dir exists so signal-cli can create its SQLite
        # store on first link. mkdir is a no-op on existing dirs.
        if self._data_dir is not None:
            try:
                self._data_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                logger.error(
                    "signal: failed to create data_dir %s: %s",
                    self._data_dir,
                    e,
                )
                return False
        # Pre-spawn: reap any orphan signal-cli that still owns the
        # account-file lock.  Without this, the fresh jsonRpc daemon
        # just stalls with ``Config file is in use by another instance,
        # waiting…`` until an RPC timeout fires (2 min for
        # ``uploadStickerPack``), which surfaces to the agent as an
        # opaque upload failure.  Skips cleanly when there aren't any.
        await self._reap_account_orphans()
        cmd = self._build_cmd()
        if self._java_home:
            logger.info(
                "signal: spawning %s (JAVA_HOME=%s)",
                " ".join(cmd),
                self._java_home,
            )
        else:
            logger.info("signal: spawning %s", " ".join(cmd))
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._spawn_env(),
                # New session detaches from copaw's controlling
                # terminal so TTY signals (SIGINT, SIGHUP) from a
                # dev shell don't take signal-cli down with us.
                # We deliberately DON'T use ``PR_SET_PDEATHSIG``
                # here — that signal is bound to the parent
                # *thread*, not the parent process, and asyncio's
                # fork happens on a helper thread whose lifetime
                # is shorter than a single child.  Using it caused
                # a SIGTERM storm every few seconds, killing the
                # very signal-cli we just spawned.  The orphan
                # safety net in ``_reap_account_orphans`` handles
                # the "copaw crashed and left a lock-holding
                # signal-cli behind" case at next-spawn time.
                start_new_session=True,
                # signal-cli's jsonRpc daemon emits one JSON object
                # per line.  Default asyncio ``StreamReader`` buffer
                # is 64 KB — ``getSticker`` returns webp bytes
                # base64-encoded in a single line, which for a
                # 300 KB sticker (Signal's upper bound) inflates
                # to ~400 KB and crashes ``readline()`` with
                # ``LimitOverrunError``.  The reader task then
                # dies and every pending RPC times out — symptom
                # the user saw as "Signal channel went silent".
                # Bump to 16 MB to cover any realistic single-
                # message payload, including whole pack listings.
                limit=16 * 1024 * 1024,
            )
        except FileNotFoundError:
            logger.error("signal: binary not found: %s", self._signal_cli_path)
            return False
        except Exception as e:
            logger.exception("signal: failed to spawn: %s", e)
            return False
        # Start reader / stderr / notify tasks
        self._ensure_notify_worker()
        self._reader_task = asyncio.create_task(
            self._read_stdout(),
            name="signal_reader",
        )
        self._stderr_task = asyncio.create_task(
            self._read_stderr(),
            name="signal_stderr",
        )
        self._connected.set()
        return True

    async def _terminate_proc(self) -> None:
        proc = self._proc
        if not proc:
            return
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=_TERM_GRACE_SEC)
            except asyncio.TimeoutError:
                logger.warning(
                    "signal: SIGTERM grace expired; sending SIGKILL",
                )
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
        for task in (self._reader_task, self._stderr_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._reader_task = None
        self._stderr_task = None
        self._proc = None

    async def _read_stdout(self) -> None:
        proc = self._proc
        if not proc or not proc.stdout:
            return
        try:
            while True:
                try:
                    line = await proc.stdout.readline()
                except ValueError as e:
                    # ``LimitOverrunError`` surfaces as ``ValueError`` from
                    # ``StreamReader.readline()`` when a single line exceeds
                    # the buffer.  The underlying bytes stay in the reader
                    # buffer, so consume them with ``readuntil(b"\n")``
                    # using a much bigger cap — that drains the rogue line
                    # without killing the whole reader task.  Only the
                    # oversized RPC response is lost; subsequent messages
                    # keep flowing.
                    logger.warning(
                        "signal: stdout line exceeded readline buffer (%s); "
                        "draining + dropping that one frame",
                        e,
                    )
                    try:
                        # Drain up to 64 MB of the runaway line.  Bigger
                        # than our ``create_subprocess_exec(limit=16 MB)``
                        # so we can always flush whatever slipped past.
                        await proc.stdout.readuntil(b"\n")
                    except (asyncio.LimitOverrunError, ValueError):
                        # Even the drain overflowed — buffer's shot.
                        # Fall through to EOF so the supervisor respawns.
                        return
                    except asyncio.IncompleteReadError:
                        return  # EOF mid-drain
                    continue
                if not line:
                    return  # EOF
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    logger.debug(
                        "signal: non-JSON stdout line ignored: %s",
                        text[:200],
                    )
                    continue
                await self._dispatch(msg)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("signal: reader task crashed")

    async def _read_stderr(self) -> None:
        proc = self._proc
        if not proc or not proc.stderr:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.warning("signal-cli: %s", text)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("signal: stderr task crashed")

    def _ensure_notify_worker(self) -> asyncio.Queue[Dict[str, Any]]:
        """Lazily start the FIFO worker that runs ``_on_notify`` off the
        stdout reader task so inbound handlers can safely issue JSON-RPC
        calls (``getSticker``, ``addStickerPack``, ``getAttachment``)
        without deadlocking ``_read_stdout``.
        """
        if self._notify_queue is None:
            self._notify_queue = asyncio.Queue()
        if self._notify_task is None or self._notify_task.done():
            self._notify_task = asyncio.create_task(
                self._run_notify_loop(),
                name="signal_notify",
            )
        return self._notify_queue

    async def _run_notify_loop(self) -> None:
        queue = self._notify_queue
        if queue is None:
            return
        try:
            while True:
                params = await queue.get()
                try:
                    if self._on_notify:
                        await self._on_notify(params)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("signal: on_notify handler failed")
                finally:
                    queue.task_done()
        except asyncio.CancelledError:
            return

    async def _dispatch(self, msg: Dict[str, Any]) -> None:
        # Response to a pending call
        if "id" in msg and (
            msg.get("jsonrpc") == "2.0" or "result" in msg or "error" in msg
        ):
            req_id = msg["id"]
            try:
                req_id_int = int(req_id)
            except (TypeError, ValueError):
                req_id_int = None
            fut = (
                self._pending.pop(req_id_int, None)
                if req_id_int is not None
                else None
            )
            if fut and not fut.done():
                err = msg.get("error")
                if err:
                    fut.set_exception(
                        RuntimeError(f"signal RPC error: {err}"),
                    )
                else:
                    fut.set_result(msg.get("result"))
            return
        # Inbound notification — hand off to the FIFO notify worker instead
        # of awaiting inline on ``_read_stdout`` (see _ensure_notify_worker).
        method = msg.get("method")
        if method == "receive":
            params = msg.get("params") or {}
            if self._on_notify:
                self._ensure_notify_worker().put_nowait(params)
            return
        # Anything else — just log
        logger.debug("signal: ignored stdout frame: %s", json.dumps(msg)[:200])

    def _fail_pending(self, exc: BaseException) -> None:
        pending = self._pending
        self._pending = {}
        for fut in pending.values():
            if not fut.done():
                fut.set_exception(exc)
