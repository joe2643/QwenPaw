# -*- coding: utf-8 -*-
# flake8: noqa: E501
# pylint: disable=line-too-long,too-many-return-statements
"""Signal sticker-pack management tools exposed to the agent.

All five functions auto-lock to the currently-running agent's Signal
channel via :mod:`qwenpaw.app.agent_context` — no cross-channel /
cross-account footguns; agents can't accidentally operate a Signal
account that isn't theirs.  If the agent has no Signal channel
configured (or the subprocess isn't connected), every tool returns
an error ``TextBlock`` rather than raising.

Pack lifecycle in one paragraph:
    ``list`` shows whatever signal-cli has recorded under this
    account (installed + uploaded).  ``preview`` fetches a specific
    sticker's webp bytes so the agent can see what it looks like.
    ``install`` wraps ``addStickerPack`` so the agent can accept a
    pack someone shared.  ``create`` stages local webp files +
    manifest.json into ``{media_dir}/sticker_pack_staging/<uuid>/``
    and calls ``uploadStickerPack``, returning the new ``pack_id`` /
    ``pack_key``.  ``send`` takes a pack reference (``pack_id`` +
    ``sticker_id``) and dispatches it as a true Signal sticker (not
    just an attached webp) to the target handle.
"""

import json
import logging
import shutil
import struct
import uuid
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from agentscope.message import DataBlock, TextBlock, URLSource
from agentscope.tool import ToolResponse

from ...runtime.tool_registry import tool_descriptor

logger = logging.getLogger(__name__)

# Signal tools only make sense where a Signal channel is in play.  The
# toolkit builder (``QwenPawLocalWorkspace.list_tools``) hides tools
# whose ``requires_channels`` metadata excludes the inbound channel,
# unless ``running.allow_cross_channel_signal_tools`` is set — the 7
# extra tools otherwise bloat WhatsApp/Discord toolkits.
_SIGNAL_CHANNELS = ("signal", "console")

# Signal's upload service caps each sticker and enforces a square
# layout — we preflight locally so failures come back as a specific
# tool error instead of a cryptic upload 500.  300 KB is the public
# upper bound; Desktop typically targets ≤100 KB but accepts up to
# 300.  512×512 is the documented display size; deviating usually
# produces a pack that renders fine on Desktop but rejects on
# iOS/Android.
_STICKER_MAX_BYTES = 300 * 1024
_STICKER_WIDTH = 512
_STICKER_HEIGHT = 512


def _err(text: str) -> ToolResponse:
    return ToolResponse(content=[TextBlock(type="text", text=text)])


def _ok_text(text: str) -> ToolResponse:
    return ToolResponse(content=[TextBlock(type="text", text=text)])


async def _get_signal_channel() -> Any:
    """Resolve the Signal channel for the currently-running agent.

    Raises ``LookupError`` with a human-facing message when there's
    no active agent context, no Signal channel configured, or the
    signal-cli subprocess isn't connected.  Caller maps that to a
    ``ToolResponse`` error.
    """
    from ...app.agent_context import get_current_agent_id
    from ...app.multi_agent_manager import get_registered_multi_agent_manager

    agent_id = get_current_agent_id()
    if not agent_id:
        raise LookupError(
            "No active agent context — this tool must run inside a "
            "live agent session (not standalone / not via a worker).",
        )
    # Resolve via the process-scoped manager registered at app startup.
    # ``MultiAgentManager()`` would build a fresh instance with empty
    # ``self.agents`` dict, then ``get_agent`` would fall through to
    # "create new Workspace" — spawning a duplicate signal-cli daemon
    # on every Sticker tool call.
    mgr = get_registered_multi_agent_manager()
    if mgr is None:
        raise LookupError(
            "MultiAgentManager not registered yet — Signal tools can "
            "only run after the app has finished startup.",
        )
    workspace = await mgr.get_agent(agent_id)
    cm = getattr(workspace, "channel_manager", None)
    if cm is None:
        raise LookupError(
            f"Agent '{agent_id}' has no channel manager — Signal "
            "isn't reachable from this workspace.",
        )
    channel = await cm.get_channel("signal")
    if channel is None:
        raise LookupError(
            f"Agent '{agent_id}' has no Signal channel configured. "
            "Enable channels.signal in agent.json and re-link the "
            "account before calling sticker tools.",
        )
    if not getattr(channel, "enabled", False):
        raise LookupError(
            "Signal channel is present but disabled in config — "
            "toggle it on to use sticker tools.",
        )
    client = getattr(channel, "client", None)
    if client is None or not getattr(client, "connected", False):
        raise LookupError(
            "Signal subprocess isn't connected (signal-cli crashed, "
            "wasn't linked, or is mid-restart).  Check channel "
            "health and retry.",
        )
    return channel


def _parse_signal_art_url(url: str) -> tuple[str, str] | None:
    """Extract ``(pack_id, pack_key)`` from a signal.art share URL.

    Signal uses the URL *fragment* (after ``#``) rather than the
    query string, so :mod:`urlparse` leaves that in ``.fragment``.
    Returns ``None`` when either field is missing — callers should
    treat that as a failed upload.
    """
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    frag = parsed.fragment or ""
    if not frag:
        return None
    qs = parse_qs(frag)
    pid = (qs.get("pack_id") or [""])[0]
    key = (qs.get("pack_key") or [""])[0]
    if not pid or not key:
        return None
    return pid, key


def _read_webp_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse width/height from a WebP file's leading chunks.

    Supports the three common variants:
        VP8  (lossy, 10-byte frame header, 14-bit dimensions)
        VP8L (lossless, 4-byte signature + packed 14-bit dims)
        VP8X (extended / animated, 24-bit dims)

    Returns ``None`` when the format is unrecognised so the caller
    can choose between blocking or warning.
    """
    if len(data) < 30 or data[0:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8 ":
        # Lossy: 10-byte frame header follows the 4-byte chunk
        # size.  The 3-byte start code sits at offset 23–25 and
        # width/height are the two little-endian uint16s after it,
        # with the top 2 bits used for scaling factors.
        if len(data) < 30:
            return None
        try:
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return w, h
        except Exception:
            return None
    if chunk == b"VP8L":
        # Lossless: 1-byte sig (0x2F) then 32 bits packing
        # (width-1, height-1, alpha, version) low-to-high.
        if len(data) < 25 or data[20] != 0x2F:
            return None
        try:
            b1, b2, b3, b4 = data[21], data[22], data[23], data[24]
            w = ((b2 & 0x3F) << 8 | b1) + 1
            h = ((b4 & 0x0F) << 10 | b3 << 2 | (b2 >> 6)) + 1
            return w, h
        except Exception:
            return None
    if chunk == b"VP8X":
        # Extended: dims at offset 24–29 as two 24-bit values.
        if len(data) < 30:
            return None
        try:
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            return w, h
        except Exception:
            return None
    return None


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _detect_sticker_format(head: bytes) -> str | None:
    """Return ``"png"`` / ``"webp"`` / ``None`` based on file magic."""
    if len(head) >= 8 and head[0:8] == _PNG_MAGIC:
        return "png"
    if len(head) >= 12 and head[0:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def _read_png_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse width/height from a PNG IHDR chunk (offset 16-23)."""
    if len(data) < 24 or data[0:8] != _PNG_MAGIC:
        return None
    if data[12:16] != b"IHDR":
        return None
    try:
        w = int.from_bytes(data[16:20], "big")
        h = int.from_bytes(data[20:24], "big")
        return w, h
    except Exception:
        return None


def _validate_sticker_image(path: Path) -> str | None:
    """Preflight a would-be sticker file (PNG or WebP).

    Returns ``None`` when the file passes; an error string
    otherwise.  Checks applied (strict — better to fail here than
    get an opaque upload 500):

    * File exists and is a regular file.
    * Size ≤ 300 KB.
    * Starts with PNG (``\\x89PNG…``) or WebP (``RIFF…WEBP``) magic.
    * Dimensions are exactly 512×512 when we can decode them; when
      we can't (unusual VP8 variant), the check is skipped with a
      warning rather than blocking — Signal's uploader will be the
      final arbiter.

    Renamed from ``_validate_sticker_webp``: PNG is now the default
    sticker format because Signal Android renders user-uploaded
    WebP as voice-message blobs (see ``sticker_convert``'s module
    docstring).  WebP is still accepted for WhatsApp compatibility.
    """
    if not path.is_file():
        return f"sticker file not found: {path}"
    size = path.stat().st_size
    if size == 0:
        return f"sticker file is empty: {path}"
    if size > _STICKER_MAX_BYTES:
        return (
            f"sticker file too large: {size} bytes "
            f"(Signal max {_STICKER_MAX_BYTES} bytes / 300KB): {path}"
        )
    with open(path, "rb") as f:
        head = f.read(128)
    fmt = _detect_sticker_format(head)
    if fmt is None:
        return (
            f"sticker file is not PNG or WebP (expected "
            f"\\x89PNG… or RIFF…WEBP magic): {path}"
        )
    if fmt == "png":
        dims = _read_png_dimensions(head)
    else:
        dims = _read_webp_dimensions(head)
    if dims is None:
        logger.warning(
            "signal sticker: could not decode %s dimensions for %s — "
            "letting the upload server be the final arbiter",
            fmt,
            path,
        )
        return None
    w, h = dims
    if (w, h) != (_STICKER_WIDTH, _STICKER_HEIGHT):
        return (
            f"sticker dimensions must be {_STICKER_WIDTH}x"
            f"{_STICKER_HEIGHT} (got {w}x{h}): {path}"
        )
    return None


# Backwards-compat alias — older callers/tests reference the original
# webp-only name.  New code should call ``_validate_sticker_image``.
_validate_sticker_webp = _validate_sticker_image


# Staging dir retention: keep uploads from the last ~30 days for
# debugging / retry, cap total entries at 100 so the dir doesn't
# grow unbounded for heavy agent use.  Pruning runs inline after
# every successful upload — cheap (handful of ``rmtree`` calls on
# small dirs) and guarantees cleanup happens without a background
# task.
_STAGING_MAX_AGE_SEC = 30 * 24 * 3600
_STAGING_MAX_ENTRIES = 100


def _prune_staging_dir(staging_root: Path, keep: Path) -> None:
    """Remove old ``sticker_pack_staging/<uuid>`` subdirs.

    ``keep`` is the entry we just created this call — always
    preserved even if it ends up being the oldest on disk
    (pathological clock-skew cases).  Prune rule: drop entries
    older than ``_STAGING_MAX_AGE_SEC`` AND, after that, keep the
    newest ``_STAGING_MAX_ENTRIES`` by mtime so a frequent-use
    agent can't balloon disk even within the age window.

    Only touches directories whose name looks like a 32-char hex
    uuid — anything else the operator placed manually stays put.
    """
    import time

    if not staging_root.is_dir():
        return
    now = time.time()
    try:
        entries = list(staging_root.iterdir())
    except OSError:
        return
    # Filter to uuid-shaped dirs so we never rm something the
    # operator dropped by hand.
    candidates: list[tuple[float, Path]] = []
    for p in entries:
        if not p.is_dir():
            continue
        name = p.name
        if len(name) != 32 or not all(c in "0123456789abcdef" for c in name):
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, p))

    # Sort newest-first so the "keep top N" slice is natural.
    candidates.sort(key=lambda t: t[0], reverse=True)

    to_remove: set[Path] = set()
    # Age-based pruning.
    for mtime, p in candidates:
        if (
            now - mtime > _STAGING_MAX_AGE_SEC
            and p.resolve() != keep.resolve()
        ):
            to_remove.add(p)
    # Count-based pruning: anything past the keep slice, except the
    # dir we just wrote.
    for _, p in candidates[_STAGING_MAX_ENTRIES:]:
        if p.resolve() != keep.resolve():
            to_remove.add(p)

    for p in to_remove:
        try:
            shutil.rmtree(p)
        except OSError as e:
            logger.debug(
                "sticker-pack-staging: failed to prune %s: %s",
                p,
                e,
            )


# ── Public tool functions ────────────────────────────────────────────


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    requires_sandbox=("file_read", "file_write"),
    tool_type="file",
    target_param="input_path",
    policy_name="SignalPrepareStickerWebp",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="Convert an image to Signal sticker format",
    ui_icon="🖼️",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_prepare_sticker_webp(
    input_path: str,
    output_path: str | None = None,
    output_format: str = "png",
) -> ToolResponse:
    """Convert any image into a Signal/WhatsApp sticker-format file.

    Bridges the gap between image generators (codex image gen /
    dalle / etc.) and the sticker pipeline — every sticker tool
    downstream requires exactly 512×512 ≤ 300 KB, which image
    generators don't produce by default.  Delegates to the shared
    :func:`~qwenpaw.agents.tools.sticker_convert.prepare_sticker_webp`
    core (same logic as the ``sticker_format`` skill's CLI).

    **Default output is PNG.**  Despite the legacy function name,
    PNG is what works on every Signal client — Signal Android
    renders user-uploaded WebP stickers as voice-message blobs
    when the WebP isn't produced by Signal Desktop's own creator.
    PNG (the format proven-working third-party packs like LIHKG
    Dog use) renders cleanly everywhere.  Pass
    ``output_format="webp"`` only when targeting WhatsApp, which
    requires the ``.sticker.webp`` filename convention.

    Args:
        input_path (`str`):
            Source image path. Any Pillow-decodable format works
            (PNG, JPG, WEBP, GIF — first frame only — BMP).
        output_path (`str`, optional):
            Destination file. Defaults to a sibling of the input
            named ``<stem>.sticker.png`` (or ``<stem>.sticker.webp``
            when ``output_format="webp"``).
        output_format (`str`):
            ``"png"`` (default, Signal-friendly) or ``"webp"``
            (required for WhatsApp's send-as-sticker filename
            convention).

    Returns:
        `ToolResponse`:
            TextBlock with the absolute output path on success, or
            a specific error on failure (file missing, unreadable
            image, or sticker exceeds 300 KB).
    """
    from .sticker_convert import (
        StickerConversionError,
        prepare_sticker_webp as _core,
    )

    src = (input_path or "").strip()
    if not src:
        return _err("Error: input_path is required.")
    fmt = (output_format or "png").strip().lower()
    if fmt not in ("png", "webp"):
        return _err(
            f"Error: output_format must be 'png' or 'webp', got {fmt!r}.",
        )
    try:
        # Branch instead of cast so mypy narrows fmt to the literal
        # type that ``prepare_sticker_webp`` requires.
        if fmt == "png":
            out = _core(src, output_path or None, output_format="png")
        else:
            out = _core(src, output_path or None, output_format="webp")
    except FileNotFoundError as e:
        return _err(f"Error: {e}")
    except StickerConversionError as e:
        return _err(f"Error: {e}")
    except Exception as e:
        return _err(f"Error: failed to convert image: {type(e).__name__}: {e}")
    return _ok_text(str(out))


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    tool_type="internal",
    policy_name="SignalListStickerPacks",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="List Signal sticker packs",
    ui_icon="🗂️",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_list_sticker_packs() -> ToolResponse:
    """List sticker packs known to this agent's Signal account.

    Merges two sources:

    * ``listStickerPacks`` RPC — what signal-cli knows (installed
      packs + packs uploaded from *any* tool, with authoritative
      title/author/emoji metadata).
    * Local sticker-pack registry
      (``{media_dir}/sticker_packs.json``) — what CoPaw's sticker
      tools uploaded or installed, with extra fields signal-cli
      doesn't carry: agent-chosen ``label``, source-path lineage
      for each sticker, ``previous_pack_id``/``superseded_by``
      pointers linking ``signal_add_stickers_to_pack`` generations.

    Packs that appear in both sources are merged key-by-key; when a
    field shows up in both, signal-cli wins for the authoritative
    pieces (title/author/installed/sticker emojis) and the registry
    fills in CoPaw-side extras.

    Returns:
        `ToolResponse`:
            TextBlock with a JSON array of
            ``{pack_id, title, author, installed, source, label,
            sticker_count, superseded_by, previous_pack_id,
            stickers: [{id, emoji, source_path?, staged_path?}]}``.
            ``source`` is ``"uploaded"`` / ``"installed"`` /
            ``"external"`` (seen by signal-cli but not in our
            registry).
    """
    try:
        channel = await _get_signal_channel()
    except LookupError as e:
        return _err(f"Error: {e}")

    from ...app.channels.signal.sticker_pack_registry import load_registry

    raw = await channel.client.list_sticker_packs()
    registry = await load_registry(channel._media_dir)
    registry_packs = registry.get("packs") or {}

    summary: list[dict] = []
    seen_ids: set[str] = set()

    for p in raw:
        if not isinstance(p, dict):
            continue
        pid = p.get("packId") or p.get("pack_id") or ""
        reg = registry_packs.get(pid) or {}
        cli_stickers = p.get("stickers") or []
        reg_stickers = {
            int(s.get("id", 0)): s
            for s in (reg.get("stickers") or [])
            if isinstance(s, dict)
        }
        merged_stickers = []
        for s in cli_stickers:
            if not isinstance(s, dict):
                continue
            sid = int(s.get("id", 0))
            base = {"id": sid, "emoji": s.get("emoji") or ""}
            rs = reg_stickers.get(sid)
            if rs:
                if rs.get("source_path"):
                    base["source_path"] = rs["source_path"]
                if rs.get("staged_path"):
                    base["staged_path"] = rs["staged_path"]
            merged_stickers.append(base)
        summary.append(
            {
                "pack_id": pid,
                "title": p.get("title") or reg.get("title") or "",
                "author": p.get("author") or reg.get("author") or "",
                "installed": bool(p.get("installed", False)),
                "source": reg.get("source") or "external",
                "label": reg.get("label") or "",
                "sticker_count": len(cli_stickers),
                "superseded_by": reg.get("superseded_by") or "",
                "previous_pack_id": reg.get("previous_pack_id") or "",
                "stickers": merged_stickers,
            },
        )
        seen_ids.add(pid)

    # Registry-only entries (pack exists in CoPaw history but
    # signal-cli can no longer see it — rare, e.g. account re-link
    # or manual pack deletion).  Surface them so the agent knows
    # the pack_key / lineage still exists even if un-listable.
    for pid, reg in registry_packs.items():
        if pid in seen_ids:
            continue
        reg_stickers = [
            {
                "id": int(s.get("id", 0)),
                "emoji": s.get("emoji") or "",
                **(
                    {"source_path": s["source_path"]}
                    if s.get("source_path")
                    else {}
                ),
                **(
                    {"staged_path": s["staged_path"]}
                    if s.get("staged_path")
                    else {}
                ),
            }
            for s in (reg.get("stickers") or [])
            if isinstance(s, dict)
        ]
        summary.append(
            {
                "pack_id": pid,
                "title": reg.get("title") or "",
                "author": reg.get("author") or "",
                "installed": False,
                "source": reg.get("source") or "registry-only",
                "label": reg.get("label") or "",
                "sticker_count": len(reg_stickers),
                "superseded_by": reg.get("superseded_by") or "",
                "previous_pack_id": reg.get("previous_pack_id") or "",
                "stickers": reg_stickers,
            },
        )

    return _ok_text(json.dumps(summary, ensure_ascii=False, indent=2))


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    tool_type="internal",
    policy_name="SignalPreviewSticker",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="Preview a Signal sticker",
    ui_icon="👀",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_preview_sticker(
    pack_id: str,
    sticker_id: int,
) -> ToolResponse:
    """Fetch one sticker and return its image for the agent to inspect.

    Args:
        pack_id (`str`):
            Hex pack identifier from ``signal_list_sticker_packs``
            or a received sticker's metadata.
        sticker_id (`int`):
            Sticker index within the pack (0-based).

    Returns:
        `ToolResponse`:
            ImageBlock + TextBlock with the sticker's local path.
            The webp is written under the channel's media dir so
            downstream tools (send_file_to_user, view_media, etc.)
            can reference it by path.
    """
    try:
        channel = await _get_signal_channel()
    except LookupError as e:
        return _err(f"Error: {e}")

    try:
        sid = int(sticker_id)
    except (TypeError, ValueError):
        return _err(
            f"Error: sticker_id must be an integer, got {sticker_id!r}",
        )

    pack_id = (pack_id or "").strip()
    if not pack_id:
        return _err("Error: pack_id is required.")

    path = await channel.client.get_sticker(
        pack_id,
        sid,
        channel._media_dir,
    )
    if path is None:
        return _err(
            f"Error: could not fetch sticker {pack_id[:12]}:{sid} "
            "(pack not installed and no key available, or the RPC "
            "failed — try signal_install_sticker_pack first).",
        )
    import mimetypes

    media_type = mimetypes.guess_type(str(path))[0] or "image/webp"
    return ToolResponse(
        content=[
            DataBlock(
                source=URLSource(
                    url=f"file://{path}",
                    media_type=media_type,
                ),
            ),
            TextBlock(
                type="text",
                text=(f"Sticker {pack_id[:12]}:{sid} at {path}"),
            ),
        ],
    )


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    tool_type="internal",
    policy_name="SignalInstallStickerPack",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="Install a shared Signal sticker pack",
    ui_icon="📥",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_install_sticker_pack(
    pack_id: str,
    pack_key: str,
    label: Optional[str] = None,
) -> ToolResponse:
    """Install a sticker pack someone shared with this account.

    Equivalent to tapping a ``signal.art/addstickers/#pack_id=…&
    pack_key=…`` link on the mobile app.  After install the pack
    shows up in ``signal_list_sticker_packs`` and every sticker in
    it is fetchable via ``signal_preview_sticker`` / sendable via
    ``signal_send_sticker``.

    Args:
        pack_id (`str`):
            Hex pack identifier.
        pack_key (`str`):
            Hex pack key — required (without it the signal.art
            link can't decrypt the pack manifest).
        label (`str`, optional):
            Short agent-chosen name (e.g. ``"crabs-shared"``) that
            gets recorded in the registry.  Useful so the agent can
            later find this pack by meaningful name instead of the
            32-char hex id.

    Returns:
        `ToolResponse`:
            TextBlock confirming install or reporting the failure.
    """
    try:
        channel = await _get_signal_channel()
    except LookupError as e:
        return _err(f"Error: {e}")

    pack_id = (pack_id or "").strip()
    pack_key = (pack_key or "").strip()
    if not pack_id or not pack_key:
        return _err("Error: both pack_id and pack_key are required.")

    try:
        ok = await channel.client.add_sticker_pack(pack_id, pack_key)
    except TimeoutError:
        # signal-cli keeps working on a timed-out request, so this is
        # "unknown", not "failed".  Skip the registry write and tell
        # the agent to check before installing again.
        return _err(
            f"Warning: addStickerPack for pack {pack_id[:12]} timed out "
            "waiting for signal-cli, but the install may still finish "
            "in the background.  Do not reinstall straight away: wait "
            "a little, then check signal_list_sticker_packs.",
        )
    if not ok:
        return _err(
            f"Error: addStickerPack failed for pack {pack_id[:12]}. "
            "Common causes: wrong pack_key, pack was deleted, or "
            "signal-cli version mismatch.",
        )

    from ...app.channels.signal.sticker_pack_registry import upsert_pack

    try:
        await upsert_pack(
            channel._media_dir,
            {
                "pack_id": pack_id,
                "pack_key": pack_key,
                "source": "installed",
                "label": (label or "").strip() or None,
                "install_url": (
                    f"https://signal.art/addstickers/"
                    f"#pack_id={pack_id}&pack_key={pack_key}"
                ),
            },
        )
    except Exception as e:
        # Install succeeded upstream — registry persistence failing
        # is a soft error.  Log + surface so the agent knows but
        # doesn't treat the pack as un-installed.
        logger.warning("sticker-pack-registry upsert failed: %s", e)

    return _ok_text(
        f"Installed sticker pack {pack_id[:12]}... "
        "(visible in signal_list_sticker_packs now).",
    )


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    tool_type="internal",
    policy_name="SignalCreateStickerPack",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="Upload a new Signal sticker pack",
    ui_icon="📦",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_create_sticker_pack(
    title: str,
    author: str,
    stickers: list[dict],
    label: Optional[str] = None,
) -> ToolResponse:
    """Create and upload a new sticker pack from local webp files.

    Stages the manifest + numbered ``<id>.webp`` copies under
    ``{media_dir}/sticker_pack_staging/<uuid>/`` (kept after upload
    for debugging / re-upload), then calls signal-cli's
    ``uploadStickerPack``.  On success returns the pack's
    ``pack_id`` + ``pack_key`` so the agent can share the install
    URI or use the pack in subsequent sends.

    Args:
        title (`str`):
            Pack title (shown in the sticker picker; 1-32 chars
            recommended).
        author (`str`):
            Pack author / creator name.
        stickers (`list[dict]`):
            Ordered list of ``{"path": str, "emoji": str}`` entries.
            First entry doubles as the pack cover.  Every path must
            pass ``_validate_sticker_webp`` (512×512 webp ≤300KB).
            Max 200 stickers per pack (Signal limit).

    Returns:
        `ToolResponse`:
            TextBlock with ``pack_id``, ``pack_key``, and the
            signal.art install URL on success; specific error on
            validation or upload failure.
    """
    try:
        channel = await _get_signal_channel()
    except LookupError as e:
        return _err(f"Error: {e}")

    title = (title or "").strip()
    author = (author or "").strip()
    if not title or not author:
        return _err(
            "Error: title and author are both required (1-32 chars each).",
        )
    if not isinstance(stickers, list) or not stickers:
        return _err("Error: stickers list must be non-empty.")
    if len(stickers) > 200:
        return _err(
            f"Error: Signal caps packs at 200 stickers (got {len(stickers)}).",
        )

    # Validate every sticker up-front so we never half-build a
    # staging dir.  Collect ALL errors so the agent can fix them
    # in one round rather than whack-a-mole.
    #
    # Signal-Android refuses to render user-uploaded WebP correctly
    # (static WebP turns into a voice-message blob; animated WebP
    # displays only the first frame, no animation).  So we
    # auto-transcode any non-PNG input through ``prepare_sticker_webp``
    # before validation: animated → APNG, static → static PNG.  PNG /
    # APNG inputs pass through unchanged.
    #
    # Transcode output goes into a process-temp scratch dir during
    # validation.  Only after validation passes do we create the real
    # staging dir and move the bytes into it.  That keeps the "no
    # staging dir on validation failure" contract intact (some tests
    # rely on it for cleanup invariants).
    import tempfile

    from .sticker_convert import (
        StickerConversionError,
        prepare_sticker_webp,
    )

    import hashlib

    scratch_dir = Path(
        tempfile.mkdtemp(prefix="signal-sticker-transcode-"),
    )
    errors: list[str] = []
    # (effective_path, emoji, original_if_transcoded)
    resolved: list[tuple[Path, str, Path | None]] = []
    transcode_notes: list[str] = []
    # Content-hash dedup: WhatsApp exports + bulk migrations often
    # repeat the same sticker bytes under different emojis (observed
    # 2026-05-12 on the BotA1 Reactions pack — 25 entries → 16 unique).
    # Signal's picker shows duplicates as redundant tiles; the user
    # rarely wants that.  Keep the first occurrence's emoji and log
    # which entries were dropped so the agent can surface the dedup
    # decision rather than having it hidden in logs.
    seen_hashes: dict[str, int] = {}  # sha256 → first-seen orig idx
    dedup_notes: list[str] = []
    for idx, item in enumerate(stickers):
        if not isinstance(item, dict):
            errors.append(
                f"[{idx}] entry must be a dict, got {type(item).__name__}",
            )
            continue
        raw_path = item.get("path") or ""
        emoji = (item.get("emoji") or "").strip()
        if not raw_path:
            errors.append(f"[{idx}] 'path' is required")
            continue
        if not emoji:
            errors.append(f"[{idx}] 'emoji' is required")
            continue
        p = Path(str(raw_path)).expanduser().resolve()
        if not p.is_file():
            errors.append(f"[{idx}] sticker file not found: {p}")
            continue

        # Decide whether to transcode.  Anything that's not already a
        # PNG by magic gets routed through ``prepare_sticker_webp`` so
        # animated frames are preserved as APNG and Signal Android
        # gets a format it can actually render.
        try:
            with open(p, "rb") as f:
                raw_bytes = f.read()
        except OSError as e:
            errors.append(f"[{idx}] could not read sticker file: {e}")
            continue

        # Content-hash dedup runs on the *source* bytes (cheaper than
        # transcoding twice, and dupes don't change after transcode).
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        if content_hash in seen_hashes:
            first_idx = seen_hashes[content_hash]
            dedup_notes.append(
                f"[{idx}] {p.name} ({emoji}) — duplicate of entry "
                f"[{first_idx}], dropped",
            )
            continue
        seen_hashes[content_hash] = idx

        magic_pre = raw_bytes[:16]
        is_png_input = _detect_sticker_format(magic_pre) == "png"
        effective_path = p
        original_for_log: Path | None = None
        if not is_png_input:
            try:
                effective_path = prepare_sticker_webp(
                    p,
                    output_path=scratch_dir / f"_pre_{idx}.sticker.png",
                    output_format="png",
                )
                original_for_log = p
                transcode_notes.append(
                    f"[{idx}] {p.name} → APNG/PNG ({effective_path.stat().st_size} bytes)",
                )
            except (StickerConversionError, FileNotFoundError) as e:
                errors.append(f"[{idx}] transcode failed: {e}")
                continue
            except Exception as e:
                # Pillow can raise UnidentifiedImageError, OSError, etc.
                # Lump under a clear failure message rather than 500.
                errors.append(
                    f"[{idx}] transcode failed: {type(e).__name__}: {e}",
                )
                continue

        err = _validate_sticker_image(effective_path)
        if err:
            errors.append(f"[{idx}] {err}")
            continue
        resolved.append((effective_path, emoji, original_for_log))
    if errors:
        shutil.rmtree(scratch_dir, ignore_errors=True)
        return _err(
            "Error: sticker validation failed:\n  " + "\n  ".join(errors),
        )

    if transcode_notes:
        logger.info(
            "signal_create_sticker_pack: auto-transcoded %d entries to PNG/APNG:\n  %s",
            len(transcode_notes),
            "\n  ".join(transcode_notes),
        )
    if dedup_notes:
        logger.info(
            "signal_create_sticker_pack: dropped %d duplicate entries:\n  %s",
            len(dedup_notes),
            "\n  ".join(dedup_notes),
        )

    # Validation passed — set up the real staging dir.  Keep it after
    # upload (signal-cli sometimes wants a retry and the agent may
    # want to inspect the exact bytes that were uploaded).
    staging_root = channel._media_dir / "sticker_pack_staging"
    staging_dir = staging_root / uuid.uuid4().hex
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Detect each sticker's actual format from magic bytes so the
        # manifest's ``contentType`` matches reality.  Mismatched
        # contentType (Signal pack stored ``null``) is what triggered
        # the "voice message instead of sticker" bug we hit in prod —
        # don't rely on file extensions alone.  After the auto-
        # transcode pass above, every entry should be PNG or APNG (both
        # share PNG magic), but keep the WebP branch as a defensive
        # path: if a future code change accidentally lets a WebP
        # through, manifest contentType still tells the truth.
        staged_entries: list[tuple[str, str, str]] = []
        for i, (src, emoji, _original) in enumerate(resolved):
            with open(src, "rb") as f:
                magic = f.read(16)
            fmt = _detect_sticker_format(magic) or "webp"
            ext = "png" if fmt == "png" else "webp"
            mime = "image/png" if fmt == "png" else "image/webp"
            dest_name = f"{i}.{ext}"
            dest_path = staging_dir / dest_name
            # If the source is a transcode output (lives in
            # ``scratch_dir``), rename (atomic move) rather than copy
            # to avoid a redundant write of the same bytes.
            try:
                src_resolved = src.resolve()
            except OSError:
                src_resolved = src
            if src_resolved.parent == scratch_dir.resolve():
                src.rename(dest_path)
            else:
                shutil.copy2(src, dest_path)
            staged_entries.append((dest_name, mime, emoji))
        # Anything left in scratch_dir is leftover (e.g. transcoded
        # entries that were validated and then nothing-else); rmtree
        # the whole scratch_dir now that the bytes we care about have
        # been moved into staging.
        shutil.rmtree(scratch_dir, ignore_errors=True)

        manifest = {
            "title": title,
            "author": author,
            # Signal-cli 0.14+ manifest format requires file/contentType.
            # Do NOT duplicate the first sticker as cover — Signal CDN
            # upload can reject some packs with ``Unable to parse entity``
            # when cover and sticker point to the same file.  Omitting
            # cover lets signal-cli use the first sticker automatically.
            "stickers": [
                {
                    "file": dest_name,
                    "contentType": mime,
                    "emoji": emoji,
                }
                for (dest_name, mime, emoji) in staged_entries
            ],
        }
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as e:
        return _err(f"Error: failed to stage sticker pack: {e}")

    url = await channel.client.upload_sticker_pack(str(manifest_path))
    if not url:
        return _err(
            f"Error: uploadStickerPack failed. Staging dir kept at "
            f"{staging_dir} for inspection / retry.",
        )
    parsed = _parse_signal_art_url(url)
    if parsed is None:
        return _err(
            f"Error: upload succeeded but returned URL has no "
            f"pack_id/pack_key fragment: {url}",
        )
    pack_id, pack_key = parsed
    # Structured return so the agent can round-trip any sticker
    # back into ``signal_send_sticker(pack_id, sticker_id, ...)``
    # without guessing the id from upload order.  The JSON is the
    # source of truth; the preamble is human-readable framing so
    # older LLMs that skim text responses still surface something
    # useful.
    payload = {
        "pack_id": pack_id,
        "pack_key": pack_key,
        "install_url": url,
        "title": title,
        "author": author,
        "label": (label or "").strip() or None,
        "staged_at": str(staging_dir),
        # ``dedup_dropped`` surfaces any input entries that were
        # byte-identical to earlier entries and dropped before
        # staging.  Empty list (default) means no dedup happened.
        "dedup_dropped": dedup_notes,
        "stickers": [
            {
                "id": i,
                "emoji": emoji,
                # ``source_path`` is the original caller-supplied path.
                # When the auto-transcode kicked in (WebP / GIF /
                # animated source) ``src`` is the staged converted
                # file inside the staging dir; we surface the
                # ``original`` path so the agent can correlate back
                # to its inputs.
                "source_path": str(_original or src),
                "transcoded": _original is not None,
                # ``staged_entries`` carries the real on-disk filename
                # (``.png`` or ``.webp``) chosen from magic-byte
                # detection — not all stickers in a pack have to be
                # the same format.
                "staged_path": str(staging_dir / dest_name),
            }
            for i, (
                (src, emoji, _original),
                (dest_name, _mime, _emoji),
            ) in enumerate(zip(resolved, staged_entries))
        ],
    }
    from ...app.channels.signal.sticker_pack_registry import upsert_pack

    try:
        await upsert_pack(
            channel._media_dir,
            {
                **payload,
                "source": "uploaded",
            },
        )
    except Exception as e:
        logger.warning("sticker-pack-registry upsert failed: %s", e)

    # Sweep old staging dirs so the channel media dir doesn't grow
    # without bound.  Keeps today's upload always.
    _prune_staging_dir(staging_root, keep=staging_dir)

    preamble = (
        f"Uploaded sticker pack '{title}' by '{author}' "
        f"({len(resolved)} stickers).\n"
    )
    return _ok_text(
        preamble + json.dumps(payload, ensure_ascii=False, indent=2),
    )


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    tool_type="internal",
    policy_name="SignalAddStickersToPack",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="Add stickers to a Signal pack",
    ui_icon="➕",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_add_stickers_to_pack(
    base_pack_id: str,
    new_stickers: list[dict],
    label: Optional[str] = None,
) -> ToolResponse:
    """Grow an existing pack by appending new stickers.

    Signal sticker packs are **immutable** — there's no server-side
    "append to existing pack" API.  What this tool does under the
    hood is: (1) download every sticker currently in
    ``base_pack_id`` so we have the bytes locally, (2) stage the
    old stickers + the new ones together with consecutive 0..N
    ids, (3) upload as a fresh pack (new ``pack_id`` /
    ``pack_key``).  The old pack stays on Signal's CDN and keeps
    working for any message already sent; but new sends should
    reference the new pack.

    Args:
        base_pack_id (`str`):
            Hex id of a pack this account already has (installed
            or uploaded).  Use ``signal_list_sticker_packs`` to
            discover.
        new_stickers (`list[dict]`):
            Same shape as ``signal_create_sticker_pack`` expects —
            ``[{"path": "...", "emoji": "🙂"}]``.  Each path must
            pass ``_validate_sticker_webp`` (512×512 webp ≤300KB).

    Returns:
        `ToolResponse`:
            TextBlock with a JSON payload identical in shape to
            ``signal_create_sticker_pack``'s return plus a
            ``previous_pack_id`` field, so the agent can see the
            renumbered sticker ids and know which old pack the
            new one superseded.
    """
    try:
        channel = await _get_signal_channel()
    except LookupError as e:
        return _err(f"Error: {e}")

    base_pack_id = (base_pack_id or "").strip()
    if not base_pack_id:
        return _err("Error: base_pack_id is required.")
    if not isinstance(new_stickers, list) or not new_stickers:
        return _err("Error: new_stickers must be a non-empty list.")

    # Resolve the base pack's metadata so we preserve title/author
    # (otherwise the "grown" pack would look like an unrelated
    # upload in the user's sticker picker).  No match → error.
    raw_packs = await channel.client.list_sticker_packs()
    base_pack: dict | None = None
    for p in raw_packs:
        if not isinstance(p, dict):
            continue
        if (p.get("packId") or p.get("pack_id")) == base_pack_id:
            base_pack = p
            break
    if base_pack is None:
        return _err(
            f"Error: base_pack_id {base_pack_id[:12]}... not found "
            "in this account's sticker packs.  Check "
            "signal_list_sticker_packs output; the pack must be "
            "installed or uploaded by this account before it can "
            "be extended.",
        )

    existing = [
        s for s in (base_pack.get("stickers") or []) if isinstance(s, dict)
    ]
    total_count = len(existing) + len(new_stickers)
    if total_count > 200:
        return _err(
            f"Error: combined pack would have {total_count} stickers, "
            "Signal caps at 200.  Create a new pack for the overflow "
            "instead (signal_create_sticker_pack).",
        )

    # Validate new stickers up front so we never partially stage a
    # mix.  Same collector pattern as ``signal_create_sticker_pack``,
    # including the WebP → PNG/APNG auto-transcode: Signal Android
    # only shows the first frame of an animated WebP sticker (and
    # static WebP renders as a voice-message blob), so a grown pack
    # must not carry raw WebP for the new entries either.
    import tempfile

    from .sticker_convert import (
        StickerConversionError,
        prepare_sticker_webp,
    )

    scratch_dir = Path(
        tempfile.mkdtemp(prefix="signal-sticker-transcode-"),
    )
    errors: list[str] = []
    # (effective_path, emoji, original_if_transcoded)
    resolved_new: list[tuple[Path, str, Path | None]] = []
    for idx, item in enumerate(new_stickers):
        if not isinstance(item, dict):
            errors.append(
                f"[new {idx}] entry must be a dict, got {type(item).__name__}",
            )
            continue
        raw_path = item.get("path") or ""
        emoji = (item.get("emoji") or "").strip()
        if not raw_path:
            errors.append(f"[new {idx}] 'path' is required")
            continue
        if not emoji:
            errors.append(f"[new {idx}] 'emoji' is required")
            continue
        p = Path(str(raw_path)).expanduser().resolve()
        effective_path = p
        original_for_log: Path | None = None
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    magic_pre = f.read(16)
            except OSError as e:
                errors.append(f"[new {idx}] could not read sticker file: {e}")
                continue
            if _detect_sticker_format(magic_pre) != "png":
                try:
                    effective_path = prepare_sticker_webp(
                        p,
                        output_path=scratch_dir / f"_new_{idx}.sticker.png",
                        output_format="png",
                    )
                    original_for_log = p
                except (StickerConversionError, FileNotFoundError) as e:
                    errors.append(f"[new {idx}] transcode failed: {e}")
                    continue
                except Exception as e:  # Pillow UnidentifiedImageError etc.
                    errors.append(
                        f"[new {idx}] transcode failed: "
                        f"{type(e).__name__}: {e}",
                    )
                    continue
        err = _validate_sticker_webp(effective_path)
        if err:
            errors.append(f"[new {idx}] {err}")
            continue
        resolved_new.append((effective_path, emoji, original_for_log))
    if errors:
        shutil.rmtree(scratch_dir, ignore_errors=True)
        return _err(
            "Error: new sticker validation failed:\n  " + "\n  ".join(errors),
        )

    staging_root = channel._media_dir / "sticker_pack_staging"
    staging_dir = staging_root / uuid.uuid4().hex
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Fetch every existing sticker first — the user's account must
    # be able to decrypt the pack (installed OR owned).  If *any*
    # fetch fails we bail out; otherwise we'd quietly lose stickers
    # in the new pack, which is the worst possible UX ("agent
    # ate my crab sticker").
    combined: list[dict] = []
    try:
        for idx, s in enumerate(existing):
            try:
                old_sid = int(s.get("id", idx))
            except (TypeError, ValueError):
                old_sid = idx
            old_emoji = str(s.get("emoji") or "🙂")
            fetched = await channel.client.get_sticker(
                base_pack_id,
                old_sid,
                staging_dir,
            )
            if fetched is None:
                return _err(
                    f"Error: failed to fetch existing sticker "
                    f"{base_pack_id[:12]}:{old_sid} from the base pack. "
                    "Install the pack first (signal_install_sticker_pack "
                    "with pack_key) so signal-cli can decrypt it, then "
                    "retry.",
                )
            # ``get_sticker`` names the file after the *old* sticker
            # id; rename to the new consecutive id for the manifest.
            # Detect the actual format from magic bytes — the existing
            # pack might have been uploaded as PNG, WebP, or a mix.
            with open(fetched, "rb") as f:
                old_magic = f.read(16)
            old_fmt = _detect_sticker_format(old_magic) or "webp"
            old_ext = "png" if old_fmt == "png" else "webp"
            old_mime = "image/png" if old_fmt == "png" else "image/webp"
            target = staging_dir / f"{len(combined)}.{old_ext}"
            fetched.rename(target)
            combined.append(
                {
                    "emoji": old_emoji,
                    "staged_path": str(target),
                    "source_path": f"pack:{base_pack_id}:{old_sid}",
                    "file": target.name,
                    "contentType": old_mime,
                },
            )

        for src, emoji, original in resolved_new:
            with open(src, "rb") as f:
                new_magic = f.read(16)
            new_fmt = _detect_sticker_format(new_magic) or "webp"
            new_ext = "png" if new_fmt == "png" else "webp"
            new_mime = "image/png" if new_fmt == "png" else "image/webp"
            target = staging_dir / f"{len(combined)}.{new_ext}"
            shutil.copy2(src, target)
            combined.append(
                {
                    "emoji": emoji,
                    "staged_path": str(target),
                    "source_path": str(original or src),
                    "transcoded": original is not None,
                    "file": target.name,
                    "contentType": new_mime,
                },
            )

        # Same manifest shape as ``signal_create_sticker_pack`` —
        # ``file``/``contentType``/``emoji`` per entry.  The ``id``
        # shape the Signal Desktop app uses is NOT what signal-cli's
        # ``uploadStickerPack`` expects (it rejects with
        # ``Must set a 'file' field on each sticker``).  Cover is
        # omitted so signal-cli uses the first sticker automatically,
        # same tradeoff as create (see note there).
        manifest = {
            "title": str(base_pack.get("title") or "CoPaw sticker pack"),
            "author": str(base_pack.get("author") or ""),
            "stickers": [
                {
                    "file": entry["file"],
                    "contentType": entry["contentType"],
                    "emoji": entry["emoji"],
                }
                for entry in combined
            ],
        }
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as e:
        return _err(f"Error: failed to stage combined pack: {e}")
    finally:
        # Transcoded copies have been copied into staging (or the
        # staging failed); either way the scratch dir is done.
        shutil.rmtree(scratch_dir, ignore_errors=True)

    url = await channel.client.upload_sticker_pack(str(manifest_path))
    if not url:
        return _err(
            f"Error: uploadStickerPack failed for combined pack.  "
            f"Staging dir kept at {staging_dir} for inspection.",
        )
    parsed = _parse_signal_art_url(url)
    if parsed is None:
        return _err(
            f"Error: upload succeeded but returned URL has no "
            f"pack_id/pack_key fragment: {url}",
        )
    pack_id, pack_key = parsed

    # Label precedence for the grown pack: explicit arg wins; else
    # inherit the base pack's label from the registry so "crabs" →
    # "crabs" across generations.  No registry entry for base =
    # no inherited label.
    from ...app.channels.signal.sticker_pack_registry import (
        get_pack,
        mark_superseded,
        upsert_pack,
    )

    resolved_label = (label or "").strip() or None
    if resolved_label is None:
        base_entry = await get_pack(channel._media_dir, base_pack_id)
        if base_entry and base_entry.get("label"):
            resolved_label = base_entry["label"]

    payload = {
        "pack_id": pack_id,
        "pack_key": pack_key,
        "previous_pack_id": base_pack_id,
        "install_url": url,
        "title": manifest["title"],
        "author": manifest["author"],
        "label": resolved_label,
        "staged_at": str(staging_dir),
        "stickers": [
            {
                "id": i,
                "emoji": entry["emoji"],
                "source_path": entry["source_path"],
                "transcoded": entry.get("transcoded", False),
                "staged_path": entry["staged_path"],
            }
            for i, entry in enumerate(combined)
        ],
    }

    try:
        await upsert_pack(
            channel._media_dir,
            {
                **payload,
                "source": "uploaded",
            },
        )
        # Mark the base as superseded so future ``signal_list_sticker_packs``
        # output flags it for the agent.  No-op if the base was never
        # in the registry (e.g. installed outside CoPaw before this
        # feature shipped).
        await mark_superseded(
            channel._media_dir,
            base_pack_id,
            pack_id,
        )
    except Exception as e:
        logger.warning("sticker-pack-registry upsert failed: %s", e)

    # Same staging sweep as create — prevents unbounded growth
    # when agent grows a pack many times over a session.
    _prune_staging_dir(staging_root, keep=staging_dir)

    preamble = (
        f"Uploaded new pack superseding {base_pack_id[:12]}... with "
        f"{len(combined)} stickers ({len(existing)} existing + "
        f"{len(resolved_new)} new).  Reference the new pack_id for "
        "future sends.\n"
    )
    return _ok_text(
        preamble + json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _resolve_current_signal_target() -> tuple[str, bool] | None:
    """Best-effort: infer ``(to, is_group)`` from the current request.

    Reads :func:`qwenpaw.app.agent_context.get_current_channel_meta`
    — populated by the agent runner from ``request.channel_meta``.
    Returns ``None`` when there's no current request, the current
    request didn't originate from Signal, or the meta dict doesn't
    name a recipient.
    """
    from ...app.agent_context import get_current_channel_meta

    meta = get_current_channel_meta() or {}
    if meta.get("platform") != "signal":
        return None
    group_id = str(meta.get("group_id") or "").strip()
    if group_id:
        return group_id, True
    source = str(meta.get("source") or "").strip()
    if source:
        return source, False
    return None


@tool_descriptor(
    enabled_by_default=False,
    async_execution=True,
    tool_type="internal",
    policy_name="SignalSendSticker",
    default_policy="allow",
    policy_reason="Signal sticker tool (Signal channel only)",
    ui_description="Send a Signal sticker",
    ui_icon="🦀",
    requires_channels=_SIGNAL_CHANNELS,
)
async def signal_send_sticker(
    pack_id: str,
    sticker_id: int,
    to: str | None = None,
    is_group: bool = False,
) -> ToolResponse:
    """Send a sticker from a pack to a Signal chat.

    The sticker is delivered as a true Signal sticker (with pack
    metadata) — recipients that have the pack installed see the
    pack context; others auto-fetch the sticker image from the
    sticker CDN.

    Args:
        pack_id (`str`):
            Hex pack identifier of a pack this account owns or has
            installed.
        sticker_id (`int`):
            Sticker index within the pack.
        to (`str`, optional):
            Recipient: phone number (``+85200000001``) for DMs, or
            base64 group ID (ending ``==``) for groups.  When
            omitted, auto-resolves to the current Signal request's
            sender (DM source or group id, derived from the agent
            runner's current ``channel_meta``).  Pass explicitly
            when sending to someone other than the current chat.
        is_group (`bool`):
            When True, ``to`` is treated as a group id regardless
            of formatting.  Ignored when ``to`` is auto-resolved
            (we derive ``is_group`` from whether the current
            context has a ``group_id``).

    Returns:
        `ToolResponse`:
            TextBlock confirming the sent timestamp or an error.
    """
    try:
        channel = await _get_signal_channel()
    except LookupError as e:
        return _err(f"Error: {e}")

    pack_id = (pack_id or "").strip()
    if not pack_id:
        return _err("Error: pack_id is required.")
    try:
        sid = int(sticker_id)
    except (TypeError, ValueError):
        return _err(
            f"Error: sticker_id must be an integer, got {sticker_id!r}",
        )

    target = (to or "").strip()
    if not target:
        resolved = _resolve_current_signal_target()
        if resolved is None:
            return _err(
                "Error: `to` omitted but no current Signal request "
                "context — pass the recipient explicitly "
                "(phone number or group id).",
            )
        target, is_group = resolved

    try:
        ts = await channel.client.send_sticker_message(
            target,
            pack_id,
            sid,
            is_group=is_group,
        )
    except TimeoutError:
        # signal-cli finishes a timed-out send in the background, so a
        # retry here delivers the sticker twice.
        return _err(
            f"Warning: sending sticker {pack_id[:12]}:{sid} to "
            f"{target[:24]} timed out waiting for signal-cli, but it may "
            "already have been delivered.  Do NOT resend it; ask the "
            "user whether it arrived first.",
        )
    if ts is None:
        return _err(
            f"Error: sending sticker {pack_id[:12]}:{sid} to {target[:24]} "
            "failed.  Confirm the pack is installed for this account "
            "(signal_list_sticker_packs) and the recipient handle is "
            "reachable.",
        )
    return _ok_text(
        f"Sent sticker {pack_id[:12]}:{sid} to {target[:24]}"
        f"{' (group)' if is_group else ''} at ts={ts}.",
    )
