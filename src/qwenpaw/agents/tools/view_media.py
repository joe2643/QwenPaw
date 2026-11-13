# -*- coding: utf-8 -*-
"""Load image or video files into the LLM context for analysis."""

import asyncio
import hashlib
import ipaddress
import logging
import mimetypes
import os
import socket
import unicodedata
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

import httpx
from agentscope.message import (
    DataBlock,
    TextBlock,
    URLSource,
    ToolResultState,
)
from agentscope.tool import ToolChunk

from ...config.context import get_current_workspace_dir
from ...constant import EnvVarLoader, WORKING_DIR
from ...runtime.tool_registry import tool_descriptor
from ...utils.io_utils import make_dirs_async, run_sync_io, write_bytes_async
from ...utils.outbound_media import stage_outbound_file
from ...providers.capping_formatter import MAX_INLINE_MEDIA_BYTES
from .file_io import _path_to_file_url, _resolve_file_path
from ..utils.image_freezing import (
    freeze_image_bytes,
    freeze_local_image,
    validate_image_bytes,
)

logger = logging.getLogger(__name__)

_REMOTE_IMAGE_CHUNK_SIZE = 64 * 1024
_REMOTE_IMAGE_CONNECT_TIMEOUT = 5.0
_REMOTE_IMAGE_READ_TIMEOUT = 10.0
_REMOTE_IMAGE_TOTAL_TIMEOUT = 30.0
_REMOTE_IMAGE_MAX_REDIRECTS = 3
_REMOTE_IMAGE_DOWNLOAD_MAX_MB_ENV = "QWENPAW_REMOTE_IMAGE_DOWNLOAD_MAX_MB"
_REMOTE_IMAGE_DOWNLOAD_DEFAULT_MB = 50
_REMOTE_IMAGE_SUFFIXES = {
    "image/bmp": ".bmp",
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tiff",
    "image/webp": ".webp",
}


@dataclass(frozen=True)
class _RemoteImageTarget:
    """Describe one validated remote target with a DNS-pinned URL."""

    request_url: str
    host_header: str
    server_hostname: str


def _remote_image_download_max_bytes() -> int:
    """Return the configured remote image download limit in bytes."""
    max_mb = EnvVarLoader.get_int(
        _REMOTE_IMAGE_DOWNLOAD_MAX_MB_ENV,
        default=_REMOTE_IMAGE_DOWNLOAD_DEFAULT_MB,
    )
    if max_mb <= 0:
        max_mb = _REMOTE_IMAGE_DOWNLOAD_DEFAULT_MB
    return max_mb * 1024 * 1024


async def _resolve_signed_media_url(local_path: str) -> str | None:
    """Promote a local media file to a media-server signed URL.

    URL-capable providers (DashScope/Qwen-VL, zhipu, …) then fetch the
    file themselves instead of the request inlining base64 (2 MB cap in
    ``_format_openai_video_block``).  Returns ``None`` — keeping the
    ``file://`` + base64 pipeline — when the media server is down,
    refuses the path (outside allowed_dirs, oversized), or signs a
    loopback URL that a remote endpoint could never fetch.  Only
    DashScope requests carry the URL itself: for every other provider
    ``_inline_own_media_url_images`` resolves own-server image URLs
    straight back to the local file.
    """
    try:
        from ...app.channels.media_utils import resolve_media_url

        resolved_url = await resolve_media_url(local_path)
    except Exception:
        logger.debug(
            "view_media: signed-URL resolution failed for %s",
            local_path,
            exc_info=True,
        )
        return None
    if not isinstance(resolved_url, str):
        return None
    if not resolved_url.startswith(("http://", "https://")):
        return None
    # A loopback/private origin means no tunnel is configured — remote
    # LLM endpoints cannot fetch it, so base64 inline is strictly better.
    if resolved_url.startswith(
        ("http://127.", "http://localhost", "http://[::1]", "http://0.0.0.0"),
    ):
        return None
    return resolved_url


def _media_data_block(
    url: str,
    modality: str,
    media_type: str | None = None,
) -> DataBlock:
    """Build a DataBlock from a URL, inferring ``media_type`` from the path.

    Mirrors the behaviour of the deleted ``_compat.message.ImageBlock`` /
    ``VideoBlock`` shim: when ``mimetypes.guess_type`` can't decide we
    fall back to a wildcard like ``image/*`` so the formatter still
    routes the block as the right modality.

    ``media_type`` overrides the guess — signed media-server URLs carry
    no file extension, so callers pass the mime derived from the local
    file (providers dispatch decoding off the type; see the APNG
    content-type note in ``media_server.py``).
    """
    if not media_type:
        media_type, _ = mimetypes.guess_type(url)
    if not media_type:
        media_type = f"{modality}/*"
    return DataBlock(source=URLSource(url=url, media_type=media_type))


async def _maybe_describe_via_fallback(
    *,
    slot_attr: str,
    media_kind: str,
    signed_url: str | None,
    prompt: str,
    media_block: "DataBlock | None" = None,
    media_type: str | None = None,
) -> ToolChunk | None:
    """Delegate to the agent's fallback model and wrap the description
    as a successful ToolChunk, or return ``None`` to let the caller
    fall through to the placeholder hint.

    Only ever fires when the active model can't see the media (the
    caller gates on ``fallback_hint``).  Requires a signed HTTP(S) URL —
    the fallback provider fetches it, so a bare local path is useless.

    ``media_block`` is included in the successful result so the
    user/frontend still sees the media (the downstream media-strip
    pipeline removes it before it reaches the — media-blind — primary
    model).  ``media_type`` is the file's real mime, forwarded so the
    native-formatter path doesn't mislabel it.
    """
    if not signed_url or not signed_url.startswith(("http://", "https://")):
        return None
    try:
        from .media_fallback import describe_media_via_fallback

        description = await describe_media_via_fallback(
            slot_attr=slot_attr,
            media_kind=media_kind,
            signed_url=signed_url,
            prompt=prompt,
            media_type=media_type,
        )
    except Exception:
        logger.debug(
            "view_media: fallback delegation raised",
            exc_info=True,
        )
        return None
    if not description:
        return None
    note = (
        f"[The active model can't see {media_kind}s, so this was "
        f"described by the configured fallback model:]\n\n{description}"
    )
    content: list = []
    if media_block is not None:
        content.append(media_block)
    content.append(TextBlock(type="text", text=note))
    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=content,
    )


_IMAGE_EXTENSIONS = {
    ".png",
    ".apng",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
}

_VIDEO_EXTENSIONS = {
    ".mp4",
    ".webm",
    ".mpeg",
    ".mov",
    ".avi",
    ".mkv",
}

_AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".ogg",
    ".flac",
    ".m4a",
    ".amr",
    ".opus",
}


def _is_url(path: str) -> bool:
    """Return True if *path* looks like an HTTP(S) URL."""
    return path.startswith(("http://", "https://"))


# Streaming platforms that serve HTML pages, not raw media bytes.
# Upstream vision endpoints (z.ai, mimo, qwen-vl) fetch ``video_url``
# server-side and expect direct mp4/webm; passing a YouTube / TikTok /
# X URL makes them get back HTML and 400 with ``1210 图片输入格式/解析
# 错误``.  Reject these URLs early with an instructive error so the
# agent immediately knows to ``yt-dlp`` them to a local file and retry.
_STREAMING_PLATFORM_HOST_HINTS = (
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "douyin.com",
    "bilibili.com",
    "x.com/i/videos/",
    "x.com/i/status/",
    "twitter.com",
    "instagram.com",
    "facebook.com/watch",
    "fb.watch",
    "vimeo.com",
)


def _is_streaming_platform_url(url: str) -> bool:
    """Return True for URLs hosted by platforms that serve HTML, not
    raw media bytes — those need an extractor (yt-dlp etc.) before
    they can be loaded into a vision model.
    """
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    full = (parsed.hostname or "") + (parsed.path or "")
    return any(
        hint in host or hint in full for hint in _STREAMING_PLATFORM_HOST_HINTS
    )


def _streaming_platform_error(url: str, media_type: str) -> ToolChunk:
    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=[
            TextBlock(
                type="text",
                text=(
                    f"Error: cannot load {media_type} directly from a "
                    f"streaming platform URL: {url}\n\n"
                    f"Vision models fetch ``{media_type}_url`` from the "
                    f"server side and need raw media bytes (mp4 / webm "
                    f"/ etc.), but streaming sites return HTML.  "
                    f"Download with yt-dlp first, then call view_"
                    f"{media_type} with the local path:\n\n"
                    f"```\n"
                    f"yt-dlp -f 'best[height<=720][ext=mp4]/best[height<=720]' "
                    f"-o '/tmp/yt_%(id)s.%(ext)s' '{url}'\n"
                    f"# then\n"
                    f"view_{media_type}(/tmp/yt_<id>.mp4)\n"
                    f"```"
                ),
            ),
        ],
    )


def _resolve_host_addresses(host: str, port: int) -> tuple[str, ...]:
    """Resolve a remote host to its candidate IP addresses."""
    infos = socket.getaddrinfo(
        host,
        port,
        type=socket.SOCK_STREAM,
    )
    addresses = (
        str(info[4][0]).split("%", maxsplit=1)[0] for info in infos if info[4]
    )
    return tuple(dict.fromkeys(addresses))


def _url_host(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """Format an IP address for use as a URL host."""
    return f"[{address}]" if address.version == 6 else str(address)


def _host_header(host: str, port: int | None, scheme: str) -> str:
    """Build the original authority for HTTP virtual hosting."""
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        authority = host.encode("idna").decode("ascii")
    else:
        authority = _url_host(literal)

    default_port = 443 if scheme == "https" else 80
    if port is not None and port != default_port:
        return f"{authority}:{port}"
    return authority


# pylint: disable-next=too-many-branches,too-many-return-statements
async def _resolve_remote_image_target(
    url: str,
) -> tuple[_RemoteImageTarget | None, str | None]:
    """Validate a URL and pin its request to one checked IP address."""
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except (UnicodeError, ValueError):
        return None, "remote image URL is invalid"

    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None, "remote image URL must use HTTP or HTTPS"
    if parsed.username is not None or parsed.password is not None:
        return None, "remote image URL must not contain credentials"

    host = parsed.hostname.rstrip(".")
    if host.lower() == "localhost":
        return None, "remote image URL targets a non-public address"

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        try:
            addresses = await run_sync_io(
                _resolve_host_addresses,
                host,
                port,
            )
        except OSError:
            return None, "remote image host could not be resolved"
    else:
        addresses = (str(literal),)

    if not addresses:
        return None, "remote image host could not be resolved"
    validated: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for value in addresses:
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            return None, "remote image host resolved to an invalid address"
        if not address.is_global:
            return None, "remote image URL targets a non-public address"
        validated.append(address)

    selected = validated[0]
    request_netloc = _url_host(selected)
    if parsed.port is not None:
        request_netloc = f"{request_netloc}:{parsed.port}"
    request_url = urllib.parse.urlunsplit(
        (
            parsed.scheme,
            request_netloc,
            parsed.path,
            parsed.query,
            "",
        ),
    )
    try:
        server_hostname = host.encode("idna").decode("ascii")
        host_header = _host_header(host, parsed.port, parsed.scheme)
    except UnicodeError:
        return None, "remote image URL is invalid"
    return (
        _RemoteImageTarget(
            request_url=request_url,
            host_header=host_header,
            server_hostname=server_hostname,
        ),
        None,
    )


# pylint: disable-next=too-many-return-statements
async def _download_remote_image(
    url: str,
    max_bytes: int,
) -> tuple[bytes | None, str | None]:
    """Download one remote image with bounded resource usage."""
    current_url = url
    timeout = httpx.Timeout(
        _REMOTE_IMAGE_READ_TIMEOUT,
        connect=_REMOTE_IMAGE_CONNECT_TIMEOUT,
    )
    try:
        async with asyncio.timeout(_REMOTE_IMAGE_TOTAL_TIMEOUT):
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=timeout,
                trust_env=False,
            ) as client:
                for _ in range(_REMOTE_IMAGE_MAX_REDIRECTS + 1):
                    (
                        target,
                        validation_error,
                    ) = await _resolve_remote_image_target(current_url)
                    if validation_error is not None or target is None:
                        return None, validation_error

                    # Connect to the checked IP while preserving the origin.
                    async with client.stream(
                        "GET",
                        target.request_url,
                        headers={"Host": target.host_header},
                        extensions={
                            "sni_hostname": target.server_hostname,
                        },
                    ) as response:
                        if response.is_redirect:
                            location = response.headers.get("location")
                            if not location:
                                return (
                                    None,
                                    "remote image redirect is missing a URL",
                                )
                            current_url = urllib.parse.urljoin(
                                current_url,
                                location,
                            )
                            continue

                        try:
                            response.raise_for_status()
                        except httpx.HTTPStatusError:
                            return (
                                None,
                                "remote server returned HTTP "
                                f"{response.status_code}",
                            )

                        content_length = response.headers.get(
                            "content-length",
                        )
                        if content_length:
                            try:
                                reported_size = int(content_length)
                            except ValueError:
                                reported_size = 0
                            if 0 < max_bytes < reported_size:
                                return (
                                    None,
                                    "remote image exceeds the "
                                    f"{max_bytes}-byte download limit",
                                )

                        content = bytearray()
                        async for chunk in response.aiter_bytes(
                            chunk_size=_REMOTE_IMAGE_CHUNK_SIZE,
                        ):
                            if 0 < max_bytes < len(content) + len(chunk):
                                return (
                                    None,
                                    "remote image exceeds the "
                                    f"{max_bytes}-byte download limit",
                                )
                            content.extend(chunk)
                        return bytes(content), None
                return None, "remote image exceeded redirect limit"
    except (TimeoutError, httpx.TimeoutException):
        return None, "remote image download timed out"
    except (httpx.RequestError, OSError, ValueError):
        return None, "remote image download failed"


def _remote_image_name(url: str) -> str:
    """Return a display-only filename for a remote image URL."""
    path = urllib.parse.urlsplit(url).path
    return Path(unquote(path)).name or "remote-image"


async def _stage_remote_image_for_compression(
    image_bytes: bytes,
    media_type: str,
) -> Path:
    """Store an oversized remote image in the current workspace."""
    workspace_dir = get_current_workspace_dir() or WORKING_DIR
    downloads_dir = workspace_dir / "downloads"
    await make_dirs_async(downloads_dir)

    digest = hashlib.sha256(image_bytes).hexdigest()[:16]
    suffix = _REMOTE_IMAGE_SUFFIXES[media_type]
    image_path = downloads_dir / f"remote-image-{digest}{suffix}"
    await write_bytes_async(
        image_path,
        image_bytes,
        new_file_mode=0o644,
    )
    return image_path.resolve()


def _oversized_remote_image_chunk(
    image_path: Path,
    image_size: int,
) -> ToolChunk:
    """Tell the agent how to process a downloaded oversized image."""
    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=[
            TextBlock(
                type="text",
                text=(
                    f"Remote image is {image_size} bytes and exceeds the "
                    f"{MAX_INLINE_MEDIA_BYTES}-byte inline image limit. "
                    f"It was downloaded to: {image_path}. Compress or "
                    "resize this local file below the inline limit, then "
                    "call view_image with the compressed file path."
                ),
            ),
        ],
    )


def _image_error_chunk(error: str | None) -> ToolChunk:
    """Build a text-only result for an unavailable remote image."""
    detail = error or "unknown error"
    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=[
            TextBlock(
                type="text",
                text=f"Error: failed to load remote image: {detail}",
            ),
        ],
    )


def _validate_url_extension(
    url: str,
    allowed_extensions: set[str],
    mime_prefix: str,
) -> Optional[ToolChunk]:
    """Optionally validate that the URL path has an allowed extension.

    Returns an error ``ToolChunk`` when the extension is clearly
    unsupported (or points at a streaming platform that serves HTML
    rather than raw media bytes), or ``None`` to let it through
    (including when the URL has no recognisable extension, e.g.
    dynamic endpoints).
    """
    if _is_streaming_platform_url(url):
        return _streaming_platform_error(url, mime_prefix)
    url_path = urllib.parse.urlparse(url).path
    ext = Path(url_path).suffix.lower()
    if not ext:
        return None
    mime, _ = mimetypes.guess_type(url_path)
    if ext not in allowed_extensions and (
        not mime or not mime.startswith(f"{mime_prefix}/")
    ):
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                TextBlock(
                    type="text",
                    text=f"Error: URL does not point to a "
                    f"supported {mime_prefix} format: {url}",
                ),
            ],
        )
    return None


def _validate_media_path(
    file_path: str,
    allowed_extensions: set[str],
    mime_prefix: str,
) -> tuple[Path, Optional[ToolChunk]]:
    """Validate a local media file path.

    Returns ``(resolved_path, None)`` on success or
    ``(_, error_response)`` on failure.
    """
    file_path = unquote(file_path)
    file_path = unicodedata.normalize(
        "NFC",
        os.path.expanduser(file_path),
    )
    try:
        resolved = Path(_resolve_file_path(file_path))
    except ValueError as e:
        return Path(file_path), ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[TextBlock(type="text", text=f"Error: {e}")],
        )

    if not resolved.exists() or not resolved.is_file():
        return resolved, ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                TextBlock(
                    type="text",
                    text=f"Error: {file_path} does not exist "
                    "or is not a file.",
                ),
            ],
        )

    ext = resolved.suffix.lower()
    mime, _ = mimetypes.guess_type(str(resolved))
    if ext not in allowed_extensions and (
        not mime or not mime.startswith(f"{mime_prefix}/")
    ):
        return resolved, ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                TextBlock(
                    type="text",
                    text=f"Error: {resolved.name} is not a "
                    f"supported {mime_prefix} format.",
                ),
            ],
        )

    return resolved, None


def _load_local_image(
    image_path: str,
) -> tuple[Path, DataBlock | None, ToolChunk | None, str | None]:
    """Resolve, validate, and freeze one local image transaction."""
    resolved, validation_error = _validate_media_path(
        image_path,
        _IMAGE_EXTENSIONS,
        "image",
    )
    if validation_error is not None:
        return resolved, None, validation_error, None
    frozen, freeze_error = freeze_local_image(resolved)
    return resolved, frozen, None, freeze_error


async def _probe_multimodal_if_needed(
    media_type: str = "image",
) -> bool | None:
    """Trigger a multimodal probe if capability is unknown (None).

    For ``image``: runs an image-only probe (~3s) and fires the full
    probe (image + video) as a background task so video support is
    persisted without blocking the caller.

    For ``video``: runs the full probe and waits for the video result,
    since video support cannot be inferred from the image probe alone.

    Uses the same executing-model resolution as ``_get_active_model_info``
    so capability checks and probes target the same provider/model.

    Returns the probe result (True/False) for the requested media type,
    or None if no probe was needed or the probe failed.
    """
    try:
        from ..prompt import _get_active_model_info, _get_active_model_slot
        from ...providers.provider_manager import ProviderManager

        model_info, _ = await run_sync_io(_get_active_model_info)
        if model_info is None or model_info.supports_multimodal is not None:
            return None

        manager = ProviderManager.get_instance()
        active = await run_sync_io(_get_active_model_slot)
        if not active:
            return None

        if media_type == "image":
            logger.info(
                "Multimodal capability unknown for %s/%s — "
                "running image-only probe...",
                active.provider_id,
                active.model,
            )
            result = await manager.probe_model_multimodal(
                active.provider_id,
                active.model,
                image_only=True,
            )
            supports = result.get("supports_image", False)
            logger.info(
                "Image probe completed for %s/%s: supports_image=%s",
                active.provider_id,
                active.model,
                supports,
            )
            # Fire full probe in background to persist video support too
            asyncio.create_task(
                manager.probe_model_multimodal(
                    active.provider_id,
                    active.model,
                ),
            )
        else:
            # video: must run full probe to get video result
            logger.info(
                "Multimodal capability unknown for %s/%s — "
                "running full probe for video support...",
                active.provider_id,
                active.model,
            )
            result = await manager.probe_model_multimodal(
                active.provider_id,
                active.model,
            )
            supports = result.get("supports_video", False)
            logger.info(
                "Full probe completed for %s/%s: supports_video=%s",
                active.provider_id,
                active.model,
                supports,
            )
        return supports
    except Exception as e:
        logger.warning("Auto-probe in view_media failed: %s", e)
        return None


def _check_multimodal_support(media_type: str = "image") -> bool:
    """Check whether the active model supports the given media type (sync).

    For ``image``: returns True when supports_image or supports_multimodal
    is explicitly True.
    For ``video``: returns True only when supports_video is explicitly True.

    Returns False for unknown (None) or explicitly unsupported (False).
    The tool is still *registered*; the async probe path handles the
    probe-on-demand logic.
    """
    try:
        from ..prompt import _get_active_model_info

        model_info, _ = _get_active_model_info()
        if model_info is None:
            return True
        if media_type == "video":
            return model_info.supports_video is True
        # image: True if supports_image or the combined supports_multimodal
        return (
            model_info.supports_image is True
            or model_info.supports_multimodal is True
        )
    except Exception:
        return True


def _get_multimodal_fallback_hint(media_type: str, path: str) -> str:
    """Build a text hint for the model when multimodal is not available.

    The actual media block is still included in the response so the
    frontend/user can see it; the hint tells the agent it cannot perceive
    the media itself.
    """
    try:
        from ..prompt import get_active_model_multimodal_raw

        raw = get_active_model_multimodal_raw()
    except Exception:
        raw = None

    if raw is None:
        logger.warning(
            "view_%s was called but multimodal capability has not been "
            "confirmed for the active model. The %s at '%s' will be "
            "shown to the user but the model cannot see it. "
            "To fix, set supports_multimodal=true in provider settings.",
            media_type,
            media_type,
            path,
        )
        return (
            f"[Note: this model does not appear to support multimodal "
            f"input — no multimodal capability was detected. You cannot "
            f"see this {media_type}, but it has been shown to the user. "
            f"Inform the user that you cannot analyze the {media_type} "
            f"content. If they believe this model supports vision, they "
            f"can override this in provider settings by setting "
            f"`supports_multimodal: true`, then retry.]"
        )

    logger.warning(
        "view_%s was called but the active model explicitly does not "
        "support multimodal input. The %s at '%s' will be shown to "
        "the user but the model cannot see it.",
        media_type,
        media_type,
        path,
    )
    return (
        f"[Note: the current model does not support multimodal input — "
        f"you cannot see this {media_type}, but it has been shown to "
        f"the user. Inform the user that you cannot analyze the "
        f"{media_type} content. If they believe this model actually "
        f"supports vision, they can override `supports_multimodal: true` "
        f"in the provider settings, or switch to a vision-capable model.]"
    )


_IMAGE_FALLBACK_PROMPT = (
    "Describe this image in detail. Report exactly what is visible: "
    "objects, text, colours, layout, and anything notable."
)
_VIDEO_FALLBACK_PROMPT = (
    "Describe this video in detail. Report what happens over time: "
    "scenes, motion, on-screen text, colours, and notable moments."
)


@tool_descriptor(
    requires_sandbox=("file_read", "file_write"),
    async_execution=True,
    tool_type="file",
    target_param="image_path",
    policy_name="ViewImage",
    default_policy="allow",
    policy_reason="Image view (global)",
    decision_model_local_read=True,
    ui_description="Load an image into LLM context for visual analysis",
    ui_icon="🖼️",
    display_to_user=False,
)
# pylint: disable-next=too-many-return-statements
async def view_image(image_path: str, prompt: str = "") -> ToolChunk:
    """Load an image file into the LLM context so the model can see it.

    Use this after desktop_screenshot or any tool that
    produces an image file path.  Also accepts an HTTP(S) URL for
    online images. Remote images are downloaded, validated, and frozen
    before they are added to the model context.

    When the active model can't see images, the tool delegates to the
    agent's configured fallback image model (if any) and returns its
    text description; otherwise the image is still returned (so the
    user/frontend can see it) with a hint that the agent can't perceive
    it.

    Args:
        image_path (`str`):
            Local path or HTTP(S) URL of the image to view.
        prompt (`str`):
            Optional question for the fallback model — what to look for
            in the image.  Ignored when the active model sees the image
            natively.  Defaults to a general description request.

    Returns:
        `ToolChunk`:
            An ImageBlock the model can inspect, or an error message.
    """
    # Determine whether we need a fallback hint
    fallback_hint: str | None = None
    if not await run_sync_io(_check_multimodal_support, "image"):
        probe_result = await _probe_multimodal_if_needed("image")
        if probe_result is not True:
            fallback_hint = await run_sync_io(
                _get_multimodal_fallback_hint,
                "image",
                image_path,
            )

    if _is_url(image_path):
        err = _validate_url_extension(
            image_path,
            _IMAGE_EXTENSIONS,
            "image",
        )
        if err is not None:
            return err
        if fallback_hint:
            url_mime, _ = mimetypes.guess_type(image_path)
            described = await _maybe_describe_via_fallback(
                slot_attr="fallback_image_model",
                media_kind="image",
                signed_url=image_path,
                prompt=prompt or _IMAGE_FALLBACK_PROMPT,
                media_block=_media_data_block(image_path, "image"),
                media_type=url_mime,
            )
            if described is not None:
                return described

        download_limit = _remote_image_download_max_bytes()
        image_bytes, download_error = await _download_remote_image(
            image_path,
            download_limit,
        )
        if download_error is not None or image_bytes is None:
            return _image_error_chunk(download_error)

        if len(image_bytes) > MAX_INLINE_MEDIA_BYTES:
            media_type, validation_error = await run_sync_io(
                validate_image_bytes,
                image_bytes,
                _remote_image_name(image_path),
            )
            if validation_error is not None or media_type is None:
                return _image_error_chunk(validation_error)
            try:
                local_path = await _stage_remote_image_for_compression(
                    image_bytes,
                    media_type,
                )
            except OSError as exc:
                return _image_error_chunk(
                    f"failed to save oversized remote image: {exc}",
                )
            return _oversized_remote_image_chunk(
                local_path,
                len(image_bytes),
            )

        frozen_image, freeze_error = await run_sync_io(
            freeze_image_bytes,
            image_bytes,
            _remote_image_name(image_path),
        )
        if freeze_error is not None or frozen_image is None:
            return _image_error_chunk(freeze_error)

        text_msg = (
            fallback_hint
            if fallback_hint
            else "Image loaded from remote source."
        )
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                frozen_image,
                TextBlock(type="text", text=text_msg),
            ],
        )

    resolved, frozen_image, validation_error, freeze_error = await run_sync_io(
        _load_local_image,
        image_path,
    )
    if validation_error is not None:
        return validation_error
    if freeze_error is not None or frozen_image is None:
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                TextBlock(
                    type="text",
                    text=freeze_error or f"Error: failed to load {resolved}",
                ),
            ],
        )

    # Prefer a media-server signed URL (providers fetch it themselves);
    # fall back to the frozen base64 block when signing is unavailable.
    signed_url = await _resolve_signed_media_url(str(resolved))
    local_mime, _ = mimetypes.guess_type(str(resolved))
    image_block = (
        _media_data_block(signed_url, "image", media_type=local_mime)
        if signed_url
        else frozen_image
    )

    if fallback_hint:
        described = await _maybe_describe_via_fallback(
            slot_attr="fallback_image_model",
            media_kind="image",
            signed_url=signed_url,
            prompt=prompt or _IMAGE_FALLBACK_PROMPT,
            media_block=image_block,
            media_type=local_mime,
        )
        if described is not None:
            return described

    text_msg = (
        fallback_hint if fallback_hint else f"Image loaded: {resolved.name}"
    )
    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=[
            image_block,
            TextBlock(type="text", text=text_msg),
        ],
    )


@tool_descriptor(
    requires_sandbox=("file_read",),
    async_execution=True,
    tool_type="file",
    target_param="video_path",
    policy_name="ViewVideo",
    default_policy="allow",
    policy_reason="Video view (global)",
    decision_model_local_read=True,
    ui_description="Load a video into LLM context for visual analysis",
    ui_icon="🎥",
    display_to_user=False,
)
async def view_video(video_path: str, prompt: str = "") -> ToolChunk:
    """Load a video file into the LLM context so the model can see it.

    Use this when the user asks about a video file or when another
    tool produces a video file path. Unlike remote images, an HTTP(S)
    video URL is passed directly to the model without downloading or
    freezing. Durable remote video handling is outside the current scope.

    When the active model can't see video, the tool delegates to the
    agent's configured fallback video model (if any) and returns its
    text description; otherwise the video is still returned (so the
    user/frontend can see it) with a hint that the agent can't perceive
    it.

    Args:
        video_path (`str`):
            Local path or HTTP(S) URL of the video to view.
        prompt (`str`):
            Optional question for the fallback model — what to look for
            in the video.  Ignored when the active model sees the video
            natively.  Defaults to a general description request.

    Returns:
        `ToolChunk`:
            A VideoBlock the model can inspect, or an error message.
    """
    fallback_hint: str | None = None
    if not await run_sync_io(_check_multimodal_support, "video"):
        probe_result = await _probe_multimodal_if_needed("video")
        if probe_result is not True:
            fallback_hint = await run_sync_io(
                _get_multimodal_fallback_hint,
                "video",
                video_path,
            )

    if _is_url(video_path):
        err = _validate_url_extension(
            video_path,
            _VIDEO_EXTENSIONS,
            "video",
        )
        if err is not None:
            return err
        if fallback_hint:
            url_mime, _ = mimetypes.guess_type(video_path)
            described = await _maybe_describe_via_fallback(
                slot_attr="fallback_video_model",
                media_kind="video",
                signed_url=video_path,
                prompt=prompt or _VIDEO_FALLBACK_PROMPT,
                media_block=_media_data_block(video_path, "video"),
                media_type=url_mime,
            )
            if described is not None:
                return described
        text_msg = (
            fallback_hint
            if fallback_hint
            else f"Video loaded from URL: {video_path}"
        )
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                _media_data_block(video_path, "video"),
                TextBlock(type="text", text=text_msg),
            ],
        )

    resolved, err = _validate_media_path(
        video_path,
        _VIDEO_EXTENSIONS,
        "video",
    )
    if err is not None:
        return err

    # Prefer a media-server signed URL — for video this matters even
    # more than for images: the base64 fallback caps at 2 MB
    # (``MAX_INLINE_MEDIA_BYTES``), while the media server allows the
    # configured ``max_size_mb`` and DashScope-style endpoints fetch
    # the URL themselves.  Without one, the block points at a host-owned
    # snapshot so later turns do not depend on the source file.
    signed_url = await _resolve_signed_media_url(str(resolved))
    local_mime, _ = mimetypes.guess_type(str(resolved))
    if signed_url:
        block_url = signed_url
    else:
        try:
            snapshot = await stage_outbound_file(resolved)
        except (OSError, ValueError) as exc:
            return ToolChunk(
                is_last=True,
                state=ToolResultState.SUCCESS,
                content=[
                    TextBlock(text=f"Error: failed to stage video: {exc}"),
                ],
            )
        block_url = _path_to_file_url(str(snapshot))

    if fallback_hint:
        described = await _maybe_describe_via_fallback(
            slot_attr="fallback_video_model",
            media_kind="video",
            signed_url=signed_url,
            prompt=prompt or _VIDEO_FALLBACK_PROMPT,
            media_block=_media_data_block(
                block_url,
                "video",
                media_type=local_mime,
            ),
            media_type=local_mime,
        )
        if described is not None:
            return described
    text_msg = (
        fallback_hint if fallback_hint else f"Video loaded: {resolved.name}"
    )
    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=[
            _media_data_block(block_url, "video", media_type=local_mime),
            TextBlock(type="text", text=text_msg),
        ],
    )


@tool_descriptor(
    requires_sandbox=("file_read",),
    async_execution=True,
    tool_type="file",
    target_param="audio_path",
    policy_name="ListenAudio",
    default_policy="allow",
    policy_reason="Audio listen (global)",
    ui_description="Load audio into LLM context for transcription or analysis",
    ui_icon="\U0001f3a7",
    display_to_user=False,
)
async def view_audio(audio_path: str) -> ToolChunk:
    """Load an audio file so the model can listen to and understand it.

    Use this when the user asks about an audio file or when another
    tool produces an audio file path.  In ``auto`` mode (default) the
    audio is transcribed to text via the configured transcription
    backend.  In ``native`` mode the audio is sent directly to the
    model (only works when the model supports audio input).

    Args:
        audio_path (`str`):
            Local path of the audio file to listen to.

    Returns:
        `ToolChunk`:
            Transcribed text or an audio block the model can
            inspect, or an error / guidance message.
    """
    # --- Validate local path ---
    resolved, err = _validate_media_path(
        audio_path,
        _AUDIO_EXTENSIONS,
        "audio",
    )
    if err is not None:
        return err

    local_path = str(resolved)

    # --- Read audio_mode ---
    try:
        from ...config import load_config

        audio_mode = load_config().agents.audio_mode
    except Exception:
        audio_mode = "auto"

    # ================================================================
    # native mode: send audio directly to the model
    # ================================================================
    if audio_mode == "native":
        try:
            from ..utils.message_processing import (
                _convert_audio_to_wav,
                _FORMATTER_SUPPORTED_AUDIO_EXTS,
            )

            converted = await run_sync_io(
                _convert_audio_to_wav,
                local_path,
            )
        except Exception:
            converted = None
            from ..utils.message_processing import (
                _FORMATTER_SUPPORTED_AUDIO_EXTS,
            )

        ext = (os.path.splitext(local_path)[1] or "").lower()
        if converted:
            # Conversion succeeded — use the converted WAV file.
            audio_file = converted
        elif ext in _FORMATTER_SUPPORTED_AUDIO_EXTS:
            # Already a supported format (WAV/MP3), no conversion needed.
            audio_file = local_path
        else:
            # Unsupported format and conversion failed — return a clear
            # error instead of sending an unsupported audio block.
            return ToolChunk(
                is_last=True,
                state=ToolResultState.SUCCESS,
                content=[
                    TextBlock(
                        type="text",
                        text=(
                            f"Error: audio conversion failed for "
                            f"{resolved.name}. Install ffmpeg to enable "
                            f"native audio playback for this format."
                        ),
                    ),
                ],
            )

        try:
            snapshot = await stage_outbound_file(audio_file)
        except (OSError, ValueError) as exc:
            return ToolChunk(
                is_last=True,
                state=ToolResultState.SUCCESS,
                content=[
                    TextBlock(text=f"Error: failed to stage audio: {exc}"),
                ],
            )
        file_url = _path_to_file_url(str(snapshot))
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                _media_data_block(file_url, "audio"),
                TextBlock(
                    type="text",
                    text=(f"Audio loaded in native mode: " f"{resolved.name}"),
                ),
            ],
        )

    # ================================================================
    # auto mode (default): transcribe to text
    # ================================================================
    from ..utils.audio_transcription import transcribe_audio

    text = await transcribe_audio(local_path)

    if text:
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                TextBlock(
                    type="text",
                    text=(
                        f"[Audio transcript of {resolved.name}]:\n" f"{text}"
                    ),
                ),
            ],
        )

    # Transcription returned nothing — give actionable guidance
    try:
        from ...config import load_config

        provider_type = load_config().agents.transcription_provider_type
    except Exception:
        provider_type = "disabled"

    if provider_type == "disabled":
        guidance = (
            f"Error: audio transcription is not configured. "
            f"To enable it, go to Settings \u2192 Voice Transcription "
            f"and select a backend (Local Whisper or Whisper API), "
            f"then restart QwenPaw. "
            f"Alternatively, set audio_mode=native in the config to "
            f"send audio directly to models that support audio input."
        )
    else:
        guidance = (
            f"Error: transcription of {resolved.name} failed or "
            f"returned empty text. Check that the file contains "
            f"audible content and that the transcription backend "
            f"({provider_type}) is working correctly."
        )

    return ToolChunk(
        is_last=True,
        state=ToolResultState.SUCCESS,
        content=[TextBlock(type="text", text=guidance)],
    )
