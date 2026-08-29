# -*- coding: utf-8 -*-
"""Load image or video files into the LLM context for analysis."""

import logging
import mimetypes
import os
import unicodedata
import urllib.parse
from urllib.parse import unquote
from pathlib import Path
from typing import Optional

from agentscope.message import (
    DataBlock,
    TextBlock,
    URLSource,
    ToolResultState,
)
from agentscope.tool import ToolChunk

from ...runtime.tool_registry import tool_descriptor
from ...utils.io_utils import run_sync_io
from .file_io import _path_to_file_url, _resolve_file_path
from ..utils.image_freezing import freeze_local_image

logger = logging.getLogger(__name__)


async def _resolve_signed_media_url(local_path: str) -> str | None:
    """Promote a local media file to a media-server signed URL.

    URL-capable providers (DashScope/Qwen-VL, zhipu, …) then fetch the
    file themselves instead of the request inlining base64 (2 MB cap in
    ``_format_openai_video_block``).  Returns ``None`` — keeping the
    ``file://`` + base64 pipeline — when the media server is down,
    refuses the path (outside allowed_dirs, oversized), or signs a
    loopback URL that a remote endpoint could never fetch.  Anthropic
    requests are unaffected either way: ``_prefetch_anthropic_url_images``
    resolves own-server URLs straight back to the local file.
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
            "view_media: fallback delegation raised", exc_info=True,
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
        hint in host or hint in full
        for hint in _STREAMING_PLATFORM_HOST_HINTS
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
    resolved = Path(_resolve_file_path(file_path))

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

    Uses the same agent-specific model resolution as
    ``_get_active_model_info`` so that per-agent model overrides are
    respected.

    Returns the probe result (True/False) for the requested media type,
    or None if no probe was needed or the probe failed.
    """
    try:
        from ..prompt import _get_active_model_info
        from ...providers.provider_manager import ProviderManager

        model_info, _ = _get_active_model_info()
        if model_info is None or model_info.supports_multimodal is not None:
            return None

        # Resolve agent-specific active model (mirrors _get_active_model_info)
        manager = ProviderManager.get_instance()
        active = None
        try:
            from ...app.agent_context import get_current_agent_id
            from ...config.config import load_agent_config

            agent_id = get_current_agent_id()
            agent_config = load_agent_config(agent_id)
            if agent_config.active_model:
                active = agent_config.active_model
        except Exception:
            pass
        if not active:
            active = manager.get_active_model()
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
            import asyncio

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
    requires_sandbox=("file_read",),
    async_execution=True,
    tool_type="file",
    target_param="image_path",
    policy_name="ViewImage",
    default_policy="allow",
    policy_reason="Image view (global)",
    ui_description="Load an image into LLM context for visual analysis",
    ui_icon="🖼️",
    display_to_user=False,
)
async def view_image(image_path: str, prompt: str = "") -> ToolChunk:
    """Load an image file into the LLM context so the model can see it.

    Use this after desktop_screenshot or any tool that
    produces an image file path.  Also accepts an HTTP(S) URL for
    online images — the URL is passed directly to the model without
    downloading.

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
    if not _check_multimodal_support("image"):
        probe_result = await _probe_multimodal_if_needed("image")
        if probe_result is not True:
            fallback_hint = _get_multimodal_fallback_hint("image", image_path)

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
        text_msg = (
            fallback_hint
            if fallback_hint
            else f"Image loaded from URL: {image_path}"
        )
        return ToolChunk(
            is_last=True,
            state=ToolResultState.SUCCESS,
            content=[
                _media_data_block(image_path, "image"),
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
    ui_description="Load a video into LLM context for visual analysis",
    ui_icon="🎥",
    display_to_user=False,
)
async def view_video(video_path: str, prompt: str = "") -> ToolChunk:
    """Load a video file into the LLM context so the model can see it.

    Use this when the user asks about a video file or when another
    tool produces a video file path.  Also accepts an HTTP(S) URL —
    the URL is passed directly to the model without downloading.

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
    if not _check_multimodal_support("video"):
        probe_result = await _probe_multimodal_if_needed("video")
        if probe_result is not True:
            fallback_hint = _get_multimodal_fallback_hint("video", video_path)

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
    # the URL themselves.
    signed_url = await _resolve_signed_media_url(str(resolved))
    block_url = signed_url or _path_to_file_url(str(resolved))
    local_mime, _ = mimetypes.guess_type(str(resolved))

    if fallback_hint:
        described = await _maybe_describe_via_fallback(
            slot_attr="fallback_video_model",
            media_kind="video",
            signed_url=signed_url,
            prompt=prompt or _VIDEO_FALLBACK_PROMPT,
            media_block=_media_data_block(
                block_url, "video", media_type=local_mime,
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
