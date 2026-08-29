# -*- coding: utf-8 -*-
# pylint: disable=too-many-return-statements,too-many-branches
"""Grok Imagine (Aurora) image generation + editing tools.

Two tools, mirroring upstream's gpt-image2 plugin convention:

- :func:`generate_image_grok` — text-to-image via ``POST /v1/images/generations``
- :func:`edit_image_grok` — image-to-image / multi-image edit via
  ``POST /v1/images/edits``

Credentials are resolved in this priority order for both tools:

  1. The plugin's per-agent ``api_key`` config (if the user pasted one).
  2. The xAI OAuth bearer from ``~/.xai/auth.json`` via :class:`XaiAuth`.
  3. The ``XAI_API_KEY`` environment variable.

Source images for ``edit_image_grok`` accept three forms:
  - http(s) URL (passed straight to xAI)
  - ``data:image/...;base64,...`` URI
  - local filesystem path (read off disk + inline base64; works even when
    qwenpaw isn't publicly reachable, capped at 20 MB pre-encoding).
"""

import base64
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import List, Optional

import httpx
from agentscope.message import DataBlock, TextBlock, URLSource
from agentscope.tool import ToolResponse

from qwenpaw.constant import DEFAULT_MEDIA_DIR

logger = logging.getLogger(__name__)

# Cap on raw bytes for an inline-base64 source image.  Big enough for
# typical phone-camera shots (~5-10 MB) with headroom, capped before
# base64 inflation pushes the request body past xAI's accepted range
# (undocumented, but ~30 MB requests have been observed to 413 in
# the wild).  A user with a genuinely huge PSD should resize first.
_MAX_LOCAL_IMAGE_BYTES = 20 * 1024 * 1024

# Image 2.0 shipped 2026-08-07 (consumer + API). Live GET /v1/models on
# 2026-08-13 still lists all three image slugs:
#   grok-imagine-image-2.0      — new default, $0.04; optional quality=low|medium
#   grok-imagine-image-quality  — older flagship, $0.05
#   grok-imagine-image          — cheap/fast, $0.02
# Plugin config ``model`` or a per-call ``model`` arg can still pin the
# older slugs.  ``quality`` is only accepted by Image 2.0 (docs 2026-08).
DEFAULT_MODEL = "grok-imagine-image-2.0"
# xAI splits the surface across two paths: ``/generations`` for pure
# text-to-image, ``/edits`` for image-to-image and multi-image edit.
# Sending ``image`` to ``/generations`` does NOT 4xx — the server
# silently ignores the field and runs a fresh text-to-image, which is
# why earlier "i2i" outputs had no visual relation to the input.
DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_ENDPOINT_GENERATE = f"{DEFAULT_BASE_URL}/images/generations"
DEFAULT_ENDPOINT_EDIT = f"{DEFAULT_BASE_URL}/images/edits"
DEFAULT_TIMEOUT_S = 120.0

# Image 2.0 consumer/news copy (2026-08-07) says multi-ref accepts up
# to 5 inputs.  The older /images/edits docs still say 3.  We warn
# above 5 rather than hard-clipping — if the request 400s, the
# server's message is the source of truth.
DOCUMENTED_MAX_REFERENCE_IMAGES = 5

# xAI accepts the X.com canonical ratios; we expose the friendlier
# {landscape, square, portrait} triad to the LLM and map here.  The
# agent has trouble emitting exact ratios reliably (e.g. "16:9" vs
# "16x9") so giving it an enum keeps the call valid.  Image 2.0 also
# documents extra photography / banner / phone ratios — those pass
# through unchanged if the caller already sent a wire value.
_ASPECT_MAP = {
    "landscape": "16:9",
    "square": "1:1",
    "portrait": "9:16",
}
_VALID_ASPECT_RATIOS = {
    "1:1",
    "16:9",
    "9:16",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "2:1",
    "1:2",
    "19.5:9",
    "9:19.5",
    "20:9",
    "9:20",
    "auto",
}
_VALID_RESOLUTIONS = {"1k", "2k"}
_VALID_QUALITIES = {"low", "medium"}
_QUALITY_MODELS = {"grok-imagine-image-2.0"}


# ============================================================================
# Public tools
# ============================================================================


async def generate_image_grok(
    prompt: str,
    aspect_ratio: str = "landscape",
    resolution: Optional[str] = None,
    model: Optional[str] = None,
    quality: Optional[str] = None,
) -> ToolResponse:
    """Generate a new image with xAI Grok Imagine.

    Default model is Image 2.0 (``grok-imagine-image-2.0``).
    Text-to-image only. To edit an existing image, use the
    ``edit_image_grok`` tool instead — it hits a different xAI
    endpoint (``/v1/images/edits``) that actually references the source.

    Args:
        prompt (str):
            Text description of the image.  Be specific — Image 2.0
            rewards detailed prompts with composition, lighting, layout,
            and typography cues.
        aspect_ratio (str, optional):
            Friendly names "landscape" (16:9), "square" (1:1),
            "portrait" (9:16), or a wire ratio such as "3:2" / "auto".
            Defaults to "landscape".
        resolution (str, optional):
            "1k" or "2k".  Defaults to the plugin's configured resolution
            (which itself defaults to "1k").  "2k" costs more.
        model (str, optional):
            xAI image model id.  Default ``grok-imagine-image-2.0``.
            Older slugs still work: ``grok-imagine-image-quality``
            ($0.05) and ``grok-imagine-image`` ($0.02).
        quality (str, optional):
            Image 2.0 only: ``low`` or ``medium`` (API default medium).
            Ignored / rejected for older slugs.

    Returns:
        ToolResponse: Contains the generated image (URL or local path)
        and a text summary.
    """
    try:
        cfg = _get_tool_config("generate_image_grok") or {}

        mapped_ratio = _resolve_aspect_ratio(aspect_ratio)
        if mapped_ratio is None:
            return _text_error(
                f"Invalid aspect_ratio '{aspect_ratio}'. "
                f"Use landscape/square/portrait or a wire ratio such as "
                f"{', '.join(sorted(_VALID_ASPECT_RATIOS))}.",
            )
        effective_resolution = (
            (resolution or cfg.get("resolution") or "1k").strip().lower()
        )
        if effective_resolution not in _VALID_RESOLUTIONS:
            return _text_error(
                f"Invalid resolution '{effective_resolution}'. "
                f"Must be one of: {', '.join(sorted(_VALID_RESOLUTIONS))}",
            )

        model = (model or cfg.get("model") or DEFAULT_MODEL).strip()
        endpoint = (
            (cfg.get("endpoint") or "").strip() or DEFAULT_ENDPOINT_GENERATE
        )
        timeout = _coerce_timeout(cfg.get("timeout"))

        bearer, source = await _resolve_bearer(cfg)
        if not bearer:
            return _missing_creds_error()

        payload = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "aspect_ratio": mapped_ratio,
            "resolution": effective_resolution,
        }
        qerr = _apply_quality(payload, model, quality)
        if qerr:
            return _text_error(qerr)

        logger.info(
            "[grok-image] generate model=%s ratio=%s res=%s quality=%s creds=%s",
            model,
            mapped_ratio,
            effective_resolution,
            payload.get("quality") or "-",
            source,
        )

        extras = (
            f"ratio={mapped_ratio}, res={effective_resolution}, "
            f"creds={source}"
        )
        if payload.get("quality"):
            extras += f", quality={payload['quality']}"

        return await _post_and_render(
            endpoint=endpoint,
            payload=payload,
            bearer=bearer,
            timeout=timeout,
            mode_label="text-to-image",
            prompt_echo=prompt,
            extras=extras,
        )

    except httpx.TimeoutException:
        return _text_error("Image generation timed out. Please try again.")
    except Exception as e:
        logger.error("[grok-image] generate failed: %s", e, exc_info=True)
        return _text_error(f"Image generation failed: {e}")


async def edit_image_grok(
    prompt: str,
    image_url: Optional[str] = None,
    reference_image_urls: Optional[List[str]] = None,
    model: Optional[str] = None,
    quality: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    resolution: Optional[str] = None,
) -> ToolResponse:
    """Edit or compose images with xAI Grok Imagine.

    Default model is Image 2.0 (``grok-imagine-image-2.0``).
    Hits ``POST /v1/images/edits`` with one or more source images.

    Two sub-modes, picked automatically:

    - **Single-source edit**: just ``prompt`` + ``image_url``.  Grok
      transforms the supplied image while preserving relevant context
      (subject identity, layout, etc.).
    - **Multi-image edit**: ``prompt`` + ``reference_image_urls``.  Use
      for combining subjects, transferring styles, or composing scenes
      from references.  Image 2.0 news copy allows up to 5 refs.

    Source-image inputs (both ``image_url`` and ``reference_image_urls``
    entries) accept three forms:

    - http(s) URL (passed straight to xAI)
    - ``data:image/...;base64,...`` URI
    - local filesystem path (read off disk + inline base64; works even
      when qwenpaw isn't publicly reachable, capped at 20 MB pre-encoding)

    Args:
        prompt (str):
            Edit instruction.  Describe the change you want Grok to apply
            while preserving relevant context from the source image(s).
        image_url (str, optional):
            Single source image for i2i editing.  Ignored if
            ``reference_image_urls`` is also supplied (use one or the
            other, not both).
        reference_image_urls (list[str], optional):
            Multiple source images for multi-image editing.  Image 2.0
            consumer docs say 5; older edit docs still say 3.  We pass
            more through with a warning rather than clipping.
        model (str, optional):
            xAI image model id.  Default ``grok-imagine-image-2.0``.
        quality (str, optional):
            Image 2.0 only: ``low`` or ``medium``.
        aspect_ratio (str, optional):
            Override output ratio.  Defaults to first input image.
        resolution (str, optional):
            "1k" or "2k".

    Returns:
        ToolResponse: Contains the generated image (URL or local path)
        and a text summary.  Note: xAI charges per input image as well
        as per output image in edit modes.
    """
    try:
        if not image_url and not reference_image_urls:
            return _text_error(
                "edit_image_grok requires at least one source image "
                "(image_url or reference_image_urls).  For pure text-to-image, "
                "use generate_image_grok instead.",
            )

        cfg = _get_tool_config("edit_image_grok") or {}
        model = (model or cfg.get("model") or DEFAULT_MODEL).strip()
        endpoint = (
            (cfg.get("endpoint") or "").strip() or DEFAULT_ENDPOINT_EDIT
        )
        timeout = _coerce_timeout(cfg.get("timeout"))

        bearer, source = await _resolve_bearer(cfg)
        if not bearer:
            return _missing_creds_error()

        payload: dict = {
            "model": model,
            "prompt": prompt,
            "n": 1,
        }
        if aspect_ratio:
            mapped_ratio = _resolve_aspect_ratio(aspect_ratio)
            if mapped_ratio is None:
                return _text_error(
                    f"Invalid aspect_ratio '{aspect_ratio}'. "
                    f"Use landscape/square/portrait or a wire ratio such as "
                    f"{', '.join(sorted(_VALID_ASPECT_RATIOS))}.",
                )
            payload["aspect_ratio"] = mapped_ratio
        if resolution:
            effective_resolution = resolution.strip().lower()
            if effective_resolution not in _VALID_RESOLUTIONS:
                return _text_error(
                    f"Invalid resolution '{effective_resolution}'. "
                    f"Must be one of: {', '.join(sorted(_VALID_RESOLUTIONS))}",
                )
            payload["resolution"] = effective_resolution
        qerr = _apply_quality(payload, model, quality)
        if qerr:
            return _text_error(qerr)
        try:
            refs = [u for u in (reference_image_urls or []) if u]
            if refs:
                if len(refs) > DOCUMENTED_MAX_REFERENCE_IMAGES:
                    logger.warning(
                        "[grok-image] %d reference images > documented xAI "
                        "limit of %d; passing through anyway — server will "
                        "400 if your account/model rejects it.",
                        len(refs),
                        DOCUMENTED_MAX_REFERENCE_IMAGES,
                    )
                payload["image"] = [_to_image_payload(u) for u in refs]
                mode_label = f"multi-image-edit({len(refs)})"
            else:
                payload["image"] = _to_image_payload(image_url)  # type: ignore[arg-type]
                mode_label = "image-to-image"
        except _SourceImageError as e:
            return _text_error(str(e))

        logger.info(
            "[grok-image] edit model=%s mode=%s creds=%s",
            model,
            mode_label,
            source,
        )

        return await _post_and_render(
            endpoint=endpoint,
            payload=payload,
            bearer=bearer,
            timeout=timeout,
            mode_label=mode_label,
            prompt_echo=prompt,
            extras=f"creds={source}",
        )

    except httpx.TimeoutException:
        return _text_error("Image edit timed out. Please try again.")
    except Exception as e:
        logger.error("[grok-image] edit failed: %s", e, exc_info=True)
        return _text_error(f"Image edit failed: {e}")


# ============================================================================
# Shared helpers
# ============================================================================


def _resolve_aspect_ratio(raw: str) -> Optional[str]:
    """Map friendly names or accept a documented wire ratio."""
    if not raw:
        return None
    key = raw.strip()
    if key in _ASPECT_MAP:
        return _ASPECT_MAP[key]
    if key in _VALID_ASPECT_RATIOS:
        return key
    return None


def _apply_quality(payload: dict, model: str, quality: Optional[str]) -> Optional[str]:
    """Attach Image 2.0 ``quality`` or return an error string.

    Official docs (2026-08): ``quality`` is only supported on
    ``grok-imagine-image-2.0``.  Allowed values: low | medium.
    Omitted → API default medium.
    """
    if not quality:
        return None
    q = quality.strip().lower()
    if q not in _VALID_QUALITIES:
        return (
            f"Invalid quality '{quality}'. "
            f"Must be one of: {', '.join(sorted(_VALID_QUALITIES))}."
        )
    if model not in _QUALITY_MODELS:
        return (
            f"quality={q} is only supported on grok-imagine-image-2.0 "
            f"(got model={model}). Omit quality or switch model."
        )
    payload["quality"] = q
    return None


class _SourceImageError(ValueError):
    """Raised when an i2i source image can't be turned into a payload.

    Caught by ``edit_image_grok`` and surfaced as a tool-level error so
    the agent gets a readable message instead of a 500.
    """


def _to_image_payload(src: str) -> dict:
    """Normalize an i2i source — URL, data URI, or local path — into
    the ``{"url": ..., "type": "image_url"}`` shape xAI expects.

    Local paths are read off disk, base64-encoded, and wrapped in a
    ``data:`` URI; this works regardless of network reachability (the
    caller's qwenpaw doesn't need to be publicly addressable for xAI
    to fetch the source).  http(s) URLs and pre-built data URIs pass
    through unchanged.

    Raises ``_SourceImageError`` for missing files, files past the
    inline-size cap, or unrecognised inputs.
    """
    if not src or not isinstance(src, str):
        raise _SourceImageError(f"empty / non-string image source: {src!r}")

    if src.startswith(("http://", "https://", "data:")):
        return {"url": src, "type": "image_url"}

    path = Path(os.path.expanduser(src))
    if not path.exists():
        raise _SourceImageError(
            f"image source not found on disk: {path} "
            f"(provide an http(s) URL, a data: URI, or an existing local path)",
        )
    if not path.is_file():
        raise _SourceImageError(f"image source is not a file: {path}")

    size = path.stat().st_size
    if size > _MAX_LOCAL_IMAGE_BYTES:
        raise _SourceImageError(
            f"image {path} is {size/1024/1024:.1f} MB; cap is "
            f"{_MAX_LOCAL_IMAGE_BYTES/1024/1024:.0f} MB for inline upload — "
            f"resize before retrying.",
        )

    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        # Fall back to png — xAI tolerates a wrong subtype as long as the
        # bytes are a real image, and guess_type misses HEIC/AVIF on some
        # systems where mimetypes lacks those mappings.
        mime = "image/png"

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "url": f"data:{mime};base64,{encoded}",
        "type": "image_url",
    }


async def _post_and_render(
    *,
    endpoint: str,
    payload: dict,
    bearer: str,
    timeout: float,
    mode_label: str,
    prompt_echo: str,
    extras: str,
) -> ToolResponse:
    """Issue the HTTP POST + render the ToolResponse.  Shared by both tools."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {bearer}",
                "Content-Type": "application/json",
            },
            json=payload,
        )

    if resp.status_code != 200:
        return _text_error(_format_http_error(resp))

    data = resp.json()
    try:
        row = data["data"][0]
    except (KeyError, IndexError, TypeError):
        return _text_error(
            f"xAI returned unexpected response shape: {data!r}",
        )

    image_path: Optional[str] = None
    b64 = row.get("b64_json")
    url = row.get("url")
    if b64:
        image_path = _save_b64(b64)
    elif url:
        # xAI's CDN URLs (imgen.x.ai/...) are signed/short-lived and
        # chat channels (Signal, etc.) need a real local file to
        # attach — return path, not URL.
        image_path = await _download_url(url)
    if not image_path:
        return _text_error(
            "xAI response contained neither b64_json nor url",
        )

    model = payload.get("model", DEFAULT_MODEL)
    return ToolResponse(
        content=[
            DataBlock(
                source=URLSource(
                    url=f"file://{image_path}",
                    media_type=(
                        mimetypes.guess_type(str(image_path))[0]
                        or "image/jpeg"
                    ),
                ),
            ),
            TextBlock(
                type="text",
                text=(
                    f"Generated image with {model} "
                    f"(mode={mode_label}, {extras})\n"
                    f"Prompt: {prompt_echo}\n"
                    f"Saved to: {image_path}"
                ),
            ),
        ],
    )


def _text_error(msg: str) -> ToolResponse:
    return ToolResponse(
        content=[TextBlock(type="text", text=f"Error: {msg}")],
    )


def _missing_creds_error() -> ToolResponse:
    return _text_error(
        "No xAI credentials available. Run `qwenpaw xai login` "
        "or set XAI_API_KEY in your environment, or paste a key "
        "into the plugin config.",
    )


def _format_http_error(resp: httpx.Response) -> str:
    msg = f"xAI API error: HTTP {resp.status_code}"
    try:
        body = resp.json()
        if isinstance(body, dict):
            inner = body.get("error")
            if isinstance(inner, dict):
                msg += f" — {inner.get('message')}"
            elif isinstance(inner, str):
                msg += f" — {inner}"
            elif body.get("message"):
                msg += f" — {body['message']}"
    except Exception:
        snippet = resp.text[:200].strip()
        if snippet:
            msg += f" — {snippet}"
    if resp.status_code == 403:
        msg += (
            "  (403 typically means your xAI account lacks an active "
            "Premium+ or SuperGrok subscription required for image "
            "generation.)"
        )
    return msg


def _coerce_timeout(raw) -> float:
    """Per-tool timeout override; caps to the default when missing."""
    if isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    return DEFAULT_TIMEOUT_S


async def _resolve_bearer(cfg: dict) -> tuple[Optional[str], str]:
    """Return ``(bearer_token, source_label)``.

    Search order: plugin config api_key → XaiAuth OAuth file →
    XAI_API_KEY env.  First hit wins so users can deliberately override
    OAuth with a session key for ad-hoc testing.
    """
    user_key = (cfg.get("api_key") or "").strip()
    if user_key:
        return user_key, "plugin-config"

    try:
        from qwenpaw.providers.xai_auth import XaiAuth

        auth = XaiAuth()
        creds = await auth.ensure_fresh()
        return creds.access_token, "oauth"
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.debug("[grok-image] XaiAuth unavailable: %s", e)

    env_key = (os.environ.get("XAI_API_KEY") or "").strip()
    if env_key:
        return env_key, "env"
    return None, "none"


def _save_b64(b64: str) -> str:
    media_dir = DEFAULT_MEDIA_DIR / "grok_image"
    media_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time() * 1000)
    path = media_dir / f"grok_image_{timestamp}.png"
    path.write_bytes(base64.b64decode(b64))
    return str(path)


async def _download_url(url: str) -> str:
    media_dir = DEFAULT_MEDIA_DIR / "grok_image"
    media_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time() * 1000)
    ext = ".jpg"
    for candidate in (".jpeg", ".jpg", ".png", ".webp"):
        if candidate in url.lower():
            ext = candidate
            break
    path = media_dir / f"grok_image_{timestamp}{ext}"
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with path.open("wb") as f:
                async for chunk in resp.aiter_bytes():
                    f.write(chunk)
    return str(path)


def _get_tool_config(tool_name: str) -> Optional[dict]:
    try:
        from qwenpaw.app.agent_context import get_current_agent_id
        from qwenpaw.plugins.registry import PluginRegistry

        registry = PluginRegistry()
        if not registry:
            return None
        agent_id = get_current_agent_id()
        if not agent_id:
            return None
        return registry.get_tool_config(tool_name, agent_id)
    except Exception as e:
        logger.debug("[grok-image] _get_tool_config(%s): %s", tool_name, e)
        return None
