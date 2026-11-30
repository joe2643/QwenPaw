# -*- coding: utf-8 -*-
# pylint: disable=too-many-return-statements,too-many-branches
"""Grok Imagine video generation tool.

Wraps xAI's video-generation surface (``POST /v1/videos/generations`` to
submit, ``GET /v1/videos/{request_id}`` to poll).  Generation is async
on the xAI side, but this tool blocks until the video is ready (or the
poll timeout fires) so the agent gets back a final URL/path in a single
call.

Modes (live docs 2026-07+ / release notes July 2026):

* **text-to-video** — prompt only
* **image-to-video** — ``image_url`` as first frame (``image.url``)
* **reference-to-video** — one or more ``reference_image_urls`` (and
  optional ``voice_id``) guiding style/subjects without locking frame 0

Model routing (updated for ``grok-imagine-video-1.5`` full modalities):

* Default for **all** modes → ``grok-imagine-video-1.5``
  (T2V + I2V + reference-to-video; native 1080p for T2V/I2V)
* Optional override → ``grok-imagine-video`` (cheaper legacy tier;
  no 1080p / no reference-to-video)

``image_url`` / each reference path accepts:

* ``https://...`` URL (passed through)
* ``data:image/...;base64,...`` URI (passed through)
* local filesystem path (read off disk + inline base64)

Plain ``http://`` is rejected: xAI cannot fetch non-TLS image URLs.

Credential resolution: plugin config → xAI OAuth (~/.xai/auth.json) →
``XAI_API_KEY`` env var.

NOTE: do not add ``from __future__ import annotations`` here — agentscope
builds tool input schemas via ``pydantic.create_model`` in its own module
namespace, where stringified names like ``Optional`` are unresolvable.
"""

import asyncio
import base64
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import List, Optional, Sequence, Union

import httpx
from agentscope.message import DataBlock, TextBlock, URLSource
from agentscope.tool import ToolResponse

from qwenpaw.constant import DEFAULT_MEDIA_DIR

logger = logging.getLogger(__name__)

# Primary default after July 2026 API update: 1.5 owns T2V + I2V + ref2v.
DEFAULT_MODEL = "grok-imagine-video-1.5"
# Cheaper / legacy tier (still useful as explicit override).
LEGACY_T2V_MODEL = "grok-imagine-video"
DEFAULT_T2V_MODEL = DEFAULT_MODEL
DEFAULT_I2V_MODEL = DEFAULT_MODEL
DEFAULT_BASE = "https://api.x.ai/v1"
DEFAULT_DURATION_S = 5
DEFAULT_POLL_INTERVAL_S = 5.0
# Empirical: xAI video jobs routinely take 4–8 minutes end-to-end.
DEFAULT_POLL_TIMEOUT_S = 600.0
DEFAULT_HTTP_TIMEOUT_S = 60.0
_MAX_LOCAL_IMAGE_BYTES = 20 * 1024 * 1024
# Docs: multi-reference edit / ref2v typically up to 3 images.
DOCUMENTED_MAX_REFERENCE_IMAGES = 3

_VALID_ASPECT = {"16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"}
_VALID_RESOLUTION = {"480p", "540p", "720p", "1080p"}

# 1080p: T2V + I2V on 1.5 only. Reference-to-video is capped at 720p.
_MODELS_ALLOWING_1080P = {
    "grok-imagine-video-1.5",
    "grok-imagine-video-1.5-preview",
    "grok-imagine-video-1.5-2026-05-30",
}


class _SourceImageError(ValueError):
    """Raised when an image source cannot be normalized."""


def _normalize_image_url(src: str) -> str:
    """Normalize an image source into a URL xAI can consume."""
    if not src or not isinstance(src, str):
        raise _SourceImageError(f"empty / non-string image source: {src!r}")

    src = src.strip()
    if src.startswith("https://") or src.startswith("data:"):
        return src
    if src.startswith("http://"):
        raise _SourceImageError(
            "plain http:// image URLs are not supported by xAI video "
            "(use https://, a data: URI, or a local file path)",
        )

    path = Path(os.path.expanduser(src))
    if not path.exists():
        raise _SourceImageError(
            f"image source not found on disk: {path} "
            f"(provide an https URL, a data: URI, or an existing local path)",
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
    if size <= 0:
        raise _SourceImageError(f"image source is empty: {path}")

    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        suffix = path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(suffix, "image/jpeg")

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    logger.info(
        "[grok-video] inlined local image path=%s mime=%s bytes=%d",
        path,
        mime,
        size,
    )
    return f"data:{mime};base64,{encoded}"


def _coerce_str_list(
    value: Optional[Union[str, Sequence[str]]],
) -> List[str]:
    """Accept list[str], a single str, or a comma-separated str."""
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        # JSON-ish array the model sometimes emits as a string
        if s.startswith("[") and s.endswith("]"):
            import json

            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass
        if "," in s and not s.startswith("http") and not s.startswith("data:"):
            return [p.strip() for p in s.split(",") if p.strip()]
        return [s]
    out: List[str] = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def _resolve_model(cfg_model: Optional[str]) -> str:
    explicit = (cfg_model or "").strip()
    if not explicit:
        return DEFAULT_MODEL
    # Historical preview / dated aliases → GA id
    if explicit in (
        "grok-imagine-video-1.5-preview",
        "grok-imagine-video-1.5-2026-05-30",
    ):
        return "grok-imagine-video-1.5"
    return explicit


async def generate_video_grok(
    prompt: str,
    duration: Optional[int] = None,
    aspect_ratio: str = "16:9",
    resolution: str = "720p",
    image_url: Optional[str] = None,
    reference_image_urls: Optional[Union[str, List[str]]] = None,
    voice_id: Optional[str] = None,
) -> ToolResponse:
    """Generate a short video with xAI Grok Imagine (video-1.5 by default).

    Modes:

    * **text-to-video** — prompt only (default model: grok-imagine-video-1.5,
      supports native 1080p).
    * **image-to-video** — pass ``image_url`` as the first frame.
    * **reference-to-video** — pass one or more ``reference_image_urls``
      (and optional ``voice_id``). Caps resolution at 720p per xAI docs.

    Args:
        prompt (str):
            What the video should show.  Describe action, subject,
            camera movement, and style.  For reference-to-video you may
            tag images as ``<IMAGE_1>`` / ``<IMAGE_2>`` … in the prompt.
        duration (int, optional):
            Clip length in seconds (1-15).  Falls back to the plugin's
            configured default (5s) if omitted.
        aspect_ratio (str, optional):
            One of "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3".
            Defaults to "16:9".
        resolution (str, optional):
            One of "480p", "540p", "720p", "1080p".  Defaults to "720p".
            ``1080p`` requires grok-imagine-video-1.5 and is only valid
            for text-to-video / image-to-video (not reference-to-video).
        image_url (str, optional):
            First-frame image for image-to-video.  HTTPS URL, data URI,
            or local path.  Mutually exclusive with
            ``reference_image_urls``.
        reference_image_urls (str | list[str], optional):
            One or more reference images for reference-to-video (up to
            3 recommended).  Same URL / data URI / path forms as
            ``image_url``.  Can be a list or a comma-separated string.
        voice_id (str, optional):
            Optional preset TTS voice for reference-to-video audio
            (e.g. ``eve``).  Only used with reference-to-video; ignored
            otherwise.  Availability may be region-limited by xAI.

    Returns:
        ToolResponse with a local video path and a short text summary.
        Errors are text-only ToolResponses — the tool never raises.
    """
    try:
        cfg = _get_tool_config() or {}

        if aspect_ratio not in _VALID_ASPECT:
            return _text_error(
                f"Invalid aspect_ratio '{aspect_ratio}'. "
                f"Must be one of: {', '.join(sorted(_VALID_ASPECT))}",
            )
        if resolution not in _VALID_RESOLUTION:
            return _text_error(
                f"Invalid resolution '{resolution}'. "
                f"Must be one of: {', '.join(sorted(_VALID_RESOLUTION))}",
            )

        effective_duration = duration
        if effective_duration is None:
            cfg_dur = cfg.get("default_duration")
            effective_duration = (
                int(cfg_dur)
                if isinstance(cfg_dur, (int, float)) and cfg_dur > 0
                else DEFAULT_DURATION_S
            )
        if not (1 <= effective_duration <= 15):
            return _text_error(
                f"duration must be 1-15 seconds (got {effective_duration})",
            )

        raw_image = str(image_url).strip() if image_url else ""
        ref_list = _coerce_str_list(reference_image_urls)
        voice = (voice_id or "").strip() or None

        if raw_image and ref_list:
            return _text_error(
                "Pass either image_url (image-to-video first frame) OR "
                "reference_image_urls (reference-to-video), not both.",
            )
        if voice and not ref_list and not raw_image:
            # voice alone is valid on ref2v with reference_audios only —
            # treat as reference-to-video without images.
            pass

        mode: str
        resolved_image_url: Optional[str] = None
        resolved_refs: List[str] = []

        if ref_list or (voice and not raw_image):
            mode = "reference-to-video"
            if len(ref_list) > DOCUMENTED_MAX_REFERENCE_IMAGES:
                logger.warning(
                    "[grok-video] %d reference images > documented max %d; "
                    "sending anyway (server is source of truth)",
                    len(ref_list),
                    DOCUMENTED_MAX_REFERENCE_IMAGES,
                )
            try:
                resolved_refs = [_normalize_image_url(u) for u in ref_list]
            except _SourceImageError as e:
                return _text_error(str(e))
        elif raw_image:
            mode = "image-to-video"
            try:
                resolved_image_url = _normalize_image_url(raw_image)
            except _SourceImageError as e:
                return _text_error(str(e))
        else:
            mode = "text-to-video"

        model = _resolve_model(cfg.get("model"))

        if (
            mode == "reference-to-video"
            and model not in _MODELS_ALLOWING_1080P
        ):
            # ref2v is a 1.5 feature; fail fast if user forced legacy model.
            return _text_error(
                "reference-to-video requires grok-imagine-video-1.5 "
                f"(got model={model}). Clear the plugin model override "
                "or set it to grok-imagine-video-1.5.",
            )

        if resolution == "1080p":
            if model not in _MODELS_ALLOWING_1080P:
                return _text_error(
                    "1080p is only supported on grok-imagine-video-1.5 "
                    "(text-to-video and image-to-video). Use 720p or switch "
                    "model to grok-imagine-video-1.5.",
                )
            if mode == "reference-to-video":
                return _text_error(
                    "1080p is not supported for reference-to-video "
                    "(xAI caps ref2v at 720p). Use 720p or lower.",
                )

        base_url = (cfg.get("base_url") or DEFAULT_BASE).strip().rstrip("/")
        poll_timeout = float(
            cfg.get("poll_timeout") or DEFAULT_POLL_TIMEOUT_S,
        )

        bearer, source = await _resolve_bearer(cfg)
        if not bearer:
            return _text_error(
                "No xAI credentials available. Run `qwenpaw xai login` "
                "or set XAI_API_KEY in your environment, or paste a key "
                "into the plugin config.",
            )

        logger.info(
            "[grok-video] model=%s mode=%s ratio=%s res=%s dur=%ds "
            "refs=%d voice=%s creds=%s",
            model,
            mode,
            aspect_ratio,
            resolution,
            effective_duration,
            len(resolved_refs),
            voice or "-",
            source,
        )

        payload: dict = {
            "model": model,
            "prompt": prompt,
            "duration": effective_duration,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
        }
        if mode == "image-to-video":
            # Docs + live probe: i2v uses image.url object, not top-level
            # image_url (top-level is treated as t2v).
            payload["image"] = {"url": resolved_image_url}
        elif mode == "reference-to-video":
            if resolved_refs:
                payload["reference_images"] = [
                    {"url": u} for u in resolved_refs
                ]
            if voice:
                payload["reference_audios"] = [{"voice_id": voice}]
            if not resolved_refs and not voice:
                return _text_error(
                    "reference-to-video needs reference_image_urls "
                    "and/or voice_id.",
                )

        async with httpx.AsyncClient(timeout=DEFAULT_HTTP_TIMEOUT_S) as client:
            submit_resp = await client.post(
                f"{base_url}/videos/generations",
                headers={
                    "Authorization": f"Bearer {bearer}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if submit_resp.status_code != 200:
                return _text_error(_format_http_error(submit_resp))
            submit_body = submit_resp.json()
            request_id = submit_body.get("request_id") or submit_body.get(
                "id",
            )
            if not request_id:
                return _text_error(
                    f"xAI accepted the job but returned no request_id: "
                    f"{submit_body!r}",
                )

            video_url = await _poll_for_video(
                client=client,
                base_url=base_url,
                bearer=bearer,
                request_id=request_id,
                timeout_s=poll_timeout,
            )

        if not video_url:
            return _text_error(
                f"Video job {request_id} did not finish within "
                f"{poll_timeout:.0f}s.",
            )

        local_path = await _download_video(video_url)

        return ToolResponse(
            content=[
                DataBlock(
                    source=URLSource(
                        url=f"file://{local_path}",
                        media_type=(
                            mimetypes.guess_type(str(local_path))[0]
                            or "video/mp4"
                        ),
                    ),
                ),
                TextBlock(
                    type="text",
                    text=(
                        f"Generated video with {model} "
                        f"(mode={mode}, ratio={aspect_ratio}, "
                        f"res={resolution}, dur={effective_duration}s, "
                        f"creds={source})\n"
                        f"Prompt: {prompt}\n"
                        f"Saved to: {local_path}"
                    ),
                ),
            ],
        )

    except httpx.TimeoutException:
        return _text_error("Video request timed out at the HTTP layer.")
    except Exception as e:
        logger.error("[grok-video] failed: %s", e, exc_info=True)
        return _text_error(f"Video generation failed: {e}")


async def _poll_for_video(
    *,
    client: httpx.AsyncClient,
    base_url: str,
    bearer: str,
    request_id: str,
    timeout_s: float,
    interval_s: float = DEFAULT_POLL_INTERVAL_S,
) -> Optional[str]:
    """Poll the xAI job-status endpoint until the video URL appears."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        await asyncio.sleep(interval_s)
        resp = await client.get(
            f"{base_url}/videos/{request_id}",
            headers={"Authorization": f"Bearer {bearer}"},
        )
        # 200 = ready-ish body; 202 = still pending (normal for async jobs).
        if resp.status_code not in (200, 202):
            logger.warning(
                "[grok-video] poll HTTP %s for %s: %s",
                resp.status_code,
                request_id,
                resp.text[:200],
            )
            continue
        try:
            body = resp.json()
        except Exception:
            continue
        status = (body.get("status") or body.get("state") or "").lower()
        data = body.get("data")
        if isinstance(data, list) and data:
            row = data[0]
            if isinstance(row, dict) and row.get("url"):
                return row["url"]
        if body.get("video", {}).get("url"):
            return body["video"]["url"]
        if body.get("url"):
            return body["url"]
        if status in (
            "pending",
            "processing",
            "queued",
            "running",
            "in_progress",
        ):
            continue
        if status in ("completed", "succeeded", "done", "success"):
            raise RuntimeError(
                f"Job {request_id} completed but no video URL in: {body!r}",
            )
        if status in ("failed", "error", "cancelled", "expired"):
            raise RuntimeError(
                f"xAI job {request_id} terminated with status={status}: "
                f"{body.get('error') or body}",
            )
    return None


async def _download_video(url: str) -> str:
    media_dir = DEFAULT_MEDIA_DIR / "grok_video"
    media_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time() * 1000)
    ext = ".mp4"
    for candidate in (".mp4", ".mov", ".webm"):
        if candidate in url.lower():
            ext = candidate
            break
    path = media_dir / f"grok_video_{timestamp}{ext}"
    async with httpx.AsyncClient(timeout=300.0) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with path.open("wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=64 * 1024):
                    f.write(chunk)
    return str(path)


def _text_error(msg: str) -> ToolResponse:
    return ToolResponse(
        content=[TextBlock(type="text", text=f"Error: {msg}")],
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
            "Premium+ or SuperGrok subscription required for video "
            "generation.)"
        )
    if resp.status_code == 429:
        msg += (
            "  (rate limited — xAI video tiers are tight; wait a few "
            "seconds and retry, or lower concurrent submits.)"
        )
    return msg


async def _resolve_bearer(cfg: dict) -> tuple[Optional[str], str]:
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
        logger.debug("[grok-video] XaiAuth unavailable: %s", e)
    env_key = (os.environ.get("XAI_API_KEY") or "").strip()
    if env_key:
        return env_key, "env"
    return None, "none"


def _get_tool_config() -> Optional[dict]:
    try:
        from qwenpaw.app.agent_context import get_current_agent_id
        from qwenpaw.plugins.registry import PluginRegistry

        registry = PluginRegistry()
        if not registry:
            return None
        agent_id = get_current_agent_id()
        if not agent_id:
            return None
        return registry.get_tool_config("generate_video_grok", agent_id)
    except Exception as e:
        logger.debug("[grok-video] _get_tool_config: %s", e)
        return None
