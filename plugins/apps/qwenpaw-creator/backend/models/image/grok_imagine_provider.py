# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""xAI Grok Imagine image provider.

Endpoint:  POST {base}[/v1]/images/generations
           POST {base}[/v1]/images/edits
Protocol:  https://docs.x.ai/developers/model-capabilities/images/generation

Grok Imagine edits use JSON, not multipart form-data. Local/generated
references are encoded as data URLs so Creator does not need a public media
bucket for image editing.
"""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx

from models import config as model_config
from models.media_transport import (
    read_reference_media,
    validate_reference_image_bytes,
)
from utils.exceptions import ModelError
from utils.logger import setup_logger
from utils.paths import media_url_for, unique_task_work_path
from services.runtime_files.atomic_store import atomic_replace_bytes
from models.image.base import (
    BaseImageModel,
    _configured_int,
    _configured_value,
    download_remote_image,
)


logger = setup_logger("model.image.grok")

GROK_IMAGINE_PROTOCOL = "Grok Imagine / xAI"
DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL_NAME = "grok-imagine-image-2.0"
DEFAULT_RESOLUTION = "1k"
DEFAULT_QUALITY = "medium"
MAX_REFERENCE_IMAGES = 3


def is_grok_imagine_protocol(protocol: str) -> bool:
    folded = protocol.strip().casefold()
    return "grok" in folded and ("imagine" in folded or "xai" in folded)


def is_grok_imagine_image_model(model_name: str) -> bool:
    return model_name.strip().casefold().startswith("grok-imagine-image")


def _xai_url(base_url: str, resource: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/{resource}"
    return f"{base}/v1/{resource}"


def _mime_type_for_reference(filename: str, content: bytes) -> str:
    media_type = mimetypes.guess_type(filename or "")[0]
    if media_type:
        return media_type
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _extension_for_mime_type(mime_type: str) -> str:
    if mime_type == "image/jpeg":
        return ".jpg"
    if mime_type == "image/webp":
        return ".webp"
    if mime_type == "image/gif":
        return ".gif"
    return ".png"


class GrokImagineImageModel(BaseImageModel):
    """xAI JSON image generation/editing API."""

    backend_name = "grok-imagine"
    supported_modes = frozenset({"generate", "edit"})

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str,
        timeout: int,
        concurrency: int = 1,
        resolution: str = DEFAULT_RESOLUTION,
        quality: str = DEFAULT_QUALITY,
    ) -> None:
        super().__init__(model_name, api_key, timeout, concurrency)
        self.base_url = base_url
        self.resolution = resolution.strip() or DEFAULT_RESOLUTION
        self.quality = quality.strip() or DEFAULT_QUALITY

    @classmethod
    def from_config(cls) -> "GrokImagineImageModel":
        return cls(
            model_name=_configured_value(
                "model",
                "XAI_IMAGE_MODEL_NAME",
                os.environ.get(
                    "XAI_IMAGE_MODEL_NAME",
                    os.environ.get("IMAGE_MODEL_NAME", DEFAULT_MODEL_NAME),
                ),
            ),
            api_key=_configured_value(
                "api_key",
                "XAI_IMAGE_API_KEY",
                os.environ.get(
                    "XAI_IMAGE_API_KEY",
                    os.environ.get(
                        "XAI_API_KEY",
                        os.environ.get("IMAGE_API_KEY", ""),
                    ),
                ),
            ),
            base_url=_configured_value(
                ("base_url", "endpoint"),
                "XAI_IMAGE_BASE_URL",
                os.environ.get(
                    "XAI_IMAGE_BASE_URL",
                    os.environ.get("IMAGE_BASE_URL", DEFAULT_BASE_URL),
                ),
            ),
            timeout=_configured_int(
                "timeout",
                "XAI_IMAGE_TIMEOUT",
                int(
                    os.environ.get(
                        "XAI_IMAGE_TIMEOUT",
                        os.environ.get("IMAGE_TIMEOUT", "240"),
                    )
                    or 240,
                ),
            ),
            concurrency=_configured_int(
                "concurrency",
                "XAI_IMAGE_CONCURRENCY",
                int(
                    os.environ.get(
                        "XAI_IMAGE_CONCURRENCY",
                        os.environ.get("IMAGE_CONCURRENCY", "0"),
                    )
                    or 0,
                )
                or model_config.get_media_parallelism(),
            ),
            resolution=_configured_value(
                "resolution",
                "XAI_IMAGE_RESOLUTION",
                os.environ.get("XAI_IMAGE_RESOLUTION", DEFAULT_RESOLUTION),
            ),
            quality=_configured_value(
                "quality",
                "XAI_IMAGE_QUALITY",
                os.environ.get("XAI_IMAGE_QUALITY", DEFAULT_QUALITY),
            ),
        )

    @property
    def generation_url(self) -> str:
        return _xai_url(self.base_url, "images/generations")

    @property
    def edit_url(self) -> str:
        return _xai_url(self.base_url, "images/edits")

    async def _image_input(self, raw_url: str) -> dict[str, str]:
        url = raw_url.strip()
        if url.startswith(("http://", "https://", "data:")):
            return {"type": "image_url", "url": url}
        content, filename = await read_reference_media(url)
        try:
            validate_reference_image_bytes(content)
        except ValueError as exc:
            raise ModelError(
                f"Grok Imagine image reference cannot be decoded: {filename}",
                model_name=self.model_name,
            ) from exc
        media_type = _mime_type_for_reference(filename, content)
        encoded = base64.b64encode(content).decode("ascii")
        return {
            "type": "image_url",
            "url": f"data:{media_type};base64,{encoded}",
        }

    async def _request(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        aspect_ratio: str,
        clean_reference_urls: list[str],
        mode: str = "generate",
    ) -> httpx.Response:
        del mode
        body = {
            "model": self.model_name,
            "prompt": prompt,
            "n": 1,
            "aspect_ratio": aspect_ratio or "auto",
            "resolution": self.resolution,
            "quality": self.quality,
            "response_format": "b64_json",
        }
        url = self.generation_url
        if clean_reference_urls:
            unique_refs = [
                item
                for item in dict.fromkeys(
                    raw.strip() for raw in clean_reference_urls
                )
                if item
            ]
            if len(unique_refs) > MAX_REFERENCE_IMAGES:
                raise ModelError(
                    f"Grok Imagine image edit accepts at most {MAX_REFERENCE_IMAGES} reference images, got {len(unique_refs)}",
                    model_name=self.model_name,
                )
            image_inputs = [
                await self._image_input(ref) for ref in unique_refs
            ]
            if len(image_inputs) == 1:
                body["image"] = image_inputs[0]
            else:
                body["images"] = image_inputs
            url = self.edit_url
        return await client.post(
            url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json=body,
        )

    def _persist_base64_image(self, encoded: str, mime_type: str) -> str:
        img_bytes = base64.b64decode(encoded)
        if len(img_bytes) < image_base_min_bytes():
            raise ModelError(
                f"Image generation returned an unexpectedly small image ({len(img_bytes)} bytes)",
                model_name=self.model_name,
            )
        suffix = _extension_for_mime_type(mime_type)
        image_path = unique_task_work_path("images", suffix, prefix="img_")
        atomic_replace_bytes(image_path, img_bytes)
        result_url = media_url_for(image_path)
        logger.info(
            "Image saved (grok base64) | path=%s, size=%s bytes",
            image_path,
            len(img_bytes),
        )
        return result_url

    async def _decode(self, data: dict | list) -> str:
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("data", [])
        else:
            raise ModelError(
                f"Unexpected image response type: {type(data).__name__}",
                model_name=self.model_name,
            )
        if not items:
            raise ModelError(
                f"Empty data in response: {data}",
                model_name=self.model_name,
            )
        item = items[0]
        if not isinstance(item, dict):
            raise ModelError(
                f"Unexpected image response item: {item}",
                model_name=self.model_name,
            )
        if item.get("b64_json"):
            return await asyncio.to_thread(
                self._persist_base64_image,
                str(item["b64_json"]),
                str(item.get("mime_type") or "image/png"),
            )
        if item.get("url"):
            return await download_remote_image(
                str(item["url"]),
                self.model_name,
            )
        raise ModelError(
            f"No b64_json or url in response item: {item}",
            model_name=self.model_name,
        )


def image_base_min_bytes() -> int:
    # Keep this indirection local so tests can monkeypatch the module-level
    # constant in models.image.base if needed.
    from models.image.base import MIN_IMAGE_BYTES

    return MIN_IMAGE_BYTES


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL_NAME",
    "GROK_IMAGINE_PROTOCOL",
    "GrokImagineImageModel",
    "is_grok_imagine_image_model",
    "is_grok_imagine_protocol",
]
