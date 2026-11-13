# -*- coding: utf-8 -*-
# flake8: noqa: E501
# pylint: disable=protected-access,too-many-return-statements
"""Image generation providers.

Public API:

    get_image_model() -> BaseImageModel
    generate_image(prompt, aspect_ratio, reference_image_urls) -> str

The provider is selected by ``IMAGE_MODEL`` (DASHSCOPE / OPENAI / ..., see
config.py). Each provider reads its own configuration via its ``from_config()``
classmethod, so adding a new backend means writing one subclass and
registering it in ``_PROVIDERS`` below.
"""

import os
from urllib.parse import urlsplit

from models.image.base import BaseImageModel
from models.image.openai_provider import OpenAIImageModel
from models.image.dashscope_provider import DashScopeImageModel
from models.image.gemini_provider import GeminiImageModel
from models.image.ark_provider import ArkImageModel
from models.image.bfl_provider import BFLImageModel
from models.image.ideogram_provider import IdeogramImageModel
from models.image.minimax_provider import MiniMaxImageModel

# Local fork providers: Codex OAuth gpt-image-2 and xAI Grok Imagine.
from models.image.codex_image2_provider import (
    CODEX_IMAGE2_PROTOCOL,
    CodexImage2Model,
    is_codex_image2_protocol,
)
from models.image.grok_imagine_provider import (
    GROK_IMAGINE_PROTOCOL,
    GrokImagineImageModel,
    is_grok_imagine_image_model,
    is_grok_imagine_protocol,
)
from models import config as model_config
from utils.logger import setup_logger

logger = setup_logger("models.image")

__all__ = [
    "BaseImageModel",
    "CODEX_IMAGE2_PROTOCOL",
    "CodexImage2Model",
    "GROK_IMAGINE_PROTOCOL",
    "GrokImagineImageModel",
    "OpenAIImageModel",
    "DashScopeImageModel",
    "GeminiImageModel",
    "ArkImageModel",
    "BFLImageModel",
    "IdeogramImageModel",
    "MiniMaxImageModel",
    "get_image_backend",
    "get_image_model",
    "image_backend_for_protocol",
    "generate_image",
    "poll_image_translate_task",
]


_PROVIDERS: dict[str, type[BaseImageModel]] = {
    "OPENAI": OpenAIImageModel,
    "DASHSCOPE": DashScopeImageModel,
    "GEMINI": GeminiImageModel,
    "ARK": ArkImageModel,
    "BFL": BFLImageModel,
    "IDEOGRAM": IdeogramImageModel,
    "MINIMAX": MiniMaxImageModel,
    "CODEX_IMAGE2": CodexImage2Model,
    "GROK_IMAGINE": GrokImagineImageModel,
}

_DASHSCOPE_IMAGE_MODEL_PREFIXES = (
    "qwen-image",
    "wan2.",
    "wanx",
    "z-image",
)


def _normalized_backend(value: str) -> str:
    normalized = value.strip().upper().replace("-", "_")
    if normalized in {"CODEX", "CODEX_IMAGE", "CODEX_IMAGE_2"}:
        return "CODEX_IMAGE2"
    if normalized in {"GROK", "XAI", "XAI_GROK", "GROK_IMAGINE"}:
        return "GROK_IMAGINE"
    return normalized


def _is_maas_endpoint(base_url: str) -> bool:
    """True when *base_url*'s host is maas.aliyuncs.com or a subdomain.

    Delegates to ``model_config.is_maas_endpoint``: the media transport
    classifies the same host to pick an upload route, and two private copies
    of the match are how a backend and its transport start disagreeing.
    """
    return model_config.is_maas_endpoint(base_url)


def _is_dashscope_image_model(model_name: str) -> bool:
    return model_name.casefold().startswith(_DASHSCOPE_IMAGE_MODEL_PREFIXES)


def _looks_like_dashscope_image_config(
    *,
    protocol: str,
    model_name: str,
    base_url: str,
) -> bool:
    protocol_lower = protocol.casefold()
    base_lower = base_url.casefold()
    return (
        "dashscope" in protocol_lower
        or "百炼" in protocol
        or "token plan" in protocol_lower
        or "tokenplan" in protocol_lower
        or _is_dashscope_image_model(model_name)
        or "multimodal-generation" in base_lower
        or "dashscope" in base_lower
        or _is_maas_endpoint(base_url)
    )


def _detect_backend_from_names(model_name: str, base_url: str) -> str | None:
    """Model-name / host based backend detection shared by the persisted
    config and env fallbacks. Returns ``None`` when nothing matches."""

    if is_grok_imagine_image_model(model_name):
        return "GROK_IMAGINE"
    if model_name.startswith("gemini") or "generativelanguage" in base_url:
        return "GEMINI"
    if "seedream" in model_name or "volces.com" in base_url:
        return "ARK"
    if model_name.startswith("flux") or "bfl.ai" in base_url:
        return "BFL"
    if model_name.startswith("ideogram") or "ideogram.ai" in base_url:
        return "IDEOGRAM"
    if model_name.startswith("image-01") or "minimax" in base_url:
        return "MINIMAX"
    if (
        _is_dashscope_image_model(model_name)
        or "multimodal-generation" in base_url
        or "dashscope" in base_url
        or _is_maas_endpoint(base_url)
    ):
        return "DASHSCOPE"
    return None


def get_image_backend() -> str:
    """Return the active image provider switch (DASHSCOPE / OPENAI / GEMINI /
    ARK / BFL / IDEOGRAM).
    Priority: request-scoped Tool Config > env var > persisted model_config.json > default.

    The persisted-config fallback matters for background workers (specialist
    supervisor, continuations) that run outside any HTTP request and therefore
    have no request-scoped Tool Config bound — without it they would silently
    default to OPENAI even when the user saved a DashScope endpoint.
    """
    tool_cfg = model_config.get_request_tool_config(
        model_config.CREATOR_IMAGE_CONFIG_TOOL,
    )
    backend = tool_cfg.get("_image_backend")
    if backend:
        logger.info("Image backend from tool_cfg: %s", backend)
        return _normalized_backend(backend)
    tool_protocol = str(tool_cfg.get("protocol") or "")
    if is_codex_image2_protocol(tool_protocol):
        return "CODEX_IMAGE2"
    if is_grok_imagine_protocol(tool_protocol):
        return "GROK_IMAGINE"
    configured = os.environ.get("IMAGE_MODEL", "").strip().upper()
    if configured:
        logger.info("Image backend from env IMAGE_MODEL: %s", configured)
        return _normalized_backend(configured)
    # Request-scoped model/endpoint hints: a Tool Config bound without the
    # derived ``_image_backend`` must still pick the DashScope HTTP surface
    # for Qwen/Wan image models (e.g. a Token Plan compatible-mode URL).
    tool_model_name = str(
        tool_cfg.get("model") or tool_cfg.get("model_name") or "",
    )
    tool_base_url = str(
        tool_cfg.get("base_url") or tool_cfg.get("endpoint") or "",
    )
    if is_grok_imagine_image_model(tool_model_name):
        return "GROK_IMAGINE"
    if (tool_protocol or tool_model_name or tool_base_url) and (
        _looks_like_dashscope_image_config(
            protocol=tool_protocol,
            model_name=tool_model_name,
            base_url=tool_base_url,
        )
    ):
        return "DASHSCOPE"
    # Persisted UI config: mirror request_tool_configs()'s protocol→backend rule
    # so background workers select the same provider an in-request call would.
    user_cfg = model_config._get_user_config().get("image", {})
    if isinstance(user_cfg, dict):
        configured_host = ""
        configured_url = str(user_cfg.get("base_url") or "")
        if configured_url:
            configured_host = urlsplit(configured_url).hostname or ""
        logger.info(
            "Image backend persisted config: enabled=%s protocol=%s "
            "model=%s host=%s",
            bool(user_cfg.get("enabled")),
            user_cfg.get("protocol") or "",
            user_cfg.get("model_name") or "",
            configured_host,
        )
    if isinstance(user_cfg, dict) and user_cfg.get("enabled"):
        protocol = str(user_cfg.get("protocol") or "")
        protocol_backend = image_backend_for_protocol(protocol)
        if protocol_backend is not None:
            logger.info(
                "Image backend from protocol %s: %s",
                protocol,
                protocol_backend,
            )
            return protocol_backend
        model_name = str(user_cfg.get("model_name") or "").casefold()
        base_url = str(user_cfg.get("base_url") or "").casefold()
        detected = _detect_backend_from_names(model_name, base_url)
        if detected is not None:
            logger.info(
                "Image backend from model_name/base_url: %s",
                detected,
            )
            return detected
    model_name = os.environ.get("IMAGE_MODEL_NAME", "").casefold()
    base_url = os.environ.get("IMAGE_BASE_URL", "").casefold()
    if is_grok_imagine_image_model(model_name):
        return "GROK_IMAGINE"
    if os.environ.get("XAI_IMAGE_API_KEY") or os.environ.get("XAI_API_KEY"):
        if "x.ai" in base_url or is_grok_imagine_image_model(
            os.environ.get("XAI_IMAGE_MODEL_NAME", ""),
        ):
            return "GROK_IMAGINE"
    if os.environ.get("DASHSCOPE_IMAGE_API_KEY"):
        logger.info("Image backend from env fallback: DASHSCOPE")
        return "DASHSCOPE"
    detected = _detect_backend_from_names(model_name, base_url)
    if detected is not None:
        logger.info("Image backend from env fallback: %s", detected)
        return detected
    logger.info("Image backend default: OPENAI")
    return "OPENAI"


def image_backend_for_protocol(protocol: str) -> str | None:
    """Map a persisted protocol label onto a provider switch.

    Single source of truth: the request-scoped value written by
    ``api.model_routes.request_tool_configs`` and the persisted-config
    fallback above both call here, so a provider cannot be wired into
    one caller and missed in the other. Casefolded internally, so a
    caller may pass the label exactly as the UI stores it.
    """

    p = protocol.casefold()
    # Local fork providers are matched first: their labels are specific
    # and must not fall through to a generic vendor match below.
    if is_codex_image2_protocol(p):
        return "CODEX_IMAGE2"
    if is_grok_imagine_protocol(p):
        return "GROK_IMAGINE"
    if "dashscope" in p or "百炼" in p:
        return "DASHSCOPE"
    if model_config.is_token_plan_protocol(p):
        return "DASHSCOPE"
    if "gemini" in p:
        return "GEMINI"
    if "volcano" in p or "火山" in p or "ark" in p:
        return "ARK"
    if "flux" in p or "black forest" in p or "bfl" in p:
        return "BFL"
    if "ideogram" in p:
        return "IDEOGRAM"
    if "minimax" in p or "海螺" in p:
        return "MINIMAX"
    if "openai" in p:
        return "OPENAI"
    return None


def get_image_model() -> BaseImageModel:
    """Return the image model provider selected by the current configuration."""
    provider_cls = _PROVIDERS.get(get_image_backend(), OpenAIImageModel)
    return provider_cls.from_config()


async def poll_image_translate_task(task_id: str) -> dict:
    """Poll one already-submitted (billed) translation task.

    Exposed for restart recovery: the provider task id lives in the paying
    Task's durable ledger, so recovery can resume the wait instead of
    discarding a paid result.
    """

    model = get_image_model()
    poll = getattr(model, "poll_translate_task", None)
    if poll is None:
        raise NotImplementedError(
            f"{type(model).__name__} does not support translate tasks",
        )
    return await poll(task_id)


async def generate_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    reference_image_urls: list[str] | None = None,
    mode: str = "generate",
    source_lang: str = "",
    target_lang: str = "",
) -> dict:
    """Generate an image and return ``{"url": local, "source_url": original}``."""
    model = get_image_model()
    return await model.generate(
        prompt,
        aspect_ratio=aspect_ratio,
        reference_image_urls=reference_image_urls,
        mode=mode,
        source_lang=source_lang,
        target_lang=target_lang,
    )
