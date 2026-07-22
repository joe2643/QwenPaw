# -*- coding: utf-8 -*-
"""Fallback vision/video delegation for view_image / view_video.

When the agent's active model can't perceive an image or video, these
tools can delegate the single media block plus a caller prompt to a
per-agent fallback model (``fallback_image_model`` /
``fallback_video_model``) and return its text description, so the
primary agent still gets a usable answer.

Hard-won lessons carried over from the 1.x implementation:

* **Bypass the agentscope formatter for OpenAI-compat providers.**
  ``OpenAIChatFormatter`` enumerates a fixed set of content block types
  and silently drops ``video_url`` (and ``image_url`` in older shapes);
  the model then receives only the text prompt and returns a generic
  empty answer.  We POST the wire request ourselves.
* **Single-video shape is ``video_url``, not the frame-list ``video``.**
  DashScope/Qwen's frame-list mode expects 4-8000 pre-extracted frame
  URLs; wrapping one URL in it trips a server-side validator.
* **Never send a bare local path to a cloud endpoint.**  Local files
  are signed through the media server first; if signing is unavailable
  the delegation is skipped rather than leaking a filesystem path into
  the request body.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# Providers whose OpenAI-compat endpoint accepts ``image_url`` /
# ``video_url`` content blocks but whose agentscope formatter would drop
# them — route these around the formatter via a direct wire call.
_OPENAI_COMPAT_FAMILIES = (
    "aliyun",
    "dashscope",
    "bailian",
    "qwen",
    "zhipu",
    "zai",
    "deepseek",
    "moonshot",
    "kimi",
    "minimax",
    "mimo",
    "volcengine",
    "openai",
    "modelscope",
    "siliconflow",
    "openrouter",
)

# Video understanding fetches + decodes the whole clip server-side; a
# multi-MB video legitimately takes well over a minute. Successful qwen
# calls were seen at 50-60s, so 90s left no margin and larger clips hit
# a ReadTimeout. 240s gives real headroom without hanging a turn
# forever.
_FALLBACK_TIMEOUT_S = 240.0


def _is_openai_compat_family(provider_id: str) -> bool:
    pid = (provider_id or "").lower()
    return any(fam in pid for fam in _OPENAI_COMPAT_FAMILIES)


def _resolve_fallback_model(
    slot_attr: str,
) -> Optional[Tuple[Any, str, str]]:
    """Resolve the agent's configured fallback slot into a ready model.

    ``slot_attr`` is ``"fallback_image_model"`` or
    ``"fallback_video_model"``.  Returns ``(chat_model, provider_id,
    model_id)`` or ``None`` when the slot is unset / unresolvable.
    """
    try:
        from ...app.agent_context import get_current_agent_id
        from ...config.config import load_agent_config
        from ...providers.provider_manager import ProviderManager

        try:
            agent_id = get_current_agent_id()
        except Exception:
            return None
        if not agent_id:
            return None
        agent_config = load_agent_config(agent_id)
        slot = getattr(agent_config, slot_attr, None)
        if not slot or not slot.provider_id or not slot.model:
            return None

        provider = ProviderManager.get_instance().get_provider(
            slot.provider_id,
        )
        if provider is None:
            logger.warning(
                "media-fallback: provider '%s' not found for %s",
                slot.provider_id,
                slot_attr,
            )
            return None
        chat_model = provider.get_chat_model_instance(slot.model)
        return chat_model, slot.provider_id, slot.model
    except Exception as e:
        logger.warning(
            "media-fallback: resolving %s failed: %s",
            slot_attr,
            e,
        )
        return None


def _credential_endpoint(chat_model: Any) -> Tuple[str, str]:
    """Extract ``(base_url, api_key)`` from a 2.0 chat model.

    2.0 keeps these on ``model.credential`` (OpenAICredential); older
    shapes exposed a ``.client``.  Returns empty strings when missing.
    """
    cred = getattr(chat_model, "credential", None)
    base_url = ""
    api_key = ""
    if cred is not None:
        base_url = str(getattr(cred, "base_url", "") or "").rstrip("/")
        raw_key = getattr(cred, "api_key", None)
        if raw_key is not None:
            # pydantic SecretStr or plain str
            getter = getattr(raw_key, "get_secret_value", None)
            api_key = getter() if callable(getter) else str(raw_key)
    if not base_url:
        client = getattr(chat_model, "client", None)
        if client is not None:
            base_url = str(getattr(client, "base_url", "") or "").rstrip("/")
            api_key = api_key or (getattr(client, "api_key", None) or "")
    return base_url, api_key


async def _describe_via_openai_compat(
    *,
    media_url: str,
    media_kind: str,
    prompt: str,
    chat_model: Any,
    model_id: str,
) -> Optional[str]:
    """POST an OpenAI-compat chat/completions request directly.

    ``media_kind`` is ``"image"`` or ``"video"``.  Returns the assistant
    text, or ``None`` on any transport / shape failure so the caller can
    fall through to the placeholder hint.
    """
    base_url, api_key = _credential_endpoint(chat_model)
    if not base_url:
        logger.warning(
            "media-fallback: %s has no base_url; cannot delegate",
            model_id,
        )
        return None
    url = (
        base_url
        if "/chat/completions" in base_url
        else f"{base_url}/chat/completions"
    )

    if media_kind == "video":
        media_part = {"type": "video_url", "video_url": {"url": media_url}}
    else:
        media_part = {"type": "image_url", "image_url": {"url": media_url}}

    body = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    media_part,
                    {"type": "text", "text": prompt},
                ],
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        async with httpx.AsyncClient(timeout=_FALLBACK_TIMEOUT_S) as hc:
            resp = await hc.post(url, json=body, headers=headers)
    except Exception as e:
        # str(e) is empty for httpx.ReadTimeout / ConnectError etc., which
        # made the original "request failed: " log undebuggable — always
        # surface the exception type.
        logger.warning(
            "media-fallback: %s request failed: %s: %s",
            model_id,
            type(e).__name__,
            e,
        )
        return None

    if resp.status_code != 200:
        logger.warning(
            "media-fallback: %s returned %d: %s",
            model_id,
            resp.status_code,
            resp.text[:200],
        )
        return None
    try:
        data = resp.json()
        text = (
            data["choices"][0]["message"]["content"]
            if data.get("choices")
            else ""
        )
    except Exception as e:
        logger.warning(
            "media-fallback: %s returned unparseable body: %s",
            model_id,
            e,
        )
        return None

    if isinstance(text, list):
        # some providers return content as a list of parts
        text = "".join(
            part.get("text", "")
            for part in text
            if isinstance(part, dict)
        )
    text = (text or "").strip()
    if not text:
        logger.warning("media-fallback: %s returned empty text", model_id)
        return None
    logger.info(
        "media-fallback: %s returned %d chars",
        model_id,
        len(text),
    )
    return text


def _text_from_chat_response(res: Any) -> Optional[str]:
    """Pull assistant text out of an agentscope ChatResponse's content."""
    content = getattr(res, "content", None)
    if isinstance(content, list):
        parts = [
            getattr(b, "text", "")
            for b in content
            if getattr(b, "type", None) == "text"
        ]
        text = "".join(parts).strip()
        return text or None
    if isinstance(content, str):
        return content.strip() or None
    return None


async def _describe_via_agentscope(
    *,
    media_url: str,
    media_type: str,
    prompt: str,
    chat_model: Any,
) -> Optional[str]:
    """Delegate through agentscope for native-formatter providers
    (Gemini, Anthropic), whose own formatter handles media.
    """
    try:
        import inspect

        from agentscope.message import DataBlock, Msg, TextBlock, URLSource

        msg = Msg(
            name="user",
            role="user",
            content=[
                DataBlock(
                    source=URLSource(url=media_url, media_type=media_type),
                ),
                TextBlock(type="text", text=prompt),
            ],
        )
        res = await chat_model(messages=[msg], tools=[])
        # 2.0 chat models are built stream=True, so ``res`` is an async
        # generator of incremental ChatResponse chunks, NOT a finished
        # ChatResponse — reading ``.content`` off the generator yields
        # None and silently loses the answer. Drain it and keep the last
        # (cumulative) chunk. Non-streaming models still return a plain
        # ChatResponse, handled by the isinstance check.
        if inspect.isasyncgen(res):
            last = None
            async for chunk in res:
                last = chunk
            return _text_from_chat_response(last) if last is not None else None
        return _text_from_chat_response(res)
    except Exception as e:
        logger.warning(
            "media-fallback: agentscope delegation failed: %s",
            e,
        )
    return None


def _uses_openai_compat_wire(chat_model: Any, provider_id: str) -> bool:
    """True when the fallback endpoint speaks OpenAI chat/completions
    with ``image_url`` / ``video_url`` content blocks.

    Routing by the model's actual formatter is authoritative — an
    ``OpenAIChatFormatter`` (or subclass) means the provider is
    OpenAI-compatible regardless of how its config id was named, which
    fixes custom providers whose id lacks a known family substring. The
    id-substring heuristic is only a fallback when formatter
    introspection is unavailable.
    """
    try:
        from agentscope.formatter import (
            AnthropicChatFormatter,
            GeminiChatFormatter,
            OpenAIChatFormatter,
        )

        fmt = getattr(chat_model, "formatter", None)
        if fmt is not None:
            if isinstance(fmt, (GeminiChatFormatter, AnthropicChatFormatter)):
                return False
            if isinstance(fmt, OpenAIChatFormatter):
                return True
    except Exception:  # pragma: no cover - defensive
        pass
    return _is_openai_compat_family(provider_id)


async def describe_media_via_fallback(
    *,
    slot_attr: str,
    media_kind: str,
    signed_url: Optional[str],
    prompt: str,
    media_type: Optional[str] = None,
) -> Optional[str]:
    """Describe a media file via the agent's configured fallback model.

    ``slot_attr``: ``"fallback_image_model"`` / ``"fallback_video_model"``.
    ``media_kind``: ``"image"`` / ``"video"``.
    ``signed_url``: a media-server-signed HTTP(S) URL (or None).  A bare
    local path is never accepted — cloud endpoints can't fetch it.
    ``media_type``: the real mime of the file (e.g. ``image/jpeg``,
    ``video/webm``).  Used on the native-formatter (Gemini/Anthropic)
    path where the block carries a declared type the provider validates
    against the fetched bytes; falls back to a modality wildcard.

    Returns the description text, or ``None`` when no fallback is
    configured / usable (caller substitutes the generic hint).
    """
    if not signed_url or not signed_url.startswith(("http://", "https://")):
        return None
    resolved = _resolve_fallback_model(slot_attr)
    if resolved is None:
        return None
    chat_model, provider_id, model_id = resolved

    logger.info(
        "media-fallback: delegating %s to %s/%s (prompt len=%d)",
        media_kind,
        provider_id,
        model_id,
        len(prompt),
    )
    if _uses_openai_compat_wire(chat_model, provider_id):
        return await _describe_via_openai_compat(
            media_url=signed_url,
            media_kind=media_kind,
            prompt=prompt,
            chat_model=chat_model,
            model_id=model_id,
        )
    # Native-formatter path: carry the real mime so the provider's
    # type validation doesn't reject a JPEG announced as PNG.
    resolved_type = media_type or (
        f"{media_kind}/*" if media_kind else "application/octet-stream"
    )
    return await _describe_via_agentscope(
        media_url=signed_url,
        media_type=resolved_type,
        prompt=prompt,
        chat_model=chat_model,
    )
