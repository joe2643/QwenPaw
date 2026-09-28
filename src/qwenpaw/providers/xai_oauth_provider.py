# -*- coding: utf-8 -*-
"""xAI OAuth provider — Grok chat over the OAuth bearer flow.

Self-contained ``OpenAIProvider`` subclass that does not require any
edits to ``openai_provider.py``.  All OAuth-specific behaviour is
encapsulated here, so the standard OpenAI path is unaffected when
xai-oauth isn't in use.

The provider works against xAI's OpenAI-compatible endpoint
(``https://api.x.ai/v1``), using a fresh access_token from
:class:`XaiAuth` on every outbound call.  Users authenticate once via
``qwenpaw xai login``, which writes ``~/.xai/auth.json``; the refresh
token cycles new bearers automatically thereafter.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

from agentscope.model import ChatModelBase
from openai import APIError, AsyncOpenAI

from .openai_provider import OpenAIProvider
from .provider import ModelInfo

if TYPE_CHECKING:
    from .xai_auth import XaiAuth

logger = logging.getLogger(__name__)

# Grok 4.7 Fast.  The public ``GET /v1/models`` catalogue omits this
# slug (it is not sold on API keys), but OAuth chat completions on
# ``https://api.x.ai/v1`` accept it.  Same weights as ``grok-4.7``,
# served faster, billed at twice the token rate.  500k context,
# text + image in, reasoning low/medium/high/xhigh (server default
# high).  Verified with a subscription bearer on 2026-09-22.
GROK_47_FAST_MODEL_ID = "grok-4.7-build-fast"
_OAUTH_ONLY_MODEL_IDS = frozenset({GROK_47_FAST_MODEL_ID})


class XaiOAuthProvider(OpenAIProvider):
    """xAI OAuth provider.

    Overrides the entry points that need a fresh Bearer token
    (``check_connection``, ``fetch_models``, ``check_model_connection``,
    ``get_chat_model_instance``) **and** ``_probe_client`` so multimodal
    capability probes use the same OAuth path as real chat.

    Without the probe override, inherited ``OpenAIProvider`` probes call
    ``_client()`` with the stored ``api_key`` (placeholder / encrypted
    sentinel for xai-oauth).  xAI then returns HTTP 400
    ``Incorrect API key provided``, and the probe mis-classifies that as
    "image not supported" — caching a false negative for models that
    officially support vision (e.g. ``grok-4.5``).
    """

    def _get_auth(self) -> "XaiAuth":
        """Build a fresh :class:`XaiAuth` instance — reads one small
        file and bypasses the need to stash a non-field attribute on
        the pydantic model.  Each call re-reads the credentials file,
        which is what we want when ``qwenpaw xai login`` may have
        rotated tokens on disk.  Raises ``FileNotFoundError`` when
        the login command has not yet run."""
        from .xai_auth import XaiAuth

        return XaiAuth()

    def _probe_client(self, model_id: str, timeout: float) -> AsyncOpenAI:
        """Return an OAuth-refreshed client for image/video probes.

        Mirrors the codex-oauth special-case in
        :meth:`OpenAIProvider._probe_client`: probe traffic must not use
        the stored ``api_key`` sentinel.  Hand back
        :class:`XaiOAuthChatModel`'s client so each
        ``chat.completions.create`` refreshes the bearer first.
        """
        from .xai_oauth_model import XaiOAuthChatModel

        model = XaiOAuthChatModel(
            auth=self._get_auth(),
            model_name=model_id,
            stream=False,
            stream_tool_parsing=False,
            client_kwargs={"timeout": timeout},
            generate_kwargs={},
        )
        return model.client

    def _bearer_client(self, bearer: str, timeout: float) -> AsyncOpenAI:
        """Build an AsyncOpenAI client bound to a specific bearer."""
        kwargs: dict = {
            "base_url": self.base_url,
            "api_key": bearer,
            "timeout": timeout,
        }
        headers = self._build_default_headers()
        if headers:
            kwargs["default_headers"] = headers
        return AsyncOpenAI(**kwargs)

    async def check_connection(self, timeout: float = 5) -> tuple[bool, str]:
        """Refresh the OAuth bearer + hit ``/v1/models`` to confirm
        the account can actually reach the xAI surface."""
        try:
            auth = self._get_auth()
            creds = await auth.ensure_fresh()
        except FileNotFoundError as e:
            return False, f"xAI OAuth not set up: {e}"
        except Exception as e:  # pylint: disable=broad-exception-caught
            return False, f"xAI OAuth refresh failed: {e}"
        client = self._bearer_client(creds.access_token, timeout)
        try:
            await client.models.list(timeout=timeout)
        except APIError as e:
            return False, f"xAI API error: {e}"
        except Exception as e:  # pylint: disable=broad-exception-caught
            return False, f"Unknown error: {e}"
        return True, ""

    async def fetch_models(self, timeout: float = 5) -> List[ModelInfo]:
        """Fetch the live ``/v1/models`` catalogue using the bearer.

        xAI's catalogue is the source of truth for what an account can
        reach; we surface it so a freshly-shipped ``grok-*`` slug
        appears in the UI's Discover step without a release.  OAuth-only
        slugs the catalogue hides (Grok 4.7 Fast) are kept from the
        built-in list.  Discovery failures return an empty list so the
        UI falls back to any models the user previously saved.
        """
        try:
            auth = self._get_auth()
            creds = await auth.ensure_fresh()
            client = self._bearer_client(creds.access_token, timeout)
            payload = await client.models.list(timeout=timeout)
            return self._include_oauth_only_models(
                self._normalize_models_payload(payload),
            )
        except Exception:  # pylint: disable=broad-exception-caught
            return []

    def _include_oauth_only_models(
        self,
        discovered: List[ModelInfo],
    ) -> List[ModelInfo]:
        """Keep OAuth-only slugs that ``/v1/models`` does not list.

        The configured catalogue (see ``XAI_OAUTH_MODELS``) is the
        source of the display name and context window.  A slug the
        live catalogue already returned is left as the API sent it.
        """
        seen = {model.id for model in discovered}
        missing: List[ModelInfo] = []
        for model in self.models:
            if model.id not in _OAUTH_ONLY_MODEL_IDS or model.id in seen:
                continue
            missing.append(model.model_copy(deep=True))
            seen.add(model.id)
        if not missing:
            return discovered
        return missing + discovered

    async def check_model_connection(
        self,
        model_id: str,
        timeout: float = 5,
    ) -> tuple[bool, str]:
        """Ping a specific model with a 1-token streamed request to
        confirm the OAuth bearer can actually drive it.  Exercises the
        full refresh-on-call path inside :class:`XaiOAuthChatModel`."""
        model_id = (model_id or "").strip()
        if not model_id:
            return False, "Empty model ID"
        try:
            from .xai_oauth_model import XaiOAuthChatModel

            auth = self._get_auth()
            await auth.ensure_fresh()
            model = XaiOAuthChatModel(
                auth=auth,
                model_name=model_id,
                stream=True,
                stream_tool_parsing=False,
                client_kwargs={},
                generate_kwargs={},
            )
            res = await model.client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "ping"}],
                stream=True,
                max_tokens=1,
            )
            async for _ in res:
                break
            return True, ""
        except FileNotFoundError as e:
            return False, f"xAI OAuth not set up: {e}"
        except Exception as e:  # pylint: disable=broad-exception-caught
            return False, f"xAI OAuth model check failed: {e}"

    def get_chat_model_instance(self, model_id: str) -> ChatModelBase:
        """Return a chat model that refreshes the OAuth bearer per call.

        Bypasses the parent's header-merging logic (DASHSCOPE-specific)
        — xAI doesn't use any of those service-tagging headers.
        """
        from .xai_oauth_model import XaiOAuthChatModel

        return XaiOAuthChatModel(
            auth=self._get_auth(),
            model_name=model_id,
            stream=True,
            stream_tool_parsing=False,
            client_kwargs={},
            generate_kwargs=self.get_effective_generate_kwargs(model_id),
        )
