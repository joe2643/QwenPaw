# -*- coding: utf-8 -*-
"""xAI OAuth chat-completions adapter.

xAI's chat surface (``https://api.x.ai/v1/chat/completions``) is
OpenAI-compatible — same request/response shapes, same SSE streaming
contract.  So unlike the Codex OAuth bridge (which translates
chat→Responses), this wrapper only needs to inject a fresh Bearer
token before each outbound request.

agentscope 2.0 rebuilds a throwaway ``openai.AsyncClient`` from
``self.credential`` on *every* ``_call_api`` (there is no persistent
``self.client`` on the base model anymore).  So the bearer is injected
by overriding :meth:`_call_api`: refresh the OAuth token, rebuild
``self.credential`` with the fresh access_token, then delegate to the
parent — which builds its client from that credential and puts the
real bearer on the wire.  The placeholder ``api_key`` used at
construction never reaches the network.

A persistent ``self.client`` (an ``AsyncOpenAI`` with a wrapped
``chat.completions.create``) is still constructed so the provider's
image/video probe and 1-token connection-check paths — which call
``model.client.chat.completions.create`` directly, bypassing
``_call_api`` — also get a fresh bearer per call.
"""

from __future__ import annotations

import logging
from typing import Any

from openai import AsyncOpenAI

from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel

from .openai_chat_model_compat import OpenAIChatModelCompat
from .xai_auth import DEFAULT_XAI_BASE_URL, XaiAuth

logger = logging.getLogger(__name__)

# The OpenAI SDK constructor refuses an empty ``api_key``; this
# placeholder is only ever live between construction and the first
# call edge, at which point the real OAuth bearer is swapped in (both
# on the persistent client and, for the agent data path, on the
# rebuilt credential).  It never reaches the wire.
_OAUTH_PLACEHOLDER_KEY = "oauth-placeholder"


class XaiOAuthChatModel(OpenAIChatModelCompat):
    """Drop-in chat model that swaps in an OAuth-refreshed bearer per call.

    ``auth`` owns the credential file and refresh schedule — we just
    pull a fresh access_token off it on every call edge.
    """

    def __init__(
        self,
        *,
        auth: XaiAuth,
        model_name: str,
        stream: bool = True,
        stream_tool_parsing: bool = False,
        client_kwargs: dict[str, Any] | None = None,
        generate_kwargs: dict[str, Any] | None = None,
    ) -> None:
        ck = dict(client_kwargs or {})
        ck.setdefault("base_url", auth.base_url)
        self._effective_base_url: str = ck["base_url"]

        # Map the neutral ``generate_kwargs`` dict onto agentscope 2.0's
        # ``Parameters`` (sampling knobs) + ``extra_generate_kwargs``
        # (everything else — reasoning_effort, disable_thinking, etc.).
        gen = dict(generate_kwargs or {})
        params_kwargs: dict[str, Any] = {}
        for key in ("max_tokens", "temperature", "top_p"):
            if key in gen:
                value = gen.pop(key)
                if value is not None:
                    params_kwargs[key] = value

        # A placeholder credential is required for construction; the real
        # bearer is injected in ``_call_api`` (data path) and on the
        # persistent client's wrapped ``create`` (probe path).
        super().__init__(
            credential=OpenAICredential(
                api_key=_OAUTH_PLACEHOLDER_KEY,
                base_url=self._effective_base_url,
            ),
            model=model_name,
            parameters=OpenAIChatModel.Parameters(**params_kwargs),
            stream=stream,
            # agentscope >= 2.0.7 passes ``api_key`` / ``base_url`` from the
            # credential to its own client ctor; repeating them here is a
            # duplicate-keyword TypeError.
            client_kwargs={
                k: v for k, v in ck.items() if k not in ("api_key", "base_url")
            },
            extra_generate_kwargs=gen or None,
        )
        self._auth = auth
        self._stream_tool_parsing = stream_tool_parsing

        # Persistent client for the provider probe / connection-check
        # paths that reach ``model.client.chat.completions.create``
        # directly.  Its placeholder key is overwritten by the wrapper
        # before every call.
        self.client = AsyncOpenAI(api_key=_OAUTH_PLACEHOLDER_KEY, **ck)
        self._install_wrapper()

    def _install_wrapper(self) -> None:
        original_create = self.client.chat.completions.create

        async def _wrapped(*args: Any, **kwargs: Any) -> Any:
            # Refresh inside the call, not at construction time — the
            # model instance can outlive the access_token TTL by hours
            # when an agent session sits idle between turns.
            creds = await self._auth.ensure_fresh()
            self.client.api_key = creds.access_token
            return await original_create(*args, **kwargs)

        self.client.chat.completions.create = _wrapped  # type: ignore[method-assign]

    async def _call_api(
        self,
        model_name: str,
        messages: Any,
        tools: list[dict] | None = None,
        tool_choice: Any | None = None,
        **generate_kwargs: Any,
    ) -> Any:
        """Inject a fresh OAuth bearer before delegating to the parent.

        agentscope 2.0.0-2.0.6 built a throwaway ``openai.AsyncClient``
        from ``self.credential`` at the top of the parent ``_call_api``,
        so rebuilding the credential here put the fresh bearer on the
        wire.  From 2.0.7 the parent dispatches through the persistent
        ``self.client`` instead — ours, whose wrapped ``create`` swaps the
        bearer in on every call — so this rebuild is belt-and-braces that
        keeps both agentscope generations correct.  We rebuild rather
        than mutate to avoid sharing a bearer string across instances.
        """
        creds = await self._auth.ensure_fresh()
        self.credential = OpenAICredential(
            api_key=creds.access_token,
            base_url=self._effective_base_url,
        )
        return await super()._call_api(
            model_name,
            messages,
            tools,
            tool_choice,
            **generate_kwargs,
        )

    @property
    def base_url(self) -> str:
        return self._auth.base_url or DEFAULT_XAI_BASE_URL
