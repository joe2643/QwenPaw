# -*- coding: utf-8 -*-
"""Built-in provider catalog and default model definitions."""

from typing import List

from .anthropic_provider import AnthropicProvider
from .dashscope_provider import DashScopeProvider
from .gemini_provider import GeminiProvider
from .lmstudio_provider import LMStudioProvider
from .mimo_provider import MiMoProvider
from .modelscope_provider import ModelScopeProvider
from .ollama_provider import OllamaProvider
from .openai_provider import (
    GitHubModelsProvider,
    KiloProvider,
    OpenAIProvider,
    OpenCodeProvider,
)
from .model_catalog import models_for_catalog_key
from .openai_response_provider import OpenAIResponseProvider
from .openrouter_provider import OpenRouterProvider
from .provider import ModelInfo, Provider
from .provider_discovery_policy import apply_discovery_policy
from .xai_oauth_provider import GROK_47_FAST_MODEL_ID, XaiOAuthProvider

# -------------------------------------------------------
# Built-in provider definitions and their default models.
# -------------------------------------------------------


def _models(catalog_key: str) -> List[ModelInfo]:
    return models_for_catalog_key(catalog_key)


MODELSCOPE_MODELS = _models("MODELSCOPE_MODELS")
DASHSCOPE_MODELS = _models("DASHSCOPE_MODELS")
MIMO_TOKENPLAN_MODELS = _models("MIMO_TOKENPLAN_MODELS")
MIMO_MODELS = _models("MIMO_MODELS")
ALIYUN_TOKENPLAN_MODELS = _models("ALIYUN_TOKENPLAN_MODELS")
ALIYUN_CODINGPLAN_MODELS = _models("ALIYUN_CODINGPLAN_MODELS")
ZHIPU_MODELS = _models("ZHIPU_MODELS")
OPENAI_MODELS = _models("OPENAI_MODELS")
KILO_MODELS = _models("KILO_MODELS")
OPENCODE_MODELS = _models("OPENCODE_MODELS")
AZURE_OPENAI_MODELS = _models("AZURE_OPENAI_MODELS")
MINIMAX_MODELS = _models("MINIMAX_MODELS")
KIMI_MODELS = _models("KIMI_MODELS")
DEEPSEEK_MODELS = _models("DEEPSEEK_MODELS")
VOLCENGINE_MODELS = _models("VOLCENGINE_MODELS")
VOLCENGINE_CODINGPLAN_MODELS = _models("VOLCENGINE_CODINGPLAN_MODELS")
VOLCENGINE_AGENTPLAN_MODELS = _models("VOLCENGINE_AGENTPLAN_MODELS")
ANTHROPIC_MODELS = _models("ANTHROPIC_MODELS")
GEMINI_MODELS = _models("GEMINI_MODELS")
KIMI_CODINGPLAN_MODELS = _models("KIMI_CODINGPLAN_MODELS")
GITHUB_MODELS_MODELS = _models("GITHUB_MODELS_MODELS")

# -------------------------------------------------------
# Fork-local model lists.
#
# Deliberately Python literals rather than entries in
# ``data/model_catalog.json``: none of the providers below has a
# ``BUILTIN_PROVIDER_CATALOG_KEYS`` entry, so ``_init_builtins`` keeps
# these lists verbatim and neither an OTA catalog sync nor an upstream
# catalog rewrite can wipe or reshape them.
# -------------------------------------------------------

# MiniMax-M3 via the OpenAI-compatible API (api.minimaxi.com/v1).  Unlike the
# Anthropic endpoint — which cannot carry ``video_url`` blocks — the OpenAI
# endpoint accepts ``{"type":"video_url","video_url":{"url":...}}`` blocks,
# so this model is registered as a vision model. See
# https://platform.minimaxi.com/docs/api-reference/text-chat-openai
MINIMAX_OPENAI_MODELS: List[ModelInfo] = [
    ModelInfo(
        id="MiniMax-M3",
        name="MiniMax M3",
        supports_image=True,
        supports_video=True,
        probe_source="documentation",
    ),
]

# Models that Claude Code OAuth (subscription-metered) will accept.
# Aligned with openclaw's allowlist plus a few current dated IDs; users
# can add more via the UI (extra_models) if Anthropic unlocks others
# for their subscription tier.  ``max_tokens`` is set per-model to the
# model's server-side output ceiling so large tool-call arguments
# (``write_file`` with multi-line content, ``execute_shell_command``
# with heredocs) don't get truncated mid-stream.
CLAUDE_OAUTH_MODELS: List[ModelInfo] = [
    ModelInfo(
        id="claude-fable-5",
        name="Claude Fable 5",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        max_output_length=128000,
        max_output_length_source="catalog",
        max_input_length=1000000,
        generate_kwargs={"max_tokens": 128000},
    ),
    ModelInfo(
        id="claude-opus-4-8",
        name="Claude Opus 4.8",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 32000},
    ),
    ModelInfo(
        id="claude-opus-4-7",
        name="Claude Opus 4.7",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 32000},
    ),
    ModelInfo(
        id="claude-sonnet-4-6",
        name="Claude Sonnet 4.6",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 16000},
    ),
    ModelInfo(
        id="claude-opus-4-6",
        name="Claude Opus 4.6",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 32000},
    ),
    ModelInfo(
        id="claude-opus-4-5",
        name="Claude Opus 4.5",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 16000},
    ),
    ModelInfo(
        id="claude-sonnet-4-5",
        name="Claude Sonnet 4.5",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 8192},
    ),
    ModelInfo(
        id="claude-haiku-4-5",
        name="Claude Haiku 4.5",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        generate_kwargs={"max_tokens": 8192},
    ),
]


PROVIDER_MODELSCOPE = ModelScopeProvider(
    id="modelscope",
    name="ModelScope",
    base_url="https://api-inference.modelscope.cn/v1",
    api_key_prefix="ms",
    models=MODELSCOPE_MODELS,
    support_model_discovery=True,
    freeze_url=True,
)

PROVIDER_DASHSCOPE = DashScopeProvider(
    id="dashscope",
    name="DashScope",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key_prefix="sk",
    models=DASHSCOPE_MODELS,
    support_model_discovery=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="dashscope",
    meta={
        "base_url_options": [
            {
                "label": "China (Beijing)",
                "value": "https://dashscope.aliyuncs.com/"
                "compatible-mode/v1",
            },
            {
                "label": "International (Singapore)",
                "value": "https://dashscope-intl.aliyuncs.com/"
                "compatible-mode/v1",
            },
            {
                "label": "US (Virginia)",
                "value": "https://dashscope-us.aliyuncs.com/"
                "compatible-mode/v1",
            },
        ],
    },
)

PROVIDER_ALIYUN_CODINGPLAN = OpenAIProvider(
    id="aliyun-codingplan",
    name="Aliyun Coding Plan (China)",
    base_url="https://coding.dashscope.aliyuncs.com/v1",
    api_key_prefix="sk-sp",
    models=ALIYUN_CODINGPLAN_MODELS,
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="coding_plan_cn",
)

PROVIDER_ALIYUN_CODINGPLAN_INTL = OpenAIProvider(
    id="aliyun-codingplan-intl",
    name="Aliyun Coding Plan (International)",
    base_url="https://coding-intl.dashscope.aliyuncs.com/v1",
    api_key_prefix="sk-sp",
    models=ALIYUN_CODINGPLAN_MODELS,
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="coding_plan_intl",
)

PROVIDER_ALIYUN_TOKENPLAN = OpenAIProvider(
    id="aliyun-tokenplan",
    name="Aliyun Token Plan",
    base_url=(
        "https://token-plan.cn-beijing.maas.aliyuncs.com/" "compatible-mode/v1"
    ),
    api_key_prefix="sk-sp",
    models=ALIYUN_TOKENPLAN_MODELS,
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="token_plan",
)

PROVIDER_ALIYUN_TOKENPLAN_INTL = OpenAIProvider(
    id="aliyun-tokenplan-intl",
    name="Aliyun Token Plan (International)",
    base_url=(
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
        "compatible-mode/v1"
    ),
    api_key_prefix="sk-sp",
    models=ALIYUN_TOKENPLAN_MODELS,
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="token_plan_intl",
)

PROVIDER_ZHIPU_CN = OpenAIProvider(
    id="zhipu-cn",
    name="Zhipu (BigModel)",
    base_url="https://open.bigmodel.cn/api/paas/v4",
    api_key_prefix="",
    models=ZHIPU_MODELS,
    freeze_url=True,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="open_platform_cn",
    meta={"is_free_tier": True},
)

PROVIDER_ZHIPU_CN_CODINGPLAN = OpenAIProvider(
    id="zhipu-cn-codingplan",
    name="Zhipu Coding Plan (BigModel)",
    base_url="https://open.bigmodel.cn/api/coding/paas/v4",
    api_key_prefix="",
    models=ZHIPU_MODELS,
    freeze_url=True,
    support_connection_check=False,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="coding_plan_cn",
)

PROVIDER_ZHIPU_INTL = OpenAIProvider(
    id="zhipu-intl",
    name="Zhipu (Z.AI)",
    base_url="https://api.z.ai/api/paas/v4",
    api_key_prefix="",
    models=ZHIPU_MODELS,
    freeze_url=True,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="open_platform_intl",
)

PROVIDER_ZHIPU_INTL_CODINGPLAN = OpenAIProvider(
    id="zhipu-intl-codingplan",
    name="Zhipu Coding Plan (Z.AI)",
    base_url="https://api.z.ai/api/coding/paas/v4",
    api_key_prefix="",
    models=ZHIPU_MODELS,
    freeze_url=True,
    support_connection_check=False,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="coding_plan_intl",
)

PROVIDER_QWENPAW = OpenAIProvider(
    id="qwenpaw-local",
    name="QwenPaw Local",
    is_local=True,
    require_api_key=False,
)

PROVIDER_OPENAI = OpenAIProvider(
    id="openai",
    name="OpenAI",
    base_url="https://api.openai.com/v1",
    api_key_prefix="sk-",
    models=OPENAI_MODELS,
    support_model_discovery=True,
    freeze_url=True,
)

PROVIDER_OPENAI_RESPONSE = OpenAIResponseProvider(
    id="openai-response",
    name="OpenAI (Response API)",
    base_url="https://api.openai.com/v1",
    api_key_prefix="sk-",
    chat_model="OpenAIResponseModel",
    models=OPENAI_MODELS,
    support_model_discovery=True,
    freeze_url=True,
)

PROVIDER_OPENCODE = OpenCodeProvider(
    id="opencode",
    name="OpenCode",
    base_url="https://opencode.ai/zen/v1",
    api_key_prefix="",
    models=OPENCODE_MODELS,
    require_api_key=False,
    meta={
        "base_url_options": [
            {"label": "OpenCode", "value": "https://opencode.ai/zen/v1"},
            {"label": "OpenCode Go", "value": "https://opencode.ai/zen/go/v1"},
        ],
        "is_free_tier": True,
    },
    freeze_url=False,
)

PROVIDER_KILO = KiloProvider(
    id="kilo",
    name="Kilo Code",
    base_url="https://api.kilo.ai/api/gateway",
    api_key_prefix="",
    models=KILO_MODELS,
    require_api_key=False,
    meta={"is_free_tier": True},
    freeze_url=True,
)

PROVIDER_AZURE_OPENAI = OpenAIProvider(
    id="azure-openai",
    name="Azure OpenAI",
    api_key_prefix="",
    models=AZURE_OPENAI_MODELS,
)

PROVIDER_MINIMAX = AnthropicProvider(
    id="minimax",
    name="MiniMax (International)",
    base_url="https://api.minimax.io/anthropic",
    models=MINIMAX_MODELS,
    chat_model="AnthropicChatModel",
    freeze_url=True,
    support_connection_check=False,
    provider_group="minimax",
    provider_group_name="MiniMax",
    provider_variant="open_platform_intl",
)

PROVIDER_MINIMAX_CN = AnthropicProvider(
    id="minimax-cn",
    name="MiniMax (China)",
    base_url="https://api.minimaxi.com/anthropic",
    models=MINIMAX_MODELS,
    chat_model="AnthropicChatModel",
    freeze_url=True,
    support_connection_check=False,
    provider_group="minimax",
    provider_group_name="MiniMax",
    provider_variant="open_platform_cn",
)

# OpenAI-compatible China endpoint — required for MiniMax video (``video_url``
# blocks), which the Anthropic endpoint above cannot carry.  Kept as a
# separate provider so the Anthropic one stays available for text/agent use.
PROVIDER_MINIMAX_CN_OPENAI = OpenAIProvider(
    id="minimax-cn-openai",
    name="MiniMax (China, OpenAI API)",
    base_url="https://api.minimaxi.com/v1",
    api_key_prefix="",
    models=MINIMAX_OPENAI_MODELS,
    freeze_url=True,
)

PROVIDER_KIMI_CN = OpenAIProvider(
    id="kimi-cn",
    name="Kimi (China)",
    base_url="https://api.moonshot.cn/v1",
    api_key_prefix="",
    models=KIMI_MODELS,
    support_model_discovery=True,
    merge_with_catalog=True,
    freeze_url=True,
    provider_group="kimi",
    provider_group_name="Kimi",
    provider_variant="open_platform_cn",
)

PROVIDER_KIMI_INTL = OpenAIProvider(
    id="kimi-intl",
    name="Kimi (International)",
    base_url="https://api.moonshot.ai/v1",
    api_key_prefix="",
    models=KIMI_MODELS,
    support_model_discovery=True,
    merge_with_catalog=True,
    freeze_url=True,
    provider_group="kimi",
    provider_group_name="Kimi",
    provider_variant="open_platform_intl",
)

PROVIDER_KIMI_CODINGPLAN = OpenAIProvider(
    id="kimi-codingplan",
    name="Kimi Coding Plan",
    base_url="https://api.kimi.com/coding/v1",
    api_key_prefix="sk-kimi-",
    models=KIMI_CODINGPLAN_MODELS,
    freeze_url=True,
    support_connection_check=False,
    provider_group="kimi",
    provider_group_name="Kimi",
    provider_variant="coding_plan",
)

PROVIDER_DEEPSEEK = OpenAIProvider(
    id="deepseek",
    name="DeepSeek",
    base_url="https://api.deepseek.com",
    api_key_prefix="sk-",
    models=DEEPSEEK_MODELS,
    support_model_discovery=True,
    merge_with_catalog=True,
    freeze_url=True,
)

PROVIDER_ANTHROPIC = AnthropicProvider(
    id="anthropic",
    name="Anthropic",
    base_url="https://api.anthropic.com",
    api_key_prefix="sk-ant-",
    models=ANTHROPIC_MODELS,
    chat_model="AnthropicChatModel",
    support_model_discovery=True,
    freeze_url=False,
)

# Codex OAuth — authenticates against the ChatGPT backend Responses
# API using the access_token stored in ``~/.codex/auth.json`` by the
# official ``@openai/codex`` CLI.  The ``oauth`` sentinel tells
# OpenAIProvider to route through ``CodexOAuthChatModel``, which
# in-process translates chat/completions → Responses API.
# No hardcoded catalogue.  The ChatGPT backend's ``/codex/models``
# endpoint is the source of truth for what this account can reach —
# the UI's Discover button + ``OpenAIProvider.fetch_models`` together
# populate ``provider.models`` from that endpoint.  Any hardcoded
# list would inevitably drift (new slugs shipping, old ones losing
# account-tier access, e.g. ``gpt-5.5`` being gated off ChatGPT
# subscriptions).
CODEX_OAUTH_MODELS: List[ModelInfo] = []

PROVIDER_CODEX_OAUTH = OpenAIProvider(
    id="codex-oauth",
    name="ChatGPT Codex (OAuth)",
    # base_url is ignored — CodexOAuthChatModel hardcodes the ChatGPT
    # backend URL from CodexAuth.base_url.  We surface something
    # representative here so the UI shows users where requests go.
    base_url="https://chatgpt.com/backend-api",
    api_key="oauth",
    api_key_prefix="",
    require_api_key=False,
    models=CODEX_OAUTH_MODELS,
    chat_model="OpenAIChatModel",
    freeze_url=True,
    support_model_discovery=True,
    meta={
        "api_key_hint": (
            "No API key required — run `codex login` once to populate "
            "~/.codex/auth.json."
        ),
    },
)

# xAI OAuth — authenticates against ``https://api.x.ai/v1`` using the
# access_token stored in ``~/.xai/auth.json`` by ``qwenpaw xai login``.
# Standalone ``XaiOAuthProvider`` subclass owns all OAuth-specific
# behaviour (bearer refresh, /v1/models discovery, chat instance
# construction) — keeps openai_provider.py free of provider-specific
# branches.  Live ``/v1/models`` fills the rest of the picker.
# Grok 4.7 Fast is the exception: the public catalogue does not list
# it, and an API key cannot call it.  The OAuth bearer can, on the
# same chat-completions endpoint as the other Grok models, so it is
# seeded here and re-attached when discovery omits the slug.
XAI_OAUTH_MODELS: List[ModelInfo] = [
    ModelInfo(
        id=GROK_47_FAST_MODEL_ID,
        name="Grok 4.7 Fast",
        supports_image=True,
        supports_video=False,
        probe_source="documentation",
        max_input_length=500_000,
        is_recommended=True,
    ),
]

PROVIDER_XAI_OAUTH = XaiOAuthProvider(
    id="xai-oauth",
    name="Grok (xAI OAuth)",
    base_url="https://api.x.ai/v1",
    api_key="oauth",
    api_key_prefix="",
    require_api_key=False,
    models=XAI_OAUTH_MODELS,
    chat_model="OpenAIChatModel",
    freeze_url=True,
    support_model_discovery=True,
    meta={
        "api_key_hint": (
            "No API key required — run `qwenpaw xai login` once to "
            "populate ~/.xai/auth.json. Requires an X Premium+ or "
            "SuperGrok subscription on the signing-in account."
        ),
    },
)

# Claude Code OAuth — authenticates against Anthropic's ``/v1/messages``
# using the access_token stored in ``~/.claude/.credentials.json`` by
# the official ``claude`` CLI.  Users don't type an API key; the
# literal ``"oauth"`` sentinel tells AnthropicProvider to switch modes
# (see ``OAUTH_API_KEY_SENTINEL`` in anthropic_provider.py).
PROVIDER_CLAUDE_OAUTH = AnthropicProvider(
    id="claude-oauth",
    name="Claude Code (OAuth)",
    base_url="https://api.anthropic.com",
    api_key="oauth",
    api_key_prefix="",
    require_api_key=False,
    models=CLAUDE_OAUTH_MODELS,
    # Live discovery via Anthropic GET /v1/models (OAuth bearer CAN
    # introspect it — verified 2026-07-01).  The built-in CLAUDE_OAUTH_MODELS
    # stays as the offline fallback; Discover refreshes it with new slugs
    # (e.g. claude-sonnet-5) and their real image_input capability so vision
    # isn't silently stripped for a model missing from the static list.
    support_model_discovery=True,
    chat_model="AnthropicChatModel",
    freeze_url=True,
    # Raise the output floor — agentscope defaults to 2048 which
    # truncates mid-stream for long tool-call arguments (``write_file``
    # with multi-line content, ``execute_shell_command`` with large
    # heredocs).  Per-model ``generate_kwargs`` above override this
    # with each model's real ceiling; this 8K default is the safety
    # floor for any extra_model a user adds later.
    generate_kwargs={"max_tokens": 8192},
    meta={
        "api_key_hint": (
            "No API key required — run `claude login` once to populate "
            "~/.claude/.credentials.json."
        ),
    },
)

# Claude Code (acpx) — routes ``chat.completions.create`` through the
# ``acpx`` CLI bridge to the Claude Code IDE-grade agent (ACP protocol).
# Stateful per-conversation sessions reuse Claude Code's prompt cache,
# so the cache prefix stays stable across turns (vs the stateless
# Anthropic-direct path).  Sibling to ``claude-oauth`` rather than a
# replacement: direct API still has the lowest latency for one-shot
# turns; this path wins on multi-turn cache-hit rate.
#
# The literal ``"acpx"`` sentinel (see ``ACPX_API_KEY_SENTINEL`` in
# ``anthropic_provider.py``) tells :class:`AnthropicProvider` to switch
# its ``get_chat_model_instance`` dispatch into the
# :class:`qwenpaw.providers.claude_acpx_model.ClaudeAcpxChatModel`
# branch.  Although the registered ``chat_model`` field is
# ``"OpenAIChatModel"`` (because that's the SDK shape the wrapper
# inherits from for streaming/parsing), the actual returned class is a
# subclass that owns its own ACP subprocess + session registry.
PROVIDER_CLAUDE_ACPX = AnthropicProvider(
    id="claude-acpx",
    name="Claude Code (acpx)",
    # base_url is cosmetic for this provider — the wrapper never hits
    # the Anthropic HTTP API.  Surfacing a marker URL here makes the
    # UI tile readable without misleading the user about traffic flow.
    base_url="acpx://claude",
    api_key="acpx",
    api_key_prefix="",
    require_api_key=False,
    # Reuse the Claude OAuth model catalogue verbatim — Claude Code
    # via acpx exposes the same Sonnet/Opus/Haiku set.  Any drift
    # (new slug, gated rollout) is handled centrally in CLAUDE_OAUTH_MODELS.
    models=CLAUDE_OAUTH_MODELS,
    # The actual returned class is ``ClaudeAcpxChatModel`` which is a
    # subclass of agentscope's ``OpenAIChatModel`` (so the streaming /
    # tool-parsing parsers run on familiar SDK types).  Recording
    # ``"OpenAIChatModel"`` here keeps the literal-typed ``chat_model``
    # field happy without lying about the parent class.
    chat_model="OpenAIChatModel",
    freeze_url=True,
    # 8K output floor — Claude Code's tool-call argument bodies
    # (``write_file`` w/ multi-line content, ``execute_shell_command``
    # with large heredocs) routinely exceed agentscope's 2048 default
    # and truncate mid-stream.  Mirrors PROVIDER_CLAUDE_OAUTH below.
    generate_kwargs={"max_tokens": 8192},
    meta={
        "api_key_hint": (
            "No API key — install acpx (`npm i -g acpx`) and run "
            "`claude login` once to populate ~/.claude/.credentials.json. "
            "Tool execution stays inside CoPaw (Hybrid mode)."
        ),
    },
)

PROVIDER_GEMINI = GeminiProvider(
    id="gemini",
    name="Google Gemini",
    base_url="https://generativelanguage.googleapis.com",
    api_key_prefix="",
    models=GEMINI_MODELS,
    chat_model="GeminiChatModel",
    support_model_discovery=True,
    freeze_url=True,
    meta={
        "is_free_tier": True,
    },
)

PROVIDER_OLLAMA = OllamaProvider(
    id="ollama",
    name="Ollama",
    is_local=True,
    require_api_key=False,
    support_model_discovery=True,
    generate_kwargs={"max_tokens": None},
)

PROVIDER_OPENROUTER = OpenRouterProvider(
    id="openrouter",
    name="OpenRouter",
    base_url="https://openrouter.ai/api/v1",
    api_key_prefix="sk-or-v1-",
    models=[],
    freeze_url=True,
    support_model_discovery=True,
    meta={
        "supports_oauth": True,
        "is_free_tier": True,
    },
)

PROVIDER_GITHUB_MODELS = GitHubModelsProvider(
    id="github-models",
    name="GitHub Models",
    base_url="https://models.github.ai/inference",
    api_key_prefix="ghp_",
    api_key_prefixes=["ghp_", "github_pat_"],
    models=GITHUB_MODELS_MODELS,
    freeze_url=False,
    meta={
        "is_free_tier": True,
    },
)


PROVIDER_LMSTUDIO = LMStudioProvider(
    id="lmstudio",
    name="LM Studio",
    is_local=True,
    base_url="http://localhost:1234/v1",
    require_api_key=False,
    api_key_prefix="",
    support_model_discovery=True,
    generate_kwargs={"max_tokens": None},
)

PROVIDER_SILICONFLOW_CN = OpenAIProvider(
    id="siliconflow-cn",
    name="SiliconFlow (China)",
    base_url="https://api.siliconflow.cn/v1",
    api_key_prefix="sk-",
    models=[],
    freeze_url=True,
    require_api_key=True,
    support_model_discovery=True,
    provider_group="siliconflow",
    provider_group_name="SiliconFlow",
    provider_variant="china",
    meta={
        "is_free_tier": True,
    },
)

PROVIDER_SILICONFLOW_INTL = OpenAIProvider(
    id="siliconflow-intl",
    name="SiliconFlow (International)",
    base_url="https://api.siliconflow.com/v1",
    api_key_prefix="sk-",
    models=[],
    freeze_url=True,
    require_api_key=True,
    support_model_discovery=True,
    provider_group="siliconflow",
    provider_group_name="SiliconFlow",
    provider_variant="international",
    meta={
        "is_free_tier": True,
    },
)

PROVIDER_VOLCENGINE_CN = OpenAIProvider(
    id="volcengine-cn",
    name="Volcengine",
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key_prefix="",
    models=VOLCENGINE_MODELS,
    freeze_url=True,
    support_model_discovery=False,
    provider_group="volcengine",
    provider_group_name="Volcengine",
    provider_variant="open_platform",
)

PROVIDER_VOLCENGINE_CN_CODINGPLAN = OpenAIProvider(
    id="volcengine-cn-codingplan",
    name="Volcengine Coding Plan",
    base_url="https://ark.cn-beijing.volces.com/api/coding/v3",
    api_key_prefix="",
    models=VOLCENGINE_CODINGPLAN_MODELS,
    support_connection_check=False,
    freeze_url=True,
    support_model_discovery=False,
    provider_group="volcengine",
    provider_group_name="Volcengine",
    provider_variant="coding_plan",
)

PROVIDER_VOLCENGINE_CN_AGENTPLAN = OpenAIProvider(
    id="volcengine-cn-agentplan",
    name="Volcengine Agent Plan",
    base_url="https://ark.cn-beijing.volces.com/api/plan/v3",
    api_key_prefix="",
    models=VOLCENGINE_AGENTPLAN_MODELS,
    support_connection_check=False,
    freeze_url=True,
    support_model_discovery=False,
    provider_group="volcengine",
    provider_group_name="Volcengine",
    provider_variant="agent_plan",
)

PROVIDER_MIMO_TOKENPLAN = OpenAIProvider(
    id="mimo-tokenplan",
    name="Xiaomi MiMo Token Plan",
    base_url="https://token-plan-cn.xiaomimimo.com/v1",
    api_key_prefix="",
    models=MIMO_TOKENPLAN_MODELS,
    freeze_url=True,
    provider_group="mimo",
    provider_group_name="Xiaomi MiMo",
    provider_variant="token_plan",
)

PROVIDER_MIMO = MiMoProvider(
    id="mimo",
    name="Xiaomi MiMo",
    base_url="https://api.xiaomimimo.com/v1",
    api_key_prefix="sk-",
    models=MIMO_MODELS,
    freeze_url=True,
    support_model_discovery=True,
    provider_group="mimo",
    provider_group_name="Xiaomi MiMo",
    provider_variant="standard",
)


BUILTIN_PROVIDERS: tuple[Provider, ...] = (
    PROVIDER_QWENPAW,
    PROVIDER_OLLAMA,
    PROVIDER_LMSTUDIO,
    PROVIDER_OPENROUTER,
    PROVIDER_GITHUB_MODELS,
    PROVIDER_MODELSCOPE,
    PROVIDER_DASHSCOPE,
    PROVIDER_ALIYUN_CODINGPLAN,
    PROVIDER_ALIYUN_CODINGPLAN_INTL,
    PROVIDER_ALIYUN_TOKENPLAN,
    PROVIDER_ALIYUN_TOKENPLAN_INTL,
    PROVIDER_OPENCODE,
    PROVIDER_KILO,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_RESPONSE,
    PROVIDER_AZURE_OPENAI,
    PROVIDER_ANTHROPIC,
    PROVIDER_CLAUDE_OAUTH,
    PROVIDER_CLAUDE_ACPX,
    PROVIDER_CODEX_OAUTH,
    PROVIDER_XAI_OAUTH,
    PROVIDER_GEMINI,
    PROVIDER_DEEPSEEK,
    PROVIDER_KIMI_CN,
    PROVIDER_KIMI_INTL,
    PROVIDER_KIMI_CODINGPLAN,
    PROVIDER_MINIMAX_CN,
    PROVIDER_MINIMAX_CN_OPENAI,
    PROVIDER_MINIMAX,
    PROVIDER_ZHIPU_CN,
    PROVIDER_ZHIPU_CN_CODINGPLAN,
    PROVIDER_ZHIPU_INTL,
    PROVIDER_ZHIPU_INTL_CODINGPLAN,
    PROVIDER_SILICONFLOW_CN,
    PROVIDER_SILICONFLOW_INTL,
    PROVIDER_VOLCENGINE_CN,
    PROVIDER_VOLCENGINE_CN_CODINGPLAN,
    PROVIDER_VOLCENGINE_CN_AGENTPLAN,
    PROVIDER_MIMO_TOKENPLAN,
    PROVIDER_MIMO,
)

BUILTIN_PROVIDER_CATALOG_KEYS = {
    "modelscope": "MODELSCOPE_MODELS",
    "dashscope": "DASHSCOPE_MODELS",
    "aliyun-codingplan": "ALIYUN_CODINGPLAN_MODELS",
    "aliyun-codingplan-intl": "ALIYUN_CODINGPLAN_MODELS",
    "aliyun-tokenplan": "ALIYUN_TOKENPLAN_MODELS",
    "aliyun-tokenplan-intl": "ALIYUN_TOKENPLAN_MODELS",
    "zhipu-cn": "ZHIPU_MODELS",
    "zhipu-cn-codingplan": "ZHIPU_MODELS",
    "zhipu-intl": "ZHIPU_MODELS",
    "zhipu-intl-codingplan": "ZHIPU_MODELS",
    "openai": "OPENAI_MODELS",
    "openai-response": "OPENAI_MODELS",
    "opencode": "OPENCODE_MODELS",
    "kilo": "KILO_MODELS",
    "azure-openai": "AZURE_OPENAI_MODELS",
    "minimax": "MINIMAX_MODELS",
    "minimax-cn": "MINIMAX_MODELS",
    "kimi-cn": "KIMI_MODELS",
    "kimi-intl": "KIMI_MODELS",
    "kimi-codingplan": "KIMI_CODINGPLAN_MODELS",
    "deepseek": "DEEPSEEK_MODELS",
    "anthropic": "ANTHROPIC_MODELS",
    "gemini": "GEMINI_MODELS",
    "github-models": "GITHUB_MODELS_MODELS",
    "volcengine-cn": "VOLCENGINE_MODELS",
    "volcengine-cn-codingplan": "VOLCENGINE_CODINGPLAN_MODELS",
    "volcengine-cn-agentplan": "VOLCENGINE_AGENTPLAN_MODELS",
    "mimo-tokenplan": "MIMO_TOKENPLAN_MODELS",
    "mimo": "MIMO_MODELS",
}

for _provider in BUILTIN_PROVIDERS:
    apply_discovery_policy(_provider)


__all__ = [
    "BUILTIN_PROVIDER_CATALOG_KEYS",
    "ALIYUN_CODINGPLAN_MODELS",
    "ALIYUN_TOKENPLAN_MODELS",
    "ANTHROPIC_MODELS",
    "AZURE_OPENAI_MODELS",
    "BUILTIN_PROVIDERS",
    "CLAUDE_OAUTH_MODELS",
    "CODEX_OAUTH_MODELS",
    "DASHSCOPE_MODELS",
    "DEEPSEEK_MODELS",
    "GEMINI_MODELS",
    "GITHUB_MODELS_MODELS",
    "KILO_MODELS",
    "KIMI_CODINGPLAN_MODELS",
    "KIMI_MODELS",
    "MIMO_MODELS",
    "MIMO_TOKENPLAN_MODELS",
    "MINIMAX_MODELS",
    "MINIMAX_OPENAI_MODELS",
    "MODELSCOPE_MODELS",
    "OPENAI_MODELS",
    "OPENCODE_MODELS",
    "PROVIDER_ALIYUN_CODINGPLAN",
    "PROVIDER_ALIYUN_CODINGPLAN_INTL",
    "PROVIDER_ALIYUN_TOKENPLAN",
    "PROVIDER_ALIYUN_TOKENPLAN_INTL",
    "PROVIDER_ANTHROPIC",
    "PROVIDER_AZURE_OPENAI",
    "PROVIDER_CLAUDE_ACPX",
    "PROVIDER_CLAUDE_OAUTH",
    "PROVIDER_CODEX_OAUTH",
    "PROVIDER_DASHSCOPE",
    "PROVIDER_DEEPSEEK",
    "PROVIDER_GEMINI",
    "PROVIDER_GITHUB_MODELS",
    "PROVIDER_KILO",
    "PROVIDER_KIMI_CN",
    "PROVIDER_KIMI_CODINGPLAN",
    "PROVIDER_KIMI_INTL",
    "PROVIDER_LMSTUDIO",
    "PROVIDER_MIMO",
    "PROVIDER_MIMO_TOKENPLAN",
    "PROVIDER_MINIMAX",
    "PROVIDER_MINIMAX_CN",
    "PROVIDER_MINIMAX_CN_OPENAI",
    "PROVIDER_MODELSCOPE",
    "PROVIDER_OLLAMA",
    "PROVIDER_OPENCODE",
    "PROVIDER_OPENAI",
    "PROVIDER_OPENAI_RESPONSE",
    "PROVIDER_OPENROUTER",
    "PROVIDER_QWENPAW",
    "PROVIDER_SILICONFLOW_CN",
    "PROVIDER_SILICONFLOW_INTL",
    "PROVIDER_VOLCENGINE_CN",
    "PROVIDER_VOLCENGINE_CN_AGENTPLAN",
    "PROVIDER_VOLCENGINE_CN_CODINGPLAN",
    "PROVIDER_XAI_OAUTH",
    "PROVIDER_ZHIPU_CN",
    "PROVIDER_ZHIPU_CN_CODINGPLAN",
    "PROVIDER_ZHIPU_INTL",
    "PROVIDER_ZHIPU_INTL_CODINGPLAN",
    "VOLCENGINE_AGENTPLAN_MODELS",
    "VOLCENGINE_CODINGPLAN_MODELS",
    "VOLCENGINE_MODELS",
    "XAI_OAUTH_MODELS",
    "ZHIPU_MODELS",
]
