# -*- coding: utf-8 -*-
"""Built-in provider catalog and default model definitions."""

from typing import List

from .anthropic_provider import AnthropicProvider
from .chatgpt_provider import ChatGPTProvider
from .dashscope_provider import DashScopeProvider
from .gemini_provider import GeminiProvider
from .lmstudio_provider import LMStudioProvider
from .mimo_provider import MiMoProvider
from .modelscope_provider import ModelScopeProvider
from .ollama_provider import OllamaProvider
from .openai_provider import (
    KiloProvider,
    OpenAIProvider,
    OpenCodeProvider,
)
from .model_catalog import models_for_catalog_key
from .openai_response_provider import OpenAIResponseProvider
from .openrouter_provider import OpenRouterProvider
from .provider import FORK_BUILTIN_PROVIDER_IDS, ModelInfo, Provider
from .typesafe_provider import TypeSafeProvider
from .services.agentscope_platform import AgentScopePlatformProvider
from .services.deepseek import DeepSeekProvider
from .services.kimi import KimiProvider
from .services.zhipu import ZhipuProvider
from .services.siliconflow import SiliconFlowProvider
from .services.volcengine import VolcengineProvider
from .services.aliyun import AliyunPlanProvider
from .services.minimax import MiniMaxProvider
from .services.azure import AzureOpenAIProvider
from .services.qwenpaw import QwenPawProvider
from .services.mimo_plan import MiMoPlanProvider
from .provider_discovery_policy import apply_discovery_policy
from .agy_acp_provider import AGY_ACP_MODELS, AgyAcpProvider
from .xai_oauth_provider import GROK_47_FAST_MODEL_ID, XaiOAuthProvider

# -------------------------------------------------------
# Built-in provider definitions and their default models.
# -------------------------------------------------------


def _models(catalog_key: str) -> List[ModelInfo]:
    return models_for_catalog_key(catalog_key)


MODELSCOPE_MODELS = _models("modelscope")
DASHSCOPE_MODELS = _models("dashscope")
MIMO_TOKENPLAN_MODELS = _models("mimo-tokenplan")
MIMO_MODELS = _models("mimo")
ALIYUN_TOKENPLAN_MODELS = _models("aliyun-tokenplan")
ALIYUN_CODINGPLAN_MODELS = _models("aliyun-codingplan")
ZHIPU_MODELS = _models("zhipu-cn")
OPENAI_MODELS = _models("openai")
KILO_MODELS = _models("kilo")
OPENCODE_MODELS = _models("opencode")
AZURE_OPENAI_MODELS = _models("azure-openai")
MINIMAX_MODELS = _models("minimax-cn")
KIMI_MODELS = _models("kimi-cn")
DEEPSEEK_MODELS = _models("deepseek")
VOLCENGINE_MODELS = _models("volcengine-cn")
VOLCENGINE_CODINGPLAN_MODELS = _models("volcengine-cn-codingplan")
VOLCENGINE_AGENTPLAN_MODELS = _models("volcengine-cn-agentplan")
ANTHROPIC_MODELS = _models("anthropic")
GEMINI_MODELS = _models("gemini")
KIMI_CODINGPLAN_MODELS = _models("kimi-codingplan")

# -------------------------------------------------------
# Fork-local model lists.
#
# Deliberately Python literals rather than shards under
# ``data/providers/``: the providers below are left out of
# ``BUILTIN_PROVIDER_CATALOG_KEYS`` (see ``FORK_BUILTIN_PROVIDER_IDS``),
# so ``_init_builtins`` keeps these lists verbatim and neither an OTA
# catalog sync nor an upstream catalog rewrite can wipe or reshape them.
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
    models=_models("modelscope"),
    support_model_discovery=True,
    freeze_url=True,
)

PROVIDER_DASHSCOPE = DashScopeProvider(
    id="dashscope",
    name="DashScope",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key_prefix="sk",
    models=_models("dashscope"),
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

PROVIDER_TYPESAFE = TypeSafeProvider(
    id="typesafe",
    name="TypeSafe",
    base_url="https://api.typesafe.ai",
    models=[
        ModelInfo(
            id="jev-latest",
            name="Jev Latest",
            model_type="decision",
        ),
    ],
    meta={"api_key_url": "https://console.typesafe.ai/"},
)

PROVIDER_ALIYUN_CODINGPLAN = AliyunPlanProvider(
    id="aliyun-codingplan",
    name="Aliyun Coding Plan (China)",
    base_url="https://coding.dashscope.aliyuncs.com/v1",
    api_key_prefix="sk-sp",
    models=_models("aliyun-codingplan"),
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="coding_plan_cn",
)

PROVIDER_ALIYUN_CODINGPLAN_INTL = AliyunPlanProvider(
    id="aliyun-codingplan-intl",
    name="Aliyun Coding Plan (International)",
    base_url="https://coding-intl.dashscope.aliyuncs.com/v1",
    api_key_prefix="sk-sp",
    models=_models("aliyun-codingplan-intl"),
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="coding_plan_intl",
)

PROVIDER_ALIYUN_TOKENPLAN = AliyunPlanProvider(
    id="aliyun-tokenplan",
    name="Aliyun Token Plan",
    base_url=(
        "https://token-plan.cn-beijing.maas.aliyuncs.com/" "compatible-mode/v1"
    ),
    api_key_prefix="sk-sp",
    models=_models("aliyun-tokenplan"),
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="token_plan",
)

PROVIDER_ALIYUN_TOKENPLAN_INTL = AliyunPlanProvider(
    id="aliyun-tokenplan-intl",
    name="Aliyun Token Plan (International)",
    base_url=(
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
        "compatible-mode/v1"
    ),
    api_key_prefix="sk-sp",
    models=_models("aliyun-tokenplan-intl"),
    support_connection_check=False,
    freeze_url=True,
    provider_group="aliyun",
    provider_group_name="Aliyun",
    provider_variant="token_plan_intl",
)

PROVIDER_ZHIPU_CN = ZhipuProvider(
    id="zhipu-cn",
    name="Zhipu (BigModel)",
    base_url="https://open.bigmodel.cn/api/paas/v4",
    api_key_prefix="",
    models=_models("zhipu-cn"),
    freeze_url=True,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="open_platform_cn",
)

PROVIDER_ZHIPU_CN_CODINGPLAN = ZhipuProvider(
    id="zhipu-cn-codingplan",
    name="Zhipu Coding Plan (BigModel)",
    base_url="https://open.bigmodel.cn/api/coding/paas/v4",
    api_key_prefix="",
    models=_models("zhipu-cn-codingplan"),
    freeze_url=True,
    support_connection_check=False,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="coding_plan_cn",
)

PROVIDER_ZHIPU_INTL = ZhipuProvider(
    id="zhipu-intl",
    name="Zhipu (Z.AI)",
    base_url="https://api.z.ai/api/paas/v4",
    api_key_prefix="",
    models=_models("zhipu-intl"),
    freeze_url=True,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="open_platform_intl",
)

PROVIDER_ZHIPU_INTL_CODINGPLAN = ZhipuProvider(
    id="zhipu-intl-codingplan",
    name="Zhipu Coding Plan (Z.AI)",
    base_url="https://api.z.ai/api/coding/paas/v4",
    api_key_prefix="",
    models=_models("zhipu-intl-codingplan"),
    freeze_url=True,
    support_connection_check=False,
    provider_group="zhipu",
    provider_group_name="Zhipu",
    provider_variant="coding_plan_intl",
)

PROVIDER_QWENPAW = QwenPawProvider(
    id="qwenpaw-local",
    name="QwenPaw Local",
    is_local=True,
    require_api_key=False,
)

PROVIDER_AGENTSCOPE_PLATFORM = AgentScopePlatformProvider(
    id=f"agentscope-platform",
    name=f"AgentScope Platform",
    base_url=f"https://platform.agentscope.io/compatible-mode/v1",
    api_key_prefix=f"",
    meta={f"api_key_url": f"https://platform.agentscope.io/model-calls"},
)

PROVIDER_OPENAI = OpenAIProvider(
    id="openai",
    name="OpenAI",
    base_url="https://api.openai.com/v1",
    api_key_prefix="sk-",
    models=_models("openai"),
    provider_group=f"openai",
    provider_group_name=f"OpenAI",
    provider_variant=f"chat_completions",
    support_model_discovery=True,
    freeze_url=True,
)

PROVIDER_CHATGPT = ChatGPTProvider(
    id=f"openai-chatgpt",
    name=f"ChatGPT Subscription",
    base_url=f"https://api.openai.com/v1",
    chat_model=f"OpenAIResponseModel",
    require_api_key=False,
    merge_with_catalog=False,
    freeze_url=True,
    provider_group=f"openai",
    provider_group_name=f"OpenAI",
    provider_variant=f"chatgpt",
)

PROVIDER_OPENAI_RESPONSE = OpenAIResponseProvider(
    id="openai-response",
    name="OpenAI (Response API)",
    base_url="https://api.openai.com/v1",
    api_key_prefix="sk-",
    chat_model="OpenAIResponseModel",
    models=_models("openai-response"),
    provider_group=f"openai",
    provider_group_name=f"OpenAI",
    provider_variant=f"responses",
    support_model_discovery=True,
    freeze_url=True,
)

PROVIDER_OPENCODE = OpenCodeProvider(
    id="opencode",
    name="OpenCode",
    base_url="https://opencode.ai/zen/v1",
    api_key_prefix="",
    models=_models("opencode"),
    require_api_key=True,
    enabled=False,
    meta={
        "base_url_options": [
            {"label": "OpenCode", "value": "https://opencode.ai/zen/v1"},
            {"label": "OpenCode Go", "value": "https://opencode.ai/zen/go/v1"},
        ],
    },
    freeze_url=False,
)

PROVIDER_KILO = KiloProvider(
    id="kilo",
    name="Kilo Code",
    base_url="https://api.kilo.ai/api/gateway",
    api_key_prefix="",
    models=_models("kilo"),
    require_api_key=False,
    freeze_url=True,
)

PROVIDER_AZURE_OPENAI = AzureOpenAIProvider(
    id="azure-openai",
    name="Azure OpenAI",
    api_key_prefix="",
    models=_models("azure-openai"),
)

PROVIDER_MINIMAX = MiniMaxProvider(
    id="minimax",
    name="MiniMax (International)",
    base_url="https://api.minimax.io/anthropic",
    models=_models("minimax"),
    chat_model="AnthropicChatModel",
    freeze_url=True,
    support_connection_check=False,
    provider_group="minimax",
    provider_group_name="MiniMax",
    provider_variant="open_platform_intl",
)

PROVIDER_MINIMAX_CN = MiniMaxProvider(
    id="minimax-cn",
    name="MiniMax (China)",
    base_url="https://api.minimax.cn/anthropic",
    models=_models("minimax-cn"),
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

PROVIDER_KIMI_CN = KimiProvider(
    id="kimi-cn",
    name="Kimi (China)",
    base_url="https://api.moonshot.cn/v1",
    api_key_prefix="",
    models=_models("kimi-cn"),
    support_model_discovery=True,
    merge_with_catalog=True,
    freeze_url=True,
    provider_group="kimi",
    provider_group_name="Kimi",
    provider_variant="open_platform_cn",
)

PROVIDER_KIMI_INTL = KimiProvider(
    id="kimi-intl",
    name="Kimi (International)",
    base_url="https://api.moonshot.ai/v1",
    api_key_prefix="",
    models=_models("kimi-intl"),
    support_model_discovery=True,
    merge_with_catalog=True,
    freeze_url=True,
    provider_group="kimi",
    provider_group_name="Kimi",
    provider_variant="open_platform_intl",
)

PROVIDER_KIMI_CODINGPLAN = KimiProvider(
    id="kimi-codingplan",
    name="Kimi Coding Plan",
    base_url="https://api.kimi.com/coding/v1",
    api_key_prefix="sk-kimi-",
    models=_models("kimi-codingplan"),
    freeze_url=True,
    support_connection_check=False,
    provider_group="kimi",
    provider_group_name="Kimi",
    provider_variant="coding_plan",
)

PROVIDER_DEEPSEEK = DeepSeekProvider(
    id="deepseek",
    name="DeepSeek",
    base_url="https://api.deepseek.com",
    api_key_prefix="sk-",
    models=_models("deepseek"),
    support_model_discovery=True,
    merge_with_catalog=True,
    freeze_url=True,
)

PROVIDER_ANTHROPIC = AnthropicProvider(
    id="anthropic",
    name="Anthropic",
    base_url="https://api.anthropic.com",
    api_key_prefix="sk-ant-",
    models=_models("anthropic"),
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

PROVIDER_AGY_ACP = AgyAcpProvider(
    id="agy-acp",
    name="Antigravity (ACP)",
    base_url="acp://agy",
    api_key="agy-acp",
    api_key_prefix="",
    require_api_key=False,
    models=AGY_ACP_MODELS,
    chat_model="OpenAIChatModel",
    support_model_discovery=True,
    freeze_url=True,
    generate_kwargs={"max_tokens": 8192},
    meta={
        "api_key_hint": (
            "No API key required — install Antigravity CLI (`agy`) and run "
            "`agy acp --login` (or `agy`) once to authenticate."
        ),
    },
)

PROVIDER_GEMINI = GeminiProvider(
    id="gemini",
    name="Google Gemini",
    base_url="https://generativelanguage.googleapis.com",
    api_key_prefix="",
    models=_models("gemini"),
    chat_model="GeminiChatModel",
    support_model_discovery=True,
    freeze_url=True,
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

PROVIDER_SILICONFLOW_CN = SiliconFlowProvider(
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
)

PROVIDER_SILICONFLOW_INTL = SiliconFlowProvider(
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
)

PROVIDER_VOLCENGINE_CN = VolcengineProvider(
    id="volcengine-cn",
    name="Volcengine",
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key_prefix="",
    models=_models("volcengine-cn"),
    freeze_url=True,
    support_model_discovery=False,
    provider_group="volcengine",
    provider_group_name="Volcengine",
    provider_variant="open_platform",
)

PROVIDER_VOLCENGINE_CN_CODINGPLAN = VolcengineProvider(
    id="volcengine-cn-codingplan",
    name="Volcengine Coding Plan",
    base_url="https://ark.cn-beijing.volces.com/api/coding/v3",
    api_key_prefix="",
    models=_models("volcengine-cn-codingplan"),
    support_connection_check=False,
    freeze_url=True,
    support_model_discovery=False,
    provider_group="volcengine",
    provider_group_name="Volcengine",
    provider_variant="coding_plan",
)

PROVIDER_VOLCENGINE_CN_AGENTPLAN = VolcengineProvider(
    id="volcengine-cn-agentplan",
    name="Volcengine Agent Plan",
    base_url="https://ark.cn-beijing.volces.com/api/plan/v3",
    api_key_prefix="",
    models=_models("volcengine-cn-agentplan"),
    support_connection_check=False,
    freeze_url=True,
    support_model_discovery=False,
    provider_group="volcengine",
    provider_group_name="Volcengine",
    provider_variant="agent_plan",
)

PROVIDER_MIMO_TOKENPLAN = MiMoPlanProvider(
    id="mimo-tokenplan",
    name="Xiaomi MiMo Token Plan",
    base_url="https://token-plan-cn.xiaomimimo.com/v1",
    api_key_prefix="",
    models=_models("mimo-tokenplan"),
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
    models=_models("mimo"),
    freeze_url=True,
    support_model_discovery=True,
    provider_group="mimo",
    provider_group_name="Xiaomi MiMo",
    provider_variant="standard",
)


BUILTIN_PROVIDERS: tuple[Provider, ...] = (
    PROVIDER_TYPESAFE,
    PROVIDER_QWENPAW,
    PROVIDER_OLLAMA,
    PROVIDER_LMSTUDIO,
    PROVIDER_OPENROUTER,
    PROVIDER_MODELSCOPE,
    PROVIDER_AGENTSCOPE_PLATFORM,
    PROVIDER_DASHSCOPE,
    PROVIDER_ALIYUN_CODINGPLAN,
    PROVIDER_ALIYUN_CODINGPLAN_INTL,
    PROVIDER_ALIYUN_TOKENPLAN,
    PROVIDER_ALIYUN_TOKENPLAN_INTL,
    PROVIDER_OPENCODE,
    PROVIDER_KILO,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_RESPONSE,
    PROVIDER_CHATGPT,
    PROVIDER_AZURE_OPENAI,
    PROVIDER_ANTHROPIC,
    PROVIDER_CLAUDE_OAUTH,
    PROVIDER_CLAUDE_ACPX,
    PROVIDER_AGY_ACP,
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
    provider.id: provider.id
    for provider in BUILTIN_PROVIDERS
    if not provider.is_local
    and provider.id != f"openai-chatgpt"
    and provider.id not in FORK_BUILTIN_PROVIDER_IDS
}


for _provider in BUILTIN_PROVIDERS:
    apply_discovery_policy(_provider)


__all__ = [
    "BUILTIN_PROVIDER_CATALOG_KEYS",
    "AGY_ACP_MODELS",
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
    "PROVIDER_AGY_ACP",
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
    "PROVIDER_AGENTSCOPE_PLATFORM",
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
