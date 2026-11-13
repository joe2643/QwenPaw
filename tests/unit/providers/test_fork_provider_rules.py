# -*- coding: utf-8 -*-
"""Fork rules that sit on top of upstream's provider/model-card layer.

Each of these went quiet at least once when upstream reshaped the code
around it (v2.3.0: per-provider catalog shards, the model pool, the
relocated Anthropic adapter, the cumulative media budget), so they are
pinned here rather than next to the code they happen to live in today.
"""
import pytest

from agentscope.model import AnthropicChatModel

from qwenpaw.providers import model_catalog
from qwenpaw.providers.adapters.anthropic import resolve_request_parameters
from qwenpaw.providers.capping_formatter import (
    MAX_TOTAL_INLINE_MEDIA_BYTES,
    _CappingAnthropicFormatter,
    _CappingOpenAIFormatter,
)
from qwenpaw.providers.openai_provider import OpenAIProvider
from qwenpaw.providers.provider import FORK_BUILTIN_PROVIDER_IDS, ModelInfo
from qwenpaw.providers.provider_catalog import (
    BUILTIN_PROVIDER_CATALOG_KEYS,
    BUILTIN_PROVIDERS,
)

_FORK_PROVIDERS = [
    provider
    for provider in BUILTIN_PROVIDERS
    if provider.id in FORK_BUILTIN_PROVIDER_IDS
]


def test_every_fork_provider_is_registered():
    assert {provider.id for provider in _FORK_PROVIDERS} == set(
        FORK_BUILTIN_PROVIDER_IDS,
    )


@pytest.mark.parametrize(
    "provider",
    _FORK_PROVIDERS,
    ids=lambda provider: provider.id,
)
async def test_fork_builtin_models_stay_in_model_pickers(provider):
    """Upstream lists a built-in provider's models only once the user has
    picked them from the pool; the fork's lists have no pool behind them."""
    builtin_ids = [model.id for model in provider.models]

    assert [model.id for model in provider.configured_models()] == builtin_ids
    info = await provider.get_info(include_candidates=False)
    assert [model.id for model in info.models] == builtin_ids


def test_fork_providers_are_left_out_of_the_catalog_refresh():
    assert not FORK_BUILTIN_PROVIDER_IDS & set(BUILTIN_PROVIDER_CATALOG_KEYS)


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5",
        "claude-opus-5",
    ],
)
def test_disable_thinking_steers_effort_only_models_by_effort(model):
    """``thinking: disabled`` is a 400 on these; the API-key path has to
    translate the flag the same way the OAuth path does."""
    params = resolve_request_parameters(
        AnthropicChatModel.Parameters(max_tokens=1024, thinking_enable=True),
        {"disable_thinking": True, "output_config": {"format": "x"}},
        model,
    )

    assert params["thinking"] == {"type": "adaptive"}
    assert params["output_config"] == {"format": "x", "effort": "low"}
    assert "disable_thinking" not in params


@pytest.mark.parametrize("model", ["claude-opus-4-8", "MiniMax-M3", None])
def test_disable_thinking_still_disables_where_that_is_accepted(model):
    params = resolve_request_parameters(
        AnthropicChatModel.Parameters(max_tokens=1024),
        {"disable_thinking": True},
        model,
    )

    assert params["thinking"] == {"type": "disabled"}
    assert "output_config" not in params


@pytest.mark.parametrize(
    "formatter_class",
    [_CappingOpenAIFormatter, _CappingAnthropicFormatter],
)
def test_explicit_request_media_budget_outranks_the_cumulative_default(
    formatter_class,
):
    """A provider that sets ``max_request_media_bytes`` gets that budget
    (enforced before formatting), not upstream's 8 MiB / 4x default on
    top of it.  A provider that sets nothing keeps upstream's default."""
    default = formatter_class()
    budgeted = formatter_class(max_request_media_bytes=90_000_000)
    both = formatter_class(
        max_request_media_bytes=90_000_000,
        max_total_bytes=5_000_000,
    )

    assert default.max_total_bytes == MAX_TOTAL_INLINE_MEDIA_BYTES
    assert budgeted.max_total_bytes == 0
    assert both.max_total_bytes == 5_000_000
    # ``model_factory`` rebuilds the formatter from its dump.
    assert formatter_class(**budgeted.model_dump()).max_total_bytes == 0


def _gateway(*, is_custom: bool) -> OpenAIProvider:
    return OpenAIProvider(
        id="gw",
        name="gw",
        base_url="http://127.0.0.1:9/v1",
        api_key="k",
        is_custom=is_custom,
        extra_models=[ModelInfo(id="some-model", name="some-model")],
    )


def test_custom_gateway_still_asks_for_no_thinking_on_cheap_calls():
    """Upstream sends nothing when a model card declares no thinking
    control; a custom gateway's models never have a card."""
    model = _gateway(is_custom=True).get_chat_model_instance("some-model")
    call_kwargs = {"disable_thinking": True}

    model._consume_disable_thinking(call_kwargs)

    assert call_kwargs == {
        "extra_body": {
            "enable_thinking": False,
            "thinking": {"type": "disabled"},
        },
    }


def test_builtin_service_without_a_card_sends_no_guessed_flags():
    model = _gateway(is_custom=False).get_chat_model_instance("some-model")
    call_kwargs = {"disable_thinking": True}

    model._consume_disable_thinking(call_kwargs)

    assert call_kwargs == {}


@pytest.mark.parametrize(
    "catalog_key",
    sorted(model_catalog._FORK_MODEL_OVERRIDES),
)
def test_fork_capability_corrections_reach_the_catalog(catalog_key):
    """The override keys are catalog keys; when upstream renamed those
    (constant names -> provider ids) the corrections silently stopped."""
    overrides = model_catalog._FORK_MODEL_OVERRIDES[catalog_key]
    listed = {
        model.id: model
        for model in model_catalog.load_model_catalog(
            provider_ids=(catalog_key,),
        ).get(catalog_key, [])
    }
    assert listed, f"catalog key {catalog_key!r} no longer exists"

    corrected = [model_id for model_id in overrides if model_id in listed]
    assert corrected, f"no corrected model is listed under {catalog_key!r}"
    for model_id in corrected:
        for field, value in overrides[model_id].items():
            assert getattr(listed[model_id], field) == value

    # Cards resolved straight from the documents get them as well.
    cards = {
        model.id: model
        for document, source in model_catalog.catalog_documents(
            (catalog_key,),
        )
        if source != "user"
        for model in document.providers[catalog_key].models
    }
    for model_id in corrected:
        for field, value in overrides[model_id].items():
            assert getattr(cards[model_id], field) == value
