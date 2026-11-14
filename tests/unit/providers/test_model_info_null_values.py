# -*- coding: utf-8 -*-
"""A saved model with ``null`` in a field that cannot be None still loads.

Provider files written by an earlier build hold
``effective_max_input_length: null``.  One such value failed the whole
provider file: a custom provider disappeared, and a built-in one came up
with its defaults and was then saved over the user's file.
"""
from qwenpaw.providers.context_windows import DEFAULT_CONTEXT_WINDOW
from qwenpaw.providers.openai_provider import OpenAIProvider
from qwenpaw.providers.provider import ModelInfo


def test_null_for_a_required_number_reads_as_not_set():
    model = ModelInfo.model_validate(
        {
            "id": "m",
            "name": "m",
            "effective_max_input_length": None,
            "automatic_max_input_length": None,
        },
    )

    assert model.effective_max_input_length == DEFAULT_CONTEXT_WINDOW
    assert model.automatic_max_input_length == DEFAULT_CONTEXT_WINDOW


def test_null_stays_null_where_the_field_allows_it():
    model = ModelInfo.model_validate(
        {
            "id": "m",
            "name": "m",
            "context_length_source": None,
            "input_token_limit": None,
            "supports_audio": None,
        },
    )

    assert model.context_length_source is None
    assert model.input_token_limit is None
    assert model.supports_audio is None


def test_a_provider_file_with_such_models_loads():
    provider = OpenAIProvider.model_validate(
        {
            "id": "custom",
            "name": "Custom",
            "is_custom": True,
            "extra_models": [
                {"id": "a", "name": "a", "effective_max_input_length": None},
                {"id": "b", "name": "b", "effective_max_input_length": 5000},
            ],
        },
    )

    assert [model.id for model in provider.extra_models] == ["a", "b"]
    assert provider.extra_models[1].effective_max_input_length == 5000
