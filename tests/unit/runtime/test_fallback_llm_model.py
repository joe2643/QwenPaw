# -*- coding: utf-8 -*-
"""Tests for the per-agent fallback LLM wiring."""
from types import SimpleNamespace

from qwenpaw.config.config import AgentProfileConfig, ModelSlotConfig
from qwenpaw.runtime.builder import AgentBuilder


def _builder():
    return AgentBuilder(app_services=None)


def _agent_config(active=None, fallback=None):
    return SimpleNamespace(
        id="test-agent",
        active_model=active,
        fallback_llm_model=fallback,
    )


def test_no_slot_returns_none():
    cfg = _agent_config(fallback=None)
    assert _builder().build_fallback_model_config(cfg) is None


def test_empty_slot_returns_none():
    cfg = _agent_config(fallback=ModelSlotConfig(provider_id="", model=""))
    assert _builder().build_fallback_model_config(cfg) is None


def test_same_as_active_is_ignored():
    slot = ModelSlotConfig(provider_id="p1", model="m1")
    cfg = _agent_config(
        active=ModelSlotConfig(provider_id="p1", model="m1"),
        fallback=slot,
    )
    assert _builder().build_fallback_model_config(cfg) is None


def test_unbuildable_slot_degrades_to_none():
    # Provider does not exist — the factory raises, the builder must
    # swallow it and continue without a fallback rather than failing
    # the whole agent build.
    cfg = _agent_config(
        active=ModelSlotConfig(provider_id="p1", model="m1"),
        fallback=ModelSlotConfig(
            provider_id="no-such-provider",
            model="no-such-model",
        ),
    )
    assert _builder().build_fallback_model_config(cfg) is None


def test_agent_profile_config_round_trips_fallback_llm():
    cfg = AgentProfileConfig(
        id="a1",
        name="A1",
        fallback_llm_model=ModelSlotConfig(
            provider_id="glm",
            model="glm-5.2",
        ),
    )
    dumped = cfg.model_dump()
    restored = AgentProfileConfig(**dumped)
    assert restored.fallback_llm_model is not None
    assert restored.fallback_llm_model.provider_id == "glm"
    assert restored.fallback_llm_model.model == "glm-5.2"


def test_agent_profile_config_defaults_to_none():
    cfg = AgentProfileConfig(id="a1", name="A1")
    assert cfg.fallback_llm_model is None
