# -*- coding: utf-8 -*-
# pylint: disable=protected-access
from models import config


def test_text_protocol_defaults_to_openai_compatible(tmp_path, monkeypatch):
    """An unset protocol is the empty label, which every classifier treats
    as the keyless-capable OpenAI-compatible transport."""
    config_path = tmp_path / "missing-model-config.json"
    monkeypatch.setenv("CREATOR_MODEL_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("TEXT_PROTOCOL", raising=False)
    config._clear_user_config_cache()

    try:
        protocol = config.get_text_protocol()
        assert protocol == ""
        assert config.is_anthropic_protocol(protocol) is False
        assert config.is_gemini_protocol(protocol) is False
        assert config.protocol_requires_api_key(protocol) is False
        assert config.protocol_requires_api_key("OpenAI-Compatible") is False
        assert (
            config.chat_url_for("https://gateway.example.test/v1", protocol)
            == "https://gateway.example.test/v1/chat/completions"
        )
    finally:
        config._clear_user_config_cache()


def test_protocol_classifiers_cover_anthropic_minimax_and_gemini():
    assert config.is_anthropic_protocol("Anthropic Messages") is True
    assert config.is_anthropic_protocol("MiniMax") is True
    assert config.is_gemini_protocol("Google Gemini") is True
    assert config.protocol_requires_api_key("Anthropic Messages") is True
    assert config.protocol_requires_api_key("Google Gemini") is True


def test_chat_url_for_protocols():
    assert (
        config.chat_url_for(
            "https://gateway.example.test/v1",
            "OpenAI-Compatible",
            "qwen",
        )
        == "https://gateway.example.test/v1/chat/completions"
    )
    assert (
        config.chat_url_for(
            "https://anthropic.example.test",
            "Anthropic Messages",
            "claude",
        )
        == "https://anthropic.example.test/v1/messages"
    )
    assert (
        config.chat_url_for(
            "https://generativelanguage.googleapis.com",
            "Google Gemini",
            "gemini-3-pro",
        )
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-pro:generateContent"
    )


def test_text_protocol_reads_request_tool_config():
    token = config.set_request_tool_configs(
        {
            config.CREATOR_TEXT_CONFIG_TOOL: {
                "protocol": "Google Gemini",
            },
        },
    )

    try:
        assert config.get_text_protocol() == "Google Gemini"
    finally:
        config.reset_request_tool_configs(token)


def test_vlm_protocol_reuses_text_protocol_when_configured(
    tmp_path,
    monkeypatch,
):
    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        '{"llm":{"enabled":true,"protocol":"Anthropic Messages"},'
        '"vlm":{"use_llm":true}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("CREATOR_MODEL_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("TEXT_PROTOCOL", raising=False)
    monkeypatch.delenv("VLM_PROTOCOL", raising=False)
    config._clear_user_config_cache()

    try:
        assert config.get_vlm_protocol() == "Anthropic Messages"
    finally:
        config._clear_user_config_cache()
