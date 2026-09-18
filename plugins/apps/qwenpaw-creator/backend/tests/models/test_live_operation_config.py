# -*- coding: utf-8 -*-
# pylint: disable=protected-access
from models import config


def test_live_operation_defaults_off(tmp_path, monkeypatch):
    config_path = tmp_path / "missing-model-config.json"
    monkeypatch.setenv("CREATOR_MODEL_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("CREATOR_LIVE_OPERATION_ENABLED", raising=False)
    monkeypatch.delenv("CREATOR_COMPUTER_USE_ENABLED", raising=False)
    monkeypatch.delenv("LIVE_OPERATION_ENABLED", raising=False)
    monkeypatch.delenv("COMPUTER_USE_ENABLED", raising=False)
    config._clear_user_config_cache()

    try:
        assert config.get_live_operation_enabled() is False
        assert config.get_computer_use_enabled() is False
    finally:
        config._clear_user_config_cache()


def test_live_operation_reads_request_tool_config(monkeypatch):
    monkeypatch.delenv("CREATOR_LIVE_OPERATION_ENABLED", raising=False)
    monkeypatch.delenv("CREATOR_COMPUTER_USE_ENABLED", raising=False)
    token = config.set_request_tool_configs(
        {
            config.CREATOR_LIVE_OPERATION_CONFIG_TOOL: {
                "enabled": "true",
                "computer_use_enabled": "false",
            },
        },
    )

    try:
        assert config.get_live_operation_enabled() is True
        assert config.get_computer_use_enabled() is False
    finally:
        config.reset_request_tool_configs(token)

