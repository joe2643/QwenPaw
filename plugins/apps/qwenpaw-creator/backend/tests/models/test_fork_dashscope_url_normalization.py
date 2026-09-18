# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Local fork: Token Plan ``compatible-mode`` URLs resolve to the DashScope
``/api/v1`` surface for image and video models.

Upstream moved the surrounding config-resolution coverage into
``test_model_config_resolution.py``; these cases only exercise the fork's
URL normalization and request-scoped DashScope detection.
"""

from __future__ import annotations

import pytest

from models import config
from models import image as image_models

pytestmark = pytest.mark.unit


def test_qwen_image_request_config_selects_dashscope_over_openai_protocol(
    monkeypatch,
) -> None:
    monkeypatch.delenv("IMAGE_MODEL", raising=False)
    token = config.set_request_tool_configs(
        {
            "creator_image_model": {
                "protocol": "Aliyun Token Plan",
                "model": "qwen-image-3.0-pro",
                "base_url": (
                    "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
                    "compatible-mode/v1"
                ),
                "api_key": "sk-sp-test",
            },
        },
    )
    try:
        assert image_models.get_image_backend() == "DASHSCOPE"
        provider = image_models.get_image_model()
        assert provider.generation_url == (
            "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1"
            "/services/aigc/multimodal-generation/generation"
        )
    finally:
        config.reset_request_tool_configs(token)


def test_wan_video_urls_normalize_token_plan_compatible_mode_concat(
    monkeypatch,
) -> None:
    endpoint = (
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
        "compatible-mode/v1"
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1"
    )
    monkeypatch.setattr(config, "get_video_base_url", lambda: endpoint)
    monkeypatch.setattr(config, "get_video_backend", lambda: "wan")
    assert config.get_video_submit_url() == (
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1"
        "/services/aigc/video-generation/video-synthesis"
    )
    assert config.get_video_task_url("task-3") == (
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1/tasks/task-3"
    )
