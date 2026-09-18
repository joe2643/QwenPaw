# -*- coding: utf-8 -*-
"""Connectivity probes must stay zero-cost for non-chat models.

Submitting real tasks (ASR transcription, video synthesis) as a
connectivity "ping" is billable and is rejected by the DashScope
gateway with HTTP 403 "current user api does not support asynchronous
calls"; probes therefore use free read-only official APIs instead.
"""
from __future__ import annotations

import asyncio
import os

from api.model_routes import _probe_payload
from api.model_routes import test_model_connection as run_model_connection_test
from schemas.models import ModelConnectionTestRequest


def _request(**overrides) -> ModelConnectionTestRequest:
    payload = {
        "type": "asr",
        "base_url": "https://dashscope.aliyuncs.com/api/v1",
        "api_key": "sk-test",
        "model_name": "fun-asr",
        "protocol": "DashScope Fun-ASR",
        "provider": "fun-asr",
    }
    payload.update(overrides)
    return ModelConnectionTestRequest(**payload)


def test_fun_asr_probe_uses_dashscope_upload_policy() -> None:
    url, headers, payload = _probe_payload(_request())

    assert url == "https://dashscope.aliyuncs.com/api/v1/uploads"
    assert payload == {
        "_get_probe": True,
        "action": "getPolicy",
        "model": "fun-asr",
    }
    assert "X-DashScope-Async" not in headers


def test_whisper_probe_reads_model_metadata() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            base_url="https://api.openai.com/v1",
            model_name="whisper-1",
            protocol="OpenAI Whisper",
            provider="whisper",
        ),
    )

    assert url == "https://api.openai.com/v1/models/whisper-1"
    assert payload == {"_get_probe": True}


def test_dashscope_video_probe_uses_upload_policy() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="video",
            model_name="wan2.7-r2v-flash",
            protocol="DashScope（百炼）",
            provider=None,
        ),
    )

    assert url == "https://dashscope.aliyuncs.com/api/v1/uploads"
    assert payload["model"] == "wan2.7-r2v-flash"
    assert payload["_get_probe"] is True


def test_dashscope_happyhorse_base_video_probe_uses_concrete_t2v_model_name() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="video",
            model_name="happyhorse-1.1",
            protocol="DashScope（百炼）",
            provider=None,
        ),
    )

    assert url == "https://dashscope.aliyuncs.com/api/v1/uploads"
    assert payload["model"] == "happyhorse-1.1-t2v"
    assert payload["_get_probe"] is True


def test_token_plan_happyhorse_video_probe_uses_model_listing() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="video",
            base_url=(
                "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1"
            ),
            model_name="happyhorse-1.1",
            protocol="Aliyun Token Plan",
            provider=None,
        ),
    )

    assert url == (
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
        "compatible-mode/v1/models"
    )
    assert payload == {"_get_probe": True}


def test_volcano_video_probe_lists_tasks_read_only() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="video",
            base_url="https://ark.cn-beijing.volces.com",
            model_name="doubao-seedance-2-0",
            protocol="Volcano Engine（火山引擎）",
            provider=None,
        ),
    )

    assert url == (
        "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
    )
    assert payload == {"_get_probe": True, "page_size": 1}


def test_dashscope_image_probe_uses_upload_policy() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="image",
            model_name="qwen-image-plus",
            protocol="DashScope（百炼）",
            provider=None,
        ),
    )

    assert url == "https://dashscope.aliyuncs.com/api/v1/uploads"
    assert payload["model"] == "qwen-image-plus"


def test_token_plan_qwen_image_probe_uses_model_listing() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="image",
            base_url=(
                "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
                "compatible-mode/v1"
            ),
            model_name="qwen-image-3.0-pro",
            protocol="Aliyun Token Plan",
            provider=None,
        ),
    )

    assert url == (
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/"
        "compatible-mode/v1/models"
    )
    assert payload == {"_get_probe": True}


def test_openai_image_probe_reads_model_metadata() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="image",
            base_url="https://api.openai.com/v1",
            model_name="gpt-image-1",
            protocol="OpenAI 协议",
            provider=None,
        ),
    )

    assert url == "https://api.openai.com/v1/models/gpt-image-1"
    assert payload == {"_get_probe": True}


def test_grok_image_probe_reads_model_metadata() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="image",
            base_url="https://api.x.ai/v1",
            model_name="grok-imagine-image-2.0",
            protocol="Grok Imagine / xAI",
            provider=None,
        ),
    )

    assert url == "https://api.x.ai/v1/models/grok-imagine-image-2.0"
    assert payload == {"_get_probe": True}


def test_grok_video_probe_reads_model_metadata() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="video",
            base_url="https://api.x.ai/v1",
            model_name="grok-imagine-video-1.5",
            protocol="Grok Imagine / xAI",
            provider=None,
        ),
    )

    assert url == "https://api.x.ai/v1/models/grok-imagine-video-1.5"
    assert payload == {"_get_probe": True}


def test_codex_image2_probe_does_not_require_http_credentials(
    tmp_path,
    monkeypatch,
) -> None:
    script = tmp_path / "gen.sh"
    script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    codex = tmp_path / "codex"
    codex.write_text("#!/usr/bin/env bash\necho codex-cli 0.151.0\n", encoding="utf-8")
    codex.chmod(0o755)
    monkeypatch.setenv("CREATOR_DATA_ROOT", str(tmp_path / "creator-data"))
    monkeypatch.setenv("CODEX_IMAGE2_SCRIPT", str(script))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")

    response = asyncio.run(
        run_model_connection_test(
            _request(
                type="image",
                base_url="",
                api_key="",
                model_name="gpt-image-2",
                protocol="Codex Image 2.0 (OAuth)",
                provider=None,
            ),
        ),
    )

    assert response.ok is True
    assert "Codex CLI" in (response.detail or "")


def test_llm_probe_still_posts_a_chat_ping() -> None:
    url, _headers, payload = _probe_payload(
        _request(
            type="llm",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_name="qwen-plus",
            protocol="OpenAI 协议",
            provider=None,
        ),
    )

    assert url == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    assert "_get_probe" not in payload
    assert payload["model"] == "qwen-plus"
