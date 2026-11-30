# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Grok Imagine video backend contract tests.

All HTTP calls are stubbed; no xAI credits are used here.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from models import config as model_config
from models import video_model
from models.video_capabilities import (
    effective_video_model_name,
    validate_video_mode,
    video_backend_key,
    video_model_supported_modes,
)
from utils.exceptions import ModelError

pytestmark = pytest.mark.unit


class _FakeVideoResponse:
    status_code = 200
    text = "{}"

    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.text = json.dumps(payload)

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeVideoClient:
    def __init__(
        self,
        captured: dict,
        *,
        post_payload: dict | None = None,
        get_payload: dict | None = None,
    ) -> None:
        self._captured = captured
        self._post_payload = post_payload or {"request_id": "req-grok-1"}
        self._get_payload = get_payload or {}

    async def __aenter__(self) -> "_FakeVideoClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def post(self, url, headers=None, json=None):  # noqa: A002
        self._captured["post_url"] = url
        self._captured["headers"] = headers
        self._captured["body"] = json
        return _FakeVideoResponse(self._post_payload)

    async def get(self, url, headers=None):
        self._captured["get_url"] = url
        self._captured["get_headers"] = headers
        return _FakeVideoResponse(self._get_payload)


def _bind_grok_video(monkeypatch, captured: dict | None = None, **kwargs):
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: kwargs.get("model", "grok-imagine-video-1.5"),
    )
    monkeypatch.setattr(
        model_config,
        "get_video_backend",
        lambda: "grok_imagine",
    )
    monkeypatch.setattr(model_config, "get_video_api_key", lambda: "sk-xai")
    monkeypatch.setattr(
        model_config,
        "get_video_base_url",
        lambda: "https://api.x.ai/v1",
    )
    monkeypatch.setattr(
        model_config,
        "get_video_submit_url",
        lambda: "https://api.x.ai/v1/videos/generations",
    )
    monkeypatch.setattr(
        model_config,
        "get_video_task_url",
        lambda task_id: f"https://api.x.ai/v1/videos/{task_id}",
    )
    monkeypatch.setattr(model_config, "get_video_submit_timeout", lambda: 5)
    monkeypatch.setattr(model_config, "get_video_status_timeout", lambda: 5)

    async def fake_resolve(url: str, backend: str):
        assert backend == "grok_imagine"
        kind = "video" if url.endswith(".mp4") else "image"
        return f"data:{kind}/mock;base64,cmVm", kind

    monkeypatch.setattr(
        video_model,
        "_resolve_reference_media_url",
        fake_resolve,
    )
    if captured is not None:
        monkeypatch.setattr(
            video_model.httpx,
            "AsyncClient",
            lambda timeout: _FakeVideoClient(captured, **kwargs),
        )


def test_grok_video_backend_key_and_mode_matrix() -> None:
    assert video_backend_key("grok-imagine-video-1.5") == "grok_imagine"
    assert video_model_supported_modes(
        "grok-imagine-video-1.5",
        "grok_imagine",
    ) == {"r2v", "t2v", "i2v", "video_edit"}
    assert (
        validate_video_mode(
            "grok_imagine",
            "grok-imagine-video-1.5",
            "video_edit",
        )
        == "video_edit"
    )
    assert (
        effective_video_model_name(
            "grok-imagine-video-1.5",
            "video_edit",
            "grok_imagine",
        )
        == "grok-imagine-video"
    )


def test_grok_video_config_derives_xai_urls() -> None:
    token = model_config.set_request_tool_configs(
        {
            model_config.CREATOR_VIDEO_CONFIG_TOOL: {
                "protocol": "Grok Imagine / xAI",
                "model": "grok-imagine-video-1.5",
                "base_url": "https://api.x.ai/v1",
                "api_key": "sk-xai",
            },
        },
    )
    try:
        assert model_config.get_video_backend() == "grok_imagine"
        assert model_config.get_video_submit_url() == (
            "https://api.x.ai/v1/videos/generations"
        )
        assert model_config.get_video_task_url("req-grok-1") == (
            "https://api.x.ai/v1/videos/req-grok-1"
        )
    finally:
        model_config.reset_request_tool_configs(token)


def test_grok_t2v_submit_posts_generation_payload(monkeypatch) -> None:
    captured: dict = {}
    _bind_grok_video(monkeypatch, captured)

    task_id = asyncio.run(
        video_model.submit_video_task(
            "a clean tracking shot",
            mode="t2v",
            ratio="9:16",
            duration=10,
            resolution="1080p",
            generate_audio=False,
        ),
    )

    assert task_id == "req-grok-1"
    assert captured["post_url"] == "https://api.x.ai/v1/videos/generations"
    assert captured["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-xai",
    }
    assert captured["body"] == {
        "model": "grok-imagine-video-1.5",
        "prompt": "a clean tracking shot",
        "duration": 10,
        "aspect_ratio": "9:16",
        "resolution": "1080p",
        "generate_audio": False,
    }


def test_grok_r2v_submit_posts_reference_images(monkeypatch) -> None:
    captured: dict = {}
    _bind_grok_video(monkeypatch, captured)

    asyncio.run(
        video_model.submit_video_task(
            "animate these characters",
            mode="r2v",
            reference_image_url="/generated/storyboard.png",
            reference_image_url_list=["/generated/anchor.png"],
            ratio="16:9",
            duration=8,
            resolution="720p",
        ),
    )

    assert captured["body"] == {
        "model": "grok-imagine-video-1.5",
        "prompt": "animate these characters",
        "reference_images": [
            {"url": "data:image/mock;base64,cmVm"},
            {"url": "data:image/mock;base64,cmVm"},
        ],
        "duration": 8,
        "aspect_ratio": "16:9",
        "resolution": "720p",
        "generate_audio": True,
    }


def test_grok_i2v_submit_posts_first_frame(monkeypatch) -> None:
    captured: dict = {}
    _bind_grok_video(monkeypatch, captured)

    asyncio.run(
        video_model.submit_video_task(
            "subtle camera push in",
            mode="i2v",
            first_frame_url="/generated/first.png",
            ratio="3:2",
            duration=6,
            resolution="1080p",
        ),
    )

    assert captured["body"] == {
        "model": "grok-imagine-video-1.5",
        "prompt": "subtle camera push in",
        "image": {"url": "data:image/mock;base64,cmVm"},
        "duration": 6,
        "aspect_ratio": "3:2",
        "resolution": "1080p",
        "generate_audio": True,
    }


def test_grok_video_edit_uses_edit_endpoint_and_model(monkeypatch) -> None:
    captured: dict = {}
    _bind_grok_video(monkeypatch, captured)

    asyncio.run(
        video_model.submit_video_task(
            "add warm sunset lighting",
            mode="video_edit",
            video_url="/generated/source.mp4",
            ratio="16:9",
            duration=10,
            resolution="1080p",
        ),
    )

    assert captured["post_url"] == "https://api.x.ai/v1/videos/edits"
    assert captured["body"] == {
        "model": "grok-imagine-video",
        "prompt": "add warm sunset lighting",
        "video": {"url": "data:video/mock;base64,cmVm"},
    }


def test_grok_r2v_validates_reference_limits(monkeypatch) -> None:
    _bind_grok_video(monkeypatch)
    with pytest.raises(
        ModelError,
        match="requires at least 1 reference image",
    ):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                mode="r2v",
                duration=5,
                resolution="720p",
            ),
        )

    with pytest.raises(ModelError, match="at most 7 reference images"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                mode="r2v",
                reference_image_url_list=[
                    f"/generated/ref-{index}.png" for index in range(8)
                ],
                duration=5,
                resolution="720p",
            ),
        )

    with pytest.raises(ModelError, match="capped at 720p"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                mode="r2v",
                reference_image_url="/generated/ref.png",
                duration=5,
                resolution="1080p",
            ),
        )


def test_grok_status_poll_maps_done_and_failures(monkeypatch) -> None:
    captured: dict = {}
    _bind_grok_video(
        monkeypatch,
        captured,
        get_payload={
            "status": "done",
            "video": {
                "url": "https://video.example/out.mp4",
                "duration": 8,
            },
        },
    )

    assert asyncio.run(video_model.check_task_status("req-grok-1")) == {
        "task_id": "req-grok-1",
        "status": "SUCCEEDED",
        "result_url": "https://video.example/out.mp4",
    }

    _bind_grok_video(
        monkeypatch,
        captured,
        get_payload={
            "status": "failed",
            "error": {"message": "policy denied"},
        },
    )
    assert asyncio.run(video_model.check_task_status("req-grok-2")) == {
        "task_id": "req-grok-2",
        "status": "FAILED",
        "error": "policy denied",
    }
