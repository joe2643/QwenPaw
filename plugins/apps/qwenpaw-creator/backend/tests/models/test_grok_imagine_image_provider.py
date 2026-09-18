# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Grok Imagine image provider contract tests.

All HTTP calls are stubbed; no xAI credits are used here.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest

from models import config as model_config
from models import image as image_models
from models.image import base as image_base
from utils.exceptions import ModelError
from utils.paths import media_path_from_url, media_task_scope


pytestmark = pytest.mark.unit


_ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAFklEQVR4nGO4I2JDEmIY1TCqYfhqAAAeBCwQ8YdREQAAAABJRU5ErkJggg==",
)


def _large_png() -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"x" * 20000


class _FakeImageResponse:
    status_code = 200
    text = "{}"

    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.text = json.dumps(payload)

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeAsyncClient:
    def __init__(self, captured: dict, response: _FakeImageResponse) -> None:
        self._captured = captured
        self._response = response

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def post(self, url, headers=None, json=None, **kwargs):  # noqa: A002
        self._captured["url"] = url
        self._captured["headers"] = headers
        self._captured["body"] = json
        self._captured["kwargs"] = kwargs
        return self._response


def _bind_grok_image_config(extra: dict | None = None):
    tool_config = {
        "protocol": "Grok Imagine / xAI",
        "model": "grok-imagine-image-2.0",
        "base_url": "https://api.x.ai/v1",
        "api_key": "sk-xai-test",
    }
    if extra:
        tool_config.update(extra)
    return model_config.set_request_tool_configs(
        {model_config.CREATOR_IMAGE_CONFIG_TOOL: tool_config},
    )


def _stub_image_http(monkeypatch, captured: dict) -> None:
    encoded = base64.b64encode(_large_png()).decode("ascii")
    response = _FakeImageResponse(
        {"data": [{"b64_json": encoded, "mime_type": "image/png"}]},
    )
    monkeypatch.setattr(
        image_base.httpx,
        "AsyncClient",
        lambda timeout: _FakeAsyncClient(captured, response),
    )


def test_grok_image_protocol_selects_provider() -> None:
    token = _bind_grok_image_config()
    try:
        assert image_models.get_image_backend() == "GROK_IMAGINE"
        provider = image_models.get_image_model()
        assert provider.backend_name == "grok-imagine"
        assert provider.api_key == "sk-xai-test"
        assert provider.model_name == "grok-imagine-image-2.0"
    finally:
        model_config.reset_request_tool_configs(token)


def test_grok_image_generate_posts_json_and_persists_base64(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREATOR_DATA_ROOT", str(tmp_path / "creator-data"))
    captured: dict = {}
    _stub_image_http(monkeypatch, captured)
    token = _bind_grok_image_config({"resolution": "2k", "quality": "low"})
    try:
        with media_task_scope("task-grok-image"):
            result = asyncio.run(
                image_models.generate_image(
                    "clean product photo",
                    aspect_ratio="9:16",
                ),
            )
    finally:
        model_config.reset_request_tool_configs(token)

    assert captured["url"] == "https://api.x.ai/v1/images/generations"
    assert captured["headers"]["Authorization"] == "Bearer sk-xai-test"
    assert captured["body"] == {
        "model": "grok-imagine-image-2.0",
        "prompt": "clean product photo",
        "n": 1,
        "aspect_ratio": "9:16",
        "resolution": "2k",
        "quality": "low",
        "response_format": "b64_json",
    }
    assert captured["kwargs"] == {}
    generated = media_path_from_url(result)
    assert generated.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_grok_image_edit_inlines_local_references_as_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREATOR_DATA_ROOT", str(tmp_path / "creator-data"))
    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    ref1.write_bytes(_ONE_PIXEL_PNG)
    ref2.write_bytes(_ONE_PIXEL_PNG)
    captured: dict = {}
    _stub_image_http(monkeypatch, captured)
    token = _bind_grok_image_config()
    try:
        with media_task_scope("task-grok-image-edit"):
            asyncio.run(
                image_models.generate_image(
                    "combine both references into one poster",
                    aspect_ratio="3:2",
                    reference_image_urls=[ref1.as_uri(), ref2.as_uri()],
                    mode="edit",
                ),
            )
    finally:
        model_config.reset_request_tool_configs(token)

    assert captured["url"] == "https://api.x.ai/v1/images/edits"
    body = captured["body"]
    assert body["model"] == "grok-imagine-image-2.0"
    assert body["prompt"] == "combine both references into one poster"
    assert body["aspect_ratio"] == "3:2"
    assert body["response_format"] == "b64_json"
    assert "image" not in body
    assert [item["type"] for item in body["images"]] == [
        "image_url",
        "image_url",
    ]
    assert all(
        item["url"].startswith("data:image/png;base64,")
        for item in body["images"]
    )


def test_grok_image_rejects_more_than_three_references(
    tmp_path: Path,
) -> None:
    refs = []
    for index in range(4):
        ref = tmp_path / f"ref{index}.png"
        ref.write_bytes(_ONE_PIXEL_PNG)
        refs.append(ref.as_uri())
    token = _bind_grok_image_config()
    try:
        with pytest.raises(ModelError, match="requires 1-3 reference images"):
            asyncio.run(
                image_models.generate_image(
                    "too many refs",
                    reference_image_urls=refs,
                    mode="edit",
                ),
            )
    finally:
        model_config.reset_request_tool_configs(token)
