# -*- coding: utf-8 -*-
# flake8: noqa: E501
# pylint: disable=protected-access

from __future__ import annotations

import asyncio

import pytest

from models import config as model_config
from models import video_model
from models.video_capabilities import (
    is_happyhorse_model,
    video_model_prompt_guidance,
)
from utils.exceptions import ModelError


class _FakeResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"output": {"task_id": "task-hh-1"}}


class _FakeAsyncClient:
    def __init__(self, captured: dict):
        self._captured = captured

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def post(self, url, headers=None, json=None) -> _FakeResponse:
        self._captured["url"] = url
        self._captured["headers"] = headers
        self._captured["body"] = json
        return _FakeResponse()


def _bind_happyhorse(monkeypatch, captured: dict | None = None) -> None:
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "happyhorse-1.1-r2v",
    )
    monkeypatch.setattr(model_config, "get_video_backend", lambda: "wan")
    monkeypatch.setattr(model_config, "get_video_api_key", lambda: "sk-test")
    monkeypatch.setattr(
        model_config,
        "get_video_submit_url",
        lambda: "https://bailian.example/api/v1/services/aigc/video-generation/video-synthesis",
    )
    monkeypatch.setattr(model_config, "get_video_submit_timeout", lambda: 5)

    async def fake_resolve(url: str, backend: str):
        assert backend == "wan"
        return f"oss://dashscope-instant/{url.rsplit('/', 1)[-1]}", "image"

    monkeypatch.setattr(
        video_model,
        "_resolve_reference_media_url",
        fake_resolve,
    )
    if captured is not None:
        monkeypatch.setattr(
            video_model.httpx,
            "AsyncClient",
            lambda timeout: _FakeAsyncClient(captured),
        )


def test_happyhorse_models_route_to_wan_backend(monkeypatch) -> None:
    token = model_config.set_request_tool_configs({})
    try:
        for model in ("happyhorse-1.1-r2v", "HappyHorse-1.0-R2V"):
            monkeypatch.setattr(
                model_config,
                "get_video_model_name",
                lambda value=model: value,
            )
            monkeypatch.setattr(
                model_config,
                "get_video_base_url",
                lambda: "https://dashscope.aliyuncs.com/api/v1",
            )
            assert model_config.get_video_backend() == "wan"
    finally:
        model_config.reset_request_tool_configs(token)


def test_is_happyhorse_model_matches_prefix_case_insensitively() -> None:
    assert is_happyhorse_model("happyhorse-1.1-r2v")
    assert is_happyhorse_model(" HappyHorse-1.0-r2v ")
    assert not is_happyhorse_model("wan2.7-r2v")
    assert not is_happyhorse_model("")


def test_happyhorse_submit_body_omits_prompt_extend(monkeypatch) -> None:
    captured: dict = {}
    _bind_happyhorse(monkeypatch, captured)

    task_id = asyncio.run(
        video_model.submit_video_task(
            "[Image 1]中的角色向前走",
            reference_image_url="/generated/storyboard.png",
            reference_image_url_list=["/generated/anchor.png"],
            ratio="16:9",
            duration=5,
            resolution="720p",
        ),
    )

    assert task_id == "task-hh-1"
    body = captured["body"]
    assert body["model"] == "happyhorse-1.1-r2v"
    assert "prompt_extend" not in body["parameters"]
    assert body["parameters"]["resolution"] == "720P"
    assert body["parameters"]["duration"] == 5
    # Without an explicit watermark argument, no provider watermark is added.
    assert body["parameters"]["watermark"] is False
    assert [item["type"] for item in body["input"]["media"]] == [
        "reference_image",
        "reference_image",
    ]
    assert captured["headers"]["X-DashScope-Async"] == "enable"


def test_wan_submit_body_keeps_prompt_extend(monkeypatch) -> None:
    captured: dict = {}
    _bind_happyhorse(monkeypatch, captured)
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "wan2.7-r2v",
    )

    asyncio.run(
        video_model.submit_video_task(
            "角色向前走",
            reference_image_url="/generated/storyboard.png",
            ratio="16:9",
            duration=5,
            resolution="720p",
        ),
    )

    assert captured["body"]["parameters"]["prompt_extend"] is False


def test_wan_public_reference_url_passes_through_without_temp_upload(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "happyhorse-1.1-r2v",
    )
    observed = {}

    def fake_validate(url: str) -> str:
        observed["validated"] = url
        return "https://media.example.test/reference.png"

    monkeypatch.setattr(
        video_model,
        "validate_public_remote_url",
        fake_validate,
        raising=False,
    )

    def fail_download(*_args, **_kwargs):
        raise AssertionError("public URLs must not be downloaded")

    async def fail_temp_upload(*_args, **_kwargs):
        raise AssertionError("public URLs must not use DashScope temp upload")

    monkeypatch.setattr(
        video_model,
        "safe_download_to_file",
        fail_download,
        raising=False,
    )
    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fail_temp_upload,
    )

    resolved, kind = asyncio.run(
        video_model._resolve_reference_media_url(
            "https://media.example.test/reference.png#frag",
            "wan",
        ),
    )

    assert resolved == "https://media.example.test/reference.png"
    assert kind == "image"
    assert observed["validated"] == "https://media.example.test/reference.png#frag"


def test_happyhorse_generated_reference_prefers_creator_oss_public_url(
    tmp_path,
    monkeypatch,
) -> None:
    reference = tmp_path / "storyboard.png"
    reference.write_bytes(b"png")
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "happyhorse-1.1-r2v",
    )
    monkeypatch.setattr(
        video_model,
        "media_path_from_url",
        lambda _url: reference,
    )
    monkeypatch.setattr(
        video_model,
        "creator_oss_readiness",
        lambda: {"status": "ready", "blockers": []},
        raising=False,
    )
    monkeypatch.setattr(
        video_model,
        "validate_public_remote_url",
        lambda url: url,
    )
    observed = {}

    async def fake_creator_oss_upload(path, filename, backend):
        observed["upload"] = {
            "path": path,
            "filename": filename,
            "backend": backend,
        }
        return "https://media.example.test/wan_media/storyboard.png"

    async def fail_temp_upload(*_args, **_kwargs):
        raise AssertionError(
            "creator_media_oss should avoid DashScope temp upload",
        )

    monkeypatch.setattr(
        video_model,
        "upload_local_reference_media_to_creator_oss",
        fake_creator_oss_upload,
        raising=False,
    )
    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fail_temp_upload,
    )

    resolved, kind = asyncio.run(
        video_model._resolve_reference_media_url(
            "/generated/projects/project-1/task-work/task-1/storyboard.png",
            "wan",
        ),
    )

    assert resolved == "https://media.example.test/wan_media/storyboard.png"
    assert kind == "image"
    assert observed["upload"] == {
        "path": reference,
        "filename": "storyboard.png",
        "backend": "wan",
    }


def test_happyhorse_generated_reference_uses_public_media_server_url(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "happyhorse-1.1-r2v",
    )
    monkeypatch.setattr(
        model_config,
        "get_creator_public_media_base_url",
        lambda: "https://creator.example.test/api/qwenpaw-creator",
        raising=False,
    )
    monkeypatch.setattr(
        video_model,
        "validate_public_remote_url",
        lambda url: url,
    )
    monkeypatch.setattr(
        video_model,
        "creator_oss_readiness",
        lambda: {"status": "absent", "blockers": []},
        raising=False,
    )

    async def fail_temp_upload(*_args, **_kwargs):
        raise AssertionError("public media server should avoid temp upload")

    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fail_temp_upload,
    )

    resolved, kind = asyncio.run(
        video_model._resolve_reference_media_url(
            "/generated/projects/project-1/task-work/task-1/storyboard.png",
            "wan",
        ),
    )

    assert (
        resolved
        == "https://creator.example.test/api/qwenpaw-creator/generated/projects/project-1/task-work/task-1/storyboard.png"
    )
    assert kind == "image"


def test_token_plan_generated_reference_requires_public_transport(
    tmp_path,
    monkeypatch,
) -> None:
    reference = tmp_path / "storyboard.png"
    reference.write_bytes(b"png")
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "happyhorse-1.1",
    )
    monkeypatch.setattr(
        model_config,
        "get_video_base_url",
        lambda: "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1",
    )
    monkeypatch.setattr(model_config, "get_video_api_key", lambda: "sk-sp-test")
    monkeypatch.setattr(
        model_config,
        "get_creator_public_media_base_url",
        lambda: "",
        raising=False,
    )
    monkeypatch.setattr(
        video_model,
        "media_path_from_url",
        lambda _url: reference,
    )
    monkeypatch.setattr(
        video_model,
        "creator_oss_readiness",
        lambda: {
            "status": "absent",
            "blockers": [
                "creator_media_oss.access_key_id or OSS_ACCESS_KEY_ID is required",
            ],
        },
        raising=False,
    )

    async def fail_temp_upload(*_args, **_kwargs):
        raise AssertionError("Token Plan must not use DashScope temp upload")

    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fail_temp_upload,
    )

    with pytest.raises(ModelError, match="Token Plan.*public media"):
        asyncio.run(
            video_model._resolve_reference_media_url(
                "/generated/projects/project-1/task-work/task-1/storyboard.png",
                "wan",
            ),
        )


def test_happyhorse_rejects_video_reference(monkeypatch) -> None:
    _bind_happyhorse(monkeypatch)

    async def fake_resolve(url: str, backend: str):
        del url, backend
        return "oss://dashscope-instant/clip.mp4", "video"

    monkeypatch.setattr(
        video_model,
        "_resolve_reference_media_url",
        fake_resolve,
    )

    with pytest.raises(ModelError, match="only accepts image references"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                reference_image_url="/generated/clip.mp4",
                ratio="16:9",
                duration=5,
                resolution="720P",
            ),
        )


def test_happyhorse_requires_one_to_nine_references(monkeypatch) -> None:
    _bind_happyhorse(monkeypatch)

    with pytest.raises(ModelError, match="at least 1 reference image"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                ratio="16:9",
                duration=5,
                resolution="720P",
            ),
        )

    too_many = [f"/generated/ref-{index}.png" for index in range(10)]
    with pytest.raises(ModelError, match="at most 9"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                reference_image_url_list=too_many,
                ratio="16:9",
                duration=5,
                resolution="720P",
            ),
        )


def test_happyhorse_validates_resolution_ratio_and_duration(
    monkeypatch,
) -> None:
    _bind_happyhorse(monkeypatch)

    with pytest.raises(ModelError, match="resolution must be one of"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                reference_image_url="/generated/ref.png",
                ratio="16:9",
                duration=5,
                resolution="480P",
            ),
        )

    with pytest.raises(ModelError, match="ratio must be one of"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                reference_image_url="/generated/ref.png",
                ratio="auto",
                duration=5,
                resolution="720P",
            ),
        )

    with pytest.raises(ModelError, match="duration must be an integer"):
        asyncio.run(
            video_model.submit_video_task(
                "prompt",
                reference_image_url="/generated/ref.png",
                ratio="16:9",
                duration=2,
                resolution="720P",
            ),
        )


def test_prompt_guidance_is_model_aware() -> None:
    happyhorse = video_model_prompt_guidance("happyhorse-1.1-r2v")
    assert "[Image N]" in happyhorse
    assert "[Image 1]" in happyhorse
    assert "1–9 张图片" in happyhorse

    generic = video_model_prompt_guidance("wan2.7-r2v")
    assert "[Image N]" not in generic
    assert "wan2.7-r2v" in generic
