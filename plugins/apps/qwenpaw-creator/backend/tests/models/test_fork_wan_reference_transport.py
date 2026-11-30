# -*- coding: utf-8 -*-
# flake8: noqa: E501
# pylint: disable=protected-access
"""Local fork: provider-reachable transport for local Wan/HappyHorse references.

Upstream passes public HTTP(S) references through untouched (covered in
``test_video_modes.py``). These tests cover the fork's extra channels for
*local* media: the Creator public ``/generated`` route, the
``creator_media_oss`` bucket, and the actionable Token Plan error (Token Plan
credentials cannot use the DashScope ``/uploads`` temporary channel).
"""

from __future__ import annotations

import asyncio

import pytest

from models import config as model_config
from models import video_model
from utils.exceptions import ModelError

pytestmark = pytest.mark.unit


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
    monkeypatch.setattr(
        model_config,
        "get_video_api_key",
        lambda: "sk-sp-test",
    )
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
