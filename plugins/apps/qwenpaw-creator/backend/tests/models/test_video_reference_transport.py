# -*- coding: utf-8 -*-
# flake8: noqa: E501
# pylint: disable=protected-access
from __future__ import annotations

import asyncio
import io

import pytest
from PIL import Image

from models import config as model_config
from models import video_model
from utils.exceptions import ModelError


def _png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(output, format="PNG")
    return output.getvalue()


def test_seedance_reference_media_becomes_base64_data_url(
    monkeypatch,
    tmp_path,
) -> None:
    image = tmp_path / "ref.png"
    image.write_bytes(_png_bytes())
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "seedance-2.0",
    )

    url, kind = asyncio.run(
        video_model._resolve_reference_media_url(image.as_uri(), "seedance2"),
    )

    assert url.startswith("data:image/png;base64,")
    assert kind == "image"


def test_seedance_public_reference_video_passes_through(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "seedance-2.0",
    )

    url, kind = asyncio.run(
        video_model._resolve_reference_media_url(
            "https://cdn.test/clip.mp4",
            "seedance2",
        ),
    )

    assert url == "https://cdn.test/clip.mp4"
    assert kind == "video"


def test_seedance_local_reference_video_is_rejected(
    monkeypatch,
    tmp_path,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "seedance-2.0",
    )

    with pytest.raises(ModelError, match="public HTTP\\(S\\) URLs"):
        asyncio.run(
            video_model._resolve_reference_media_url(
                clip.as_uri(),
                "seedance2",
            ),
        )


def test_wan_reference_media_uses_dashscope_temp_upload(
    monkeypatch,
    tmp_path,
) -> None:
    image = tmp_path / "ref.png"
    image.write_bytes(_png_bytes())
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "wan2.7-r2v",
    )
    monkeypatch.setattr(model_config, "get_video_api_key", lambda: "video-key")

    observed = {}

    async def fake_upload(
        path,
        *,
        api_key: str,
        model_name: str,
        media_type: str,
    ) -> str:
        assert path.read_bytes() == _png_bytes()
        observed["call"] = (path.name, api_key, model_name, media_type)
        return "oss://dashscope-instant/ref.png"

    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fake_upload,
    )

    url, kind = asyncio.run(
        video_model._resolve_reference_media_url(image.as_uri(), "wan"),
    )

    assert url == "oss://dashscope-instant/ref.png"
    assert kind == "image"
    assert observed["call"] == (
        "ref.png",
        "video-key",
        "wan2.7-r2v",
        "image/png",
    )


def test_wan_local_reference_video_uploads_and_keeps_video_kind(
    monkeypatch,
    tmp_path,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "wan2.7-r2v",
    )
    monkeypatch.setattr(model_config, "get_video_api_key", lambda: "video-key")

    async def fake_upload(path, *, api_key, model_name, media_type):
        del path, api_key, model_name, media_type
        return "oss://dashscope-instant/clip.mp4"

    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fake_upload,
    )

    url, kind = asyncio.run(
        video_model._resolve_reference_media_url(clip.as_uri(), "wan"),
    )

    assert url == "oss://dashscope-instant/clip.mp4"
    assert kind == "video"


def test_wan_remote_reference_passes_public_url_through(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_config,
        "get_video_model_name",
        lambda: "wan2.7-r2v",
    )
    monkeypatch.setattr(model_config, "get_video_api_key", lambda: "video-key")
    observed = {}

    def fake_validate(url):
        observed["validated"] = url
        return "https://public.example/remote.mp4"

    async def fail_upload(*_args, **_kwargs):
        raise AssertionError("public Wan references must pass through")

    monkeypatch.setattr(video_model, "validate_public_remote_url", fake_validate)
    monkeypatch.setattr(
        video_model,
        "upload_local_file_to_dashscope_temp",
        fail_upload,
    )

    url, kind = asyncio.run(
        video_model._resolve_reference_media_url(
            "https://public.example/remote.mp4",
            "wan",
        ),
    )

    assert url == "https://public.example/remote.mp4"
    assert kind == "video"
    assert observed["validated"] == "https://public.example/remote.mp4"
