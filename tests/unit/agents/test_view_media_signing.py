# -*- coding: utf-8 -*-
"""Tests for the media-server signed-URL path in view_image/view_video.

Local media files are promoted to signed URLs so URL-capable providers
fetch them directly; ``file://`` + base64 inlining stays as the
fallback when signing is unavailable or would yield a loopback URL.
"""
import pytest

from qwenpaw.agents.tools import view_media as vm


@pytest.mark.asyncio
async def test_signed_url_used_when_public(monkeypatch):
    async def fake_resolve(path):
        return "https://media.example.com/media?t=abc&exp=1&sig=x"

    monkeypatch.setattr(
        "qwenpaw.app.channels.media_utils.resolve_media_url",
        fake_resolve,
    )
    url = await vm._resolve_signed_media_url("/tmp/pic.png")
    assert url == "https://media.example.com/media?t=abc&exp=1&sig=x"


@pytest.mark.asyncio
async def test_loopback_signed_url_rejected(monkeypatch):
    async def fake_resolve(path):
        return "http://127.0.0.1:8089/media?t=abc&exp=1&sig=x"

    monkeypatch.setattr(
        "qwenpaw.app.channels.media_utils.resolve_media_url",
        fake_resolve,
    )
    assert await vm._resolve_signed_media_url("/tmp/pic.png") is None


@pytest.mark.asyncio
async def test_raw_path_fallback_rejected(monkeypatch):
    async def fake_resolve(path):
        return path  # media server unreachable → raw path passthrough

    monkeypatch.setattr(
        "qwenpaw.app.channels.media_utils.resolve_media_url",
        fake_resolve,
    )
    assert await vm._resolve_signed_media_url("/tmp/pic.png") is None


@pytest.mark.asyncio
async def test_resolver_exception_returns_none(monkeypatch):
    async def fake_resolve(path):
        raise RuntimeError("server down")

    monkeypatch.setattr(
        "qwenpaw.app.channels.media_utils.resolve_media_url",
        fake_resolve,
    )
    assert await vm._resolve_signed_media_url("/tmp/pic.png") is None


def test_media_data_block_type_override():
    block = vm._media_data_block(
        "https://media.example.com/media?t=abc",
        "image",
        media_type="image/png",
    )
    assert block.source.media_type == "image/png"


def test_media_data_block_wildcard_when_unknown():
    block = vm._media_data_block(
        "https://media.example.com/media?t=abc",
        "video",
    )
    assert block.source.media_type == "video/*"


@pytest.mark.asyncio
async def test_view_image_prefers_signed_url(tmp_path, monkeypatch):
    from PIL import Image

    img = tmp_path / "shot.png"
    Image.new("RGB", (1, 1), color="red").save(img)

    monkeypatch.setattr(vm, "_check_multimodal_support", lambda *a, **k: True)

    async def fake_signed(path):
        assert path == str(img)
        return "https://media.example.com/media?t=tok&exp=9&sig=s"

    monkeypatch.setattr(vm, "_resolve_signed_media_url", fake_signed)

    chunk = await vm.view_image(str(img))

    data_block = chunk.content[0]
    assert str(data_block.source.url) == (
        "https://media.example.com/media?t=tok&exp=9&sig=s"
    )
    assert data_block.source.media_type == "image/png"


@pytest.mark.asyncio
async def test_view_image_falls_back_to_file_url(tmp_path, monkeypatch):
    from PIL import Image

    img = tmp_path / "shot.png"
    Image.new("RGB", (1, 1), color="red").save(img)

    monkeypatch.setattr(vm, "_check_multimodal_support", lambda *a, **k: True)

    async def fake_signed(path):
        return None

    monkeypatch.setattr(vm, "_resolve_signed_media_url", fake_signed)

    chunk = await vm.view_image(str(img))

    data_block = chunk.content[0]
    # v2.1.0 freezes local images to base64 when no signed URL is available.
    assert data_block.source.type == "base64"


@pytest.mark.asyncio
async def test_view_video_prefers_signed_url(tmp_path, monkeypatch):
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"0000")

    monkeypatch.setattr(vm, "_check_multimodal_support", lambda *a, **k: True)

    async def fake_signed(path):
        return "https://media.example.com/media?t=v1&exp=9&sig=s"

    monkeypatch.setattr(vm, "_resolve_signed_media_url", fake_signed)

    chunk = await vm.view_video(str(vid))

    data_block = chunk.content[0]
    assert str(data_block.source.url) == (
        "https://media.example.com/media?t=v1&exp=9&sig=s"
    )
    assert data_block.source.media_type == "video/mp4"
