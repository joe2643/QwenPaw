# -*- coding: utf-8 -*-
"""view_image/view_video delegate to a fallback model when the active
model can't see the media."""
from types import SimpleNamespace

import httpx
import pytest

from qwenpaw.agents.tools import media_fallback as mf


class _Cred:
    def __init__(self, base_url, key):
        self.base_url = base_url
        self.api_key = SimpleNamespace(get_secret_value=lambda: key)


def _model(base_url="https://api.example.com/v1", key="sk-x"):
    return SimpleNamespace(credential=_Cred(base_url, key))


# --- family routing ---------------------------------------------------


def test_openai_compat_family_matches_qwen():
    assert mf._is_openai_compat_family("aliyun-tokenplan-intl") is True
    assert mf._is_openai_compat_family("zhipu-intl-codingplan") is True


def test_openai_compat_family_excludes_gemini_anthropic():
    assert mf._is_openai_compat_family("gemini") is False
    assert mf._is_openai_compat_family("claude-oauth") is False


# --- credential extraction --------------------------------------------


def test_credential_endpoint_reads_base_url_and_key():
    base, key = mf._credential_endpoint(_model())
    assert base == "https://api.example.com/v1"
    assert key == "sk-x"


def test_credential_endpoint_strips_trailing_slash():
    base, _ = mf._credential_endpoint(_model(base_url="https://x.ai/v1/"))
    assert base == "https://x.ai/v1"


# --- wire call --------------------------------------------------------


@pytest.mark.asyncio
async def test_describe_video_posts_video_url_shape(monkeypatch):
    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {"message": {"content": "red then green then blue"}},
                ],
            }

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json, headers):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)

    out = await mf._describe_via_openai_compat(
        media_url="https://media.example.com/v.mp4",
        media_kind="video",
        prompt="what colours?",
        chat_model=_model(),
        model_id="qwen3.6-plus",
    )

    assert out == "red then green then blue"
    part = captured["json"]["messages"][0]["content"][0]
    # single-video files use video_url, NOT the frame-list "video" shape
    assert part["type"] == "video_url"
    assert part["video_url"]["url"] == "https://media.example.com/v.mp4"
    assert captured["headers"]["Authorization"] == "Bearer sk-x"


@pytest.mark.asyncio
async def test_describe_image_posts_image_url_shape(monkeypatch):
    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "a cat"}}]}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json, headers):
            captured["json"] = json
            return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)

    out = await mf._describe_via_openai_compat(
        media_url="https://media.example.com/i.png",
        media_kind="image",
        prompt="what is this?",
        chat_model=_model(),
        model_id="qwen-vl",
    )

    assert out == "a cat"
    assert captured["json"]["messages"][0]["content"][0]["type"] == "image_url"


@pytest.mark.asyncio
async def test_timeout_logs_exception_type(monkeypatch, caplog):
    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **k):
            # httpx.ReadTimeout renders as an empty string — the exact
            # case that made the original log undebuggable.
            raise httpx.ReadTimeout("")

    monkeypatch.setattr(httpx, "AsyncClient", _Client)

    import logging

    with caplog.at_level(logging.WARNING):
        out = await mf._describe_via_openai_compat(
            media_url="https://media.example.com/v.mp4",
            media_kind="video",
            prompt="p",
            chat_model=_model(),
            model_id="qwen3.6-plus",
        )
    assert out is None
    assert "ReadTimeout" in caplog.text


@pytest.mark.asyncio
async def test_non_200_returns_none(monkeypatch):
    class _Resp:
        status_code = 400
        text = "bad request"

        def json(self):
            return {}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **k):
            return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)

    out = await mf._describe_via_openai_compat(
        media_url="https://media.example.com/v.mp4",
        media_kind="video",
        prompt="p",
        chat_model=_model(),
        model_id="m",
    )
    assert out is None


# --- top-level gating -------------------------------------------------


@pytest.mark.asyncio
async def test_bare_local_path_never_delegated():
    out = await mf.describe_media_via_fallback(
        slot_attr="fallback_video_model",
        media_kind="video",
        signed_url="/tmp/local.mp4",  # not http(s)
        prompt="p",
    )
    assert out is None


@pytest.mark.asyncio
async def test_no_configured_fallback_returns_none(monkeypatch):
    monkeypatch.setattr(mf, "_resolve_fallback_model", lambda slot: None)
    out = await mf.describe_media_via_fallback(
        slot_attr="fallback_video_model",
        media_kind="video",
        signed_url="https://media.example.com/v.mp4",
        prompt="p",
    )
    assert out is None


@pytest.mark.asyncio
async def test_routes_openai_compat_provider(monkeypatch):
    monkeypatch.setattr(
        mf,
        "_resolve_fallback_model",
        lambda slot: (_model(), "aliyun-tokenplan-intl", "qwen3.6-plus"),
    )

    async def fake_compat(**kw):
        return "OPENAI_COMPAT_PATH"

    monkeypatch.setattr(mf, "_describe_via_openai_compat", fake_compat)

    out = await mf.describe_media_via_fallback(
        slot_attr="fallback_video_model",
        media_kind="video",
        signed_url="https://media.example.com/v.mp4",
        prompt="p",
    )
    assert out == "OPENAI_COMPAT_PATH"


@pytest.mark.asyncio
async def test_routes_agentscope_for_gemini(monkeypatch):
    monkeypatch.setattr(
        mf,
        "_resolve_fallback_model",
        lambda slot: (_model(), "gemini", "gemini-2.5-pro"),
    )

    async def fake_as(**kw):
        return "AGENTSCOPE_PATH"

    monkeypatch.setattr(mf, "_describe_via_agentscope", fake_as)

    out = await mf.describe_media_via_fallback(
        slot_attr="fallback_video_model",
        media_kind="video",
        signed_url="https://media.example.com/v.mp4",
        prompt="p",
    )
    assert out == "AGENTSCOPE_PATH"
