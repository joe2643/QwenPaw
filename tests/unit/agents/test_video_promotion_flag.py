# -*- coding: utf-8 -*-
"""The promote_tool_result_images flag must survive formatter creation.

agentscope 1.x formatters carried this field; 2.0 dropped it, so pydantic
silently discarded the ``promote_tool_result_images=True`` kwarg set by
``_create_formatter_instance`` — leaving the video-promotion gate
permanently False since the 2.0 merge.  view_video's block then never
reached OpenAI-compat models: the tool result looked loaded, the model
saw nothing.
"""
import asyncio
from types import SimpleNamespace

from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import (
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    URLSource,
)

from qwenpaw.agents.model_factory import _create_formatter_instance


def _make_formatter():
    model = SimpleNamespace(formatter=OpenAIChatFormatter())
    return _create_formatter_instance(model)


def test_promote_flag_survives_pydantic_roundtrip():
    fmt = _make_formatter()
    assert getattr(fmt, "promote_tool_result_images", False) is True


def test_video_block_promoted_into_video_url_message(monkeypatch):
    # The request pipeline consults the ACTIVE model's probed media
    # capability; in the test environment there is no active model, so
    # video would be stripped as unsupported before promotion. Pin the
    # capability to "video-capable" — this test covers the promotion
    # gate, not the capability probe.
    monkeypatch.setattr(
        "qwenpaw.agents.model_factory."
        "_supports_multimodal_for_current_model",
        lambda: True,
    )
    monkeypatch.setattr(
        "qwenpaw.agents.prompt.get_active_model_media_support",
        lambda: {
            "image": True,
            "video": True,
            "audio": True,
            "multimodal": True,
        },
    )
    fmt = _make_formatter()
    msgs = [
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="watch this")],
        ),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(
                    id="tc1",
                    name="view_video",
                    input='{"video_path": "/tmp/x.mp4"}',
                ),
                ToolResultBlock(
                    id="tc1",
                    name="view_video",
                    output=[
                        DataBlock(
                            source=URLSource(
                                url=(
                                    "https://media.example.com/media"
                                    "?t=abc&exp=99999999999&sig=x"
                                ),
                                media_type="video/mp4",
                            ),
                        ),
                        TextBlock(type="text", text="Video loaded: x.mp4"),
                    ],
                ),
            ],
        ),
    ]

    out = asyncio.run(fmt.format(msgs))

    video_urls = [
        part
        for m in out
        for part in (m.get("content") or [])
        if isinstance(part, dict) and part.get("type") == "video_url"
    ]
    assert len(video_urls) == 1
    assert video_urls[0]["video_url"]["url"].startswith(
        "https://media.example.com/media?t=abc",
    )
