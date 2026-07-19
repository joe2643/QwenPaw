# -*- coding: utf-8 -*-
"""Legacy session rehydration must survive 1.x media blocks.

1.x stored bare filesystem paths in media block ``source.url``; 2.0's
``URLSource.url`` is a pydantic ``AnyUrl``, which rejects bare paths —
one old block used to crash the whole session load with an internal
error (observed live on a view_video-era session, 2026-07-20).
"""
from qwenpaw._compat.message import msg_from_dict


def _legacy_msg(content):
    return {
        "id": "m1",
        "name": "assistant",
        "role": "assistant",
        "content": content,
        "timestamp": "2026-05-01 12:00:00",
    }


def test_bare_path_video_source_coerced_to_file_uri():
    msg = msg_from_dict(
        _legacy_msg(
            [
                {
                    "type": "video",
                    "source": {
                        "type": "url",
                        "url": "/tmp/demo/short-pipeline/out/t1393_raw.mp4",
                    },
                },
            ],
        ),
    )
    block = msg.content[0]
    assert str(block.source.url) == (
        "file:///tmp/demo/short-pipeline/out/t1393_raw.mp4"
    )
    assert block.source.media_type == "video/mp4"


def test_bare_path_inside_tool_result_output():
    msg = msg_from_dict(
        _legacy_msg(
            [
                {
                    "type": "tool_result",
                    "id": "t1",
                    "name": "view_video",
                    "output": [
                        {
                            "type": "video",
                            "source": {
                                "type": "url",
                                "url": "/tmp/clip.mp4",
                            },
                        },
                    ],
                },
            ],
        ),
    )
    tool_block = msg.content[0]
    inner = tool_block.output[0]
    assert str(inner.source.url) == "file:///tmp/clip.mp4"


def test_http_url_passes_through_unchanged():
    msg = msg_from_dict(
        _legacy_msg(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": "https://media.example.com/media?t=abc",
                        "media_type": "image/png",
                    },
                },
            ],
        ),
    )
    assert str(msg.content[0].source.url) == (
        "https://media.example.com/media?t=abc"
    )


def test_unparseable_source_degrades_to_placeholder_not_crash():
    msg = msg_from_dict(
        _legacy_msg(
            [
                {
                    "type": "video",
                    "source": {
                        "type": "url",
                        # relative path — not coercible to file:// URI,
                        # not a valid AnyUrl either
                        "url": "renders/mp4/raw.mp4",
                    },
                },
                {"type": "text", "text": "after the bad block"},
            ],
        ),
    )
    placeholder = msg.content[0]
    assert placeholder.type == "text"
    assert "could not be restored" in placeholder.text
    assert "renders/mp4/raw.mp4" in placeholder.text
    # The rest of the message still loads.
    assert msg.content[1].text == "after the bad block"
