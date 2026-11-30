# -*- coding: utf-8 -*-
"""Tests for materialized third-party Agent sessions."""

from pathlib import Path

import pytest
from agentscope.state import AgentState

from qwenpaw.app.chats.session import SafeJSONSession
from qwenpaw.app.chats.utils import agentscope_msg_to_message
from qwenpaw.harnesses.session import HarnessSessionBridge
from qwenpaw.schemas import (
    AgentRequest,
    AgentResponse,
    AudioContent,
    DataContent,
    FileContent,
    ImageContent,
    Message,
    MessageType,
    Role,
    RunStatus,
    TextContent,
    VideoContent,
)


@pytest.mark.asyncio
async def test_bridge_persists_refreshable_reasoning_and_tools(
    tmp_path: Path,
) -> None:
    session = SafeJSONSession(str(tmp_path))
    bridge = HarnessSessionBridge(session)
    request = AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="Fix it")],
            ),
        ],
    )
    reasoning = Message(
        type=MessageType.REASONING,
        role=Role.ASSISTANT,
        status=RunStatus.Completed,
        content=[TextContent(text="Checking")],
    )
    tool_call = Message(
        type=MessageType.PLUGIN_CALL,
        role=Role.ASSISTANT,
        status=RunStatus.Completed,
        content=[
            DataContent(
                data={
                    "call_id": "tool-1",
                    "name": "shell",
                    "arguments": '{"command":"pytest"}',
                },
            ),
        ],
    )
    tool_output = Message(
        type=MessageType.PLUGIN_CALL_OUTPUT,
        role=Role.TOOL,
        status=RunStatus.Completed,
        content=[
            DataContent(
                data={
                    "call_id": "tool-1",
                    "name": "shell",
                    "output": "1 passed",
                },
            ),
        ],
    )
    answer = Message(
        type=MessageType.MESSAGE,
        role=Role.ASSISTANT,
        status=RunStatus.Completed,
        content=[TextContent(text="Done")],
    )
    response = AgentResponse(
        id="response-1",
        output=[reasoning, tool_call, tool_output, answer],
        status=RunStatus.Completed,
    )

    await bridge.append_turn(
        request=request,
        response=response,
        backend="codex",
    )

    persisted = await session.get_session_state_dict(
        "chat-1",
        "user-1",
    )
    state = AgentState.model_validate(persisted["agent"]["state"])
    restored = agentscope_msg_to_message(list(state.context))

    assert [message.type for message in restored] == [
        MessageType.MESSAGE,
        MessageType.REASONING,
        MessageType.PLUGIN_CALL,
        MessageType.PLUGIN_CALL_OUTPUT,
        MessageType.MESSAGE,
    ]
    assert restored[1].content[0].text == "Checking"
    assert restored[3].content[0].data["output"] == "1 passed"


@pytest.mark.asyncio
async def test_bridge_persists_attachment_only_message(
    tmp_path: Path,
) -> None:
    session = SafeJSONSession(str(tmp_path))
    bridge = HarnessSessionBridge(session)
    image_path = tmp_path / "screen.png"
    file_path = tmp_path / "notes.txt"
    audio_path = tmp_path / "voice.mp3"
    video_path = tmp_path / "demo.mp4"
    request = AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[
            Message(
                role=Role.USER,
                content=[
                    ImageContent(image_url=str(image_path)),
                    FileContent(
                        filename="notes.txt",
                        file_url=str(file_path),
                    ),
                    AudioContent(data=str(audio_path), format="mp3"),
                    VideoContent(video_url=str(video_path)),
                ],
            ),
        ],
    )
    response = AgentResponse(
        id="response-1",
        output=[],
        status=RunStatus.Completed,
    )

    await bridge.append_turn(
        request=request,
        response=response,
        backend="codex",
    )

    persisted = await session.get_session_state_dict(
        "chat-1",
        "user-1",
    )
    state = AgentState.model_validate(persisted["agent"]["state"])
    restored = agentscope_msg_to_message(list(state.context))

    assert len(restored) == 1
    assert [content.type for content in restored[0].content] == [
        "image",
        "file",
        "audio",
        "video",
    ]
    assert Path(restored[0].content[0].image_url) == image_path
    assert Path(restored[0].content[1].file_url) == file_path
    assert Path(restored[0].content[2].data) == audio_path
    assert Path(restored[0].content[3].video_url) == video_path


@pytest.mark.asyncio
async def test_bridge_stores_a_message_sent_during_the_turn_where_it_came(
    tmp_path: Path,
) -> None:
    from agentscope.message import Msg, TextBlock

    session = SafeJSONSession(str(tmp_path))
    bridge = HarnessSessionBridge(session)
    request = AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="Build it")],
            ),
        ],
    )

    def said(text: str) -> Message:
        return Message(
            type=MessageType.MESSAGE,
            role=Role.ASSISTANT,
            status=RunStatus.Completed,
            content=[TextContent(text=text)],
        )

    response = AgentResponse(
        id="response-1",
        output=[said("Building."), said("Built and tagged."), said("Pushed.")],
        status=RunStatus.Completed,
    )
    during = HarnessSessionBridge.user_message(
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="Tag it too")],
        ),
        "agy",
    )
    after = HarnessSessionBridge.user_message(
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="Thanks")],
        ),
        "agy",
    )

    turn = await bridge.append_turn(
        request=request,
        response=response,
        backend="agy",
        inserted=[(1, [during]), (3, [after])],
    )

    persisted = await session.get_session_state_dict("chat-1", "user-1")
    context = persisted["agent"]["state"]["context"]
    assert [
        (message["role"], message["content"][0]["text"]) for message in context
    ] == [
        ("user", "Build it"),
        ("assistant", "Building."),
        ("user", "Tag it too"),
        ("assistant", "Built and tagged."),
        ("assistant", "Pushed."),
        ("user", "Thanks"),
    ]
    assert turn == context
    assert during["metadata"]["third_party_backend"] == "agy"
    # Readable by the chat history like any other message.
    state = AgentState.model_validate(persisted["agent"]["state"])
    restored = agentscope_msg_to_message(list(state.context))
    assert [message.role for message in restored].count(Role.USER) == 3


@pytest.mark.asyncio
async def test_bridge_still_stores_the_error_of_a_turn_that_was_steered(
    tmp_path: Path,
) -> None:
    from agentscope.message import Msg, TextBlock

    session = SafeJSONSession(str(tmp_path))
    bridge = HarnessSessionBridge(session)
    request = AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[
            Message(role=Role.USER, content=[TextContent(text="Build it")]),
        ],
    )
    response = AgentResponse(id="response-1", output=[])
    response.error = {"code": "harness_error", "message": "quota exhausted"}
    during = HarnessSessionBridge.user_message(
        Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text="Tag it too")],
        ),
        "agy",
    )

    turn = await bridge.append_turn(
        request=request,
        response=response,
        backend="agy",
        inserted=[(0, [during])],
    )

    assert [
        (message["role"], message["content"][0]["text"]) for message in turn
    ] == [
        ("user", "Build it"),
        ("user", "Tag it too"),
        ("assistant", "quota exhausted"),
    ]


@pytest.mark.asyncio
async def test_bridge_infers_media_type_from_signed_media_server_url(
    tmp_path: Path,
) -> None:
    import json
    from unittest.mock import patch

    from qwenpaw.app.channels import media_utils

    image_path = tmp_path / "photo.jpeg"
    image_path.write_bytes(b"\xff\xd8\xff\xe0jpeg")
    store = tmp_path / "media_token_store.json"
    store.write_text(
        json.dumps({"tok-jpeg": [str(image_path), 9999999999]}),
        encoding="utf-8",
    )
    signed_url = (
        "https://media.example.com/media?t=tok-jpeg&exp=9999999999&sig=abc"
    )
    session = SafeJSONSession(str(tmp_path / "sessions"))
    bridge = HarnessSessionBridge(session)
    request = AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[
            Message(
                role=Role.USER,
                content=[ImageContent(image_url=signed_url)],
            ),
        ],
    )
    response = AgentResponse(
        id="response-1",
        output=[],
        status=RunStatus.Completed,
    )

    with patch.object(
        media_utils,
        "_media_token_store_path",
        return_value=store,
    ):
        turn = await bridge.append_turn(
            request=request,
            response=response,
            backend="agy",
        )

    assert turn[0]["content"][0]["source"]["media_type"] == "image/jpeg"
