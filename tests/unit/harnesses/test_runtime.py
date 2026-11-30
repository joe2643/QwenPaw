# -*- coding: utf-8 -*-
"""Tests for provider-neutral third-party agent routing."""

# pylint: disable=protected-access

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from agentscope.message import DataBlock, Msg, TextBlock
from agentscope.message._block import URLSource

from qwenpaw.app.chats.session import SafeJSONSession

from qwenpaw.harnesses.base import HarnessAdapter
from qwenpaw.harnesses.events import (
    HarnessAttachment,
    HarnessAttachmentKind,
    HarnessEvent,
    HarnessEventKind,
    HarnessProvider,
)
from qwenpaw.harnesses.runtime import HarnessRuntime
from qwenpaw.harnesses.steer import SteerMessage
from qwenpaw.schemas import (
    AgentRequest,
    FileContent,
    ImageContent,
    Message,
    MessageType,
    Role,
    TextContent,
)


class FakeAdapter(HarnessAdapter):
    """Emit one deterministic response for envelope assertions."""

    def __init__(self) -> None:
        self.stopped = False
        self.prompt = ""
        self.attachments: list[HarnessAttachment] = []

    async def status(self) -> HarnessProvider:
        return HarnessProvider(
            id="codex",
            name="Codex",
            available=True,
            installed=True,
            authenticated=True,
        )

    async def start_login(self, device_code: bool = False) -> dict:
        return {"device_code": device_code}

    async def logout(self) -> None:
        return None

    async def run_turn(  # pylint: disable=invalid-overridden-method
        self,
        *,
        session_id: str,
        prompt: str,
        cwd: Path,
        settings: dict,
        attachments: list[HarnessAttachment] | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        assert session_id == "chat-1"
        assert cwd.is_absolute()
        self.prompt = prompt
        self.attachments = attachments or []
        yield HarnessEvent(
            kind=HarnessEventKind.TEXT_DELTA,
            text="Fixed",
        )
        yield HarnessEvent(kind=HarnessEventKind.COMPLETED)

    async def stop(self) -> None:
        self.stopped = True


class ToolAdapter(FakeAdapter):
    """Emit interleaved reasoning, tool progress, and assistant text."""

    async def run_turn(  # pylint: disable=invalid-overridden-method
        self,
        *,
        session_id: str,
        prompt: str,
        cwd: Path,
        settings: dict,
        attachments: list[HarnessAttachment] | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        del attachments
        yield HarnessEvent(
            kind=HarnessEventKind.REASONING_DELTA,
            text="Checking",
            item_id="reason-1",
        )
        yield HarnessEvent(
            kind=HarnessEventKind.TOOL_STARTED,
            item_id="tool-1",
            tool_name="shell",
            data={
                "arguments": {"command": "pytest -q"},
                "provider_type": "commandExecution",
            },
        )
        yield HarnessEvent(
            kind=HarnessEventKind.TOOL_PROGRESS,
            item_id="tool-1",
            text="1 passed",
        )
        yield HarnessEvent(
            kind=HarnessEventKind.TOOL_COMPLETED,
            item_id="tool-1",
            tool_name="shell",
            text="1 passed",
            data={
                "arguments": {"command": "pytest -q"},
                "provider_type": "commandExecution",
                "exit_code": 0,
            },
        )
        yield HarnessEvent(
            kind=HarnessEventKind.TEXT_DELTA,
            text="Done",
        )
        yield HarnessEvent(kind=HarnessEventKind.COMPLETED)


class CommandAdapter(FakeAdapter):
    """Record a provider-owned command without starting a normal turn."""

    def __init__(self) -> None:
        super().__init__()
        self.command = ""
        self.reset_session_id = ""

    async def run_command(
        self,
        *,
        session_id: str,
        command: str,
        arguments: str,
        cwd: Path,
        settings: dict,
    ) -> list[HarnessEvent]:
        del session_id, arguments, cwd, settings
        self.command = command
        return [
            HarnessEvent(
                kind=HarnessEventKind.TEXT_DELTA,
                text="Compacted",
            ),
            HarnessEvent(kind=HarnessEventKind.COMPLETED),
        ]

    async def reset_session(self, session_id: str) -> None:
        self.reset_session_id = session_id


@pytest.mark.asyncio
async def test_runtime_recreates_adapter_when_binary_changes(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)

    with patch(
        "qwenpaw.harnesses.runtime.create_adapter",
        side_effect=lambda *_args, **_kwargs: FakeAdapter(),
    ):
        first = await runtime.adapter("codex", {"binary": "/first/codex"})
        reused = await runtime.adapter("codex", {"binary": "/first/codex"})
        second = await runtime.adapter("codex", {"binary": "/second/codex"})

    assert reused is first
    assert second is not first
    assert first.stopped is True


@pytest.mark.asyncio
async def test_runtime_emits_qwenpaw_envelopes(tmp_path: Path) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = FakeAdapter()
    runtime._adapters["codex"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="Fix it")],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="codex",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert [item.object for item in output] == [
        "response",
        "response",
        "message",
        "content",
        "message",
        "response",
    ]
    assert output[3].text == "Fixed"
    assert output[-1].status == "completed"
    assert adapter.prompt == "Fix it"
    assert adapter.attachments == []


@pytest.mark.asyncio
async def test_runtime_forwards_dropped_image_and_file(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "screenshot.png"
    file_path = tmp_path / "requirements.txt"
    adapter = FakeAdapter()
    runtime = HarnessRuntime(tmp_path)
    runtime._adapters["codex"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[
                    TextContent(text="Inspect these"),
                    ImageContent(image_url=str(image_path)),
                    FileContent(
                        filename="requirements.txt",
                        file_url=str(file_path),
                    ),
                ],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="codex",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert output[-1].status == "completed"
    assert adapter.prompt == "Inspect these"
    assert [item.kind for item in adapter.attachments] == [
        HarnessAttachmentKind.IMAGE,
        HarnessAttachmentKind.FILE,
    ]
    assert [item.path for item in adapter.attachments] == [
        image_path,
        file_path,
    ]
    assert adapter.attachments[1].name == "requirements.txt"


@pytest.mark.asyncio
async def test_runtime_allows_attachment_only_turn(tmp_path: Path) -> None:
    image_path = tmp_path / "screenshot.png"
    adapter = FakeAdapter()
    runtime = HarnessRuntime(tmp_path)
    runtime._adapters["codex"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[ImageContent(image_url=str(image_path))],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="codex",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert output[-1].status == "completed"
    assert adapter.prompt == ""
    assert adapter.attachments[0].path == image_path


@pytest.mark.asyncio
async def test_runtime_emits_reasoning_and_native_tool_envelopes(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    runtime._adapters["codex"] = ToolAdapter()
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="Fix it")],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="codex",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]
    final_response = output[-1]
    output_types = [message.type for message in final_response.output]

    assert output_types == [
        MessageType.REASONING,
        MessageType.PLUGIN_CALL,
        MessageType.PLUGIN_CALL_OUTPUT,
        MessageType.MESSAGE,
    ]
    tool_call = final_response.output[1].content[0].data
    tool_output = final_response.output[2].content[0].data
    assert tool_call["name"] == "shell"
    assert tool_call["arguments"] == '{"command": "pytest -q"}'
    assert tool_output["output"] == "1 passed"
    assert tool_output["exit_code"] == 0
    assert any(
        getattr(item, "type", None) == MessageType.REASONING for item in output
    )


@pytest.mark.asyncio
async def test_runtime_routes_declared_provider_command(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = CommandAdapter()
    runtime._adapters["codex"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="/compact")],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="codex",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert adapter.command == "compact"
    assert output[-1].status == "completed"
    assert output[-1].output[-1].content[0].text == "Compacted"


@pytest.mark.asyncio
async def test_runtime_passes_a_backend_prompt_command_on_as_a_turn(
    tmp_path: Path,
) -> None:
    """Antigravity runs ``/swarm`` itself when a message starts with it.
    The message has to reach it unchanged, as an ordinary turn."""
    runtime = HarnessRuntime(tmp_path)
    adapter = CommandAdapter()
    runtime._adapters["agy"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="/swarm fix the three parsers")],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="agy",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert adapter.prompt == "/swarm fix the three parsers"
    assert adapter.command == ""
    assert output[-1].status == "completed"
    assert output[-1].output[-1].content[0].text == "Fixed"


@pytest.mark.asyncio
async def test_runtime_still_refuses_a_command_the_backend_did_not_declare(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = CommandAdapter()
    runtime._adapters["agy"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="/teamwork rewrite everything")],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="agy",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert adapter.prompt == ""
    assert output[-1].status == "failed"
    assert "Unsupported Antigravity command: /teamwork" in str(
        output[-1].error,
    )


@pytest.mark.asyncio
async def test_runtime_handles_host_clear_for_every_backend(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = CommandAdapter()
    runtime._adapters["codex"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[TextContent(text="/clear")],
            ),
        ],
    )

    output = [
        item
        async for item in runtime.stream(
            backend="codex",
            request=request,
            cwd=tmp_path.resolve(),
        )
    ]

    assert adapter.reset_session_id == "chat-1"
    assert output[-1].output[-1].metadata["clear_history"] is True


# ---------------------------------------------------------------------
# Messages sent while a turn is running (``same_session_mode: steer``)
# ---------------------------------------------------------------------


class _Tracker:
    """What channels left for the run in flight, by chat."""

    def __init__(self) -> None:
        self.pending: dict[str, list[Any]] = {}

    async def drain_pending_input(self, run_key: str) -> list[Any]:
        return self.pending.pop(run_key, [])


def _steering(
    runtime: HarnessRuntime,
    tracker: _Tracker,
    mode: str = "steer",
    chat_of_session: str | None = None,
) -> list[tuple[str, str, str | None]]:
    """Give the runtime a workspace in ``mode``; return the chat lookups."""
    lookups: list[tuple[str, str, str | None]] = []

    async def get_chat_id_by_session(
        session_id: str,
        channel: str,
        user_id: str | None = None,
    ) -> str | None:
        lookups.append((session_id, channel, user_id))
        return chat_of_session

    runtime._workspace = SimpleNamespace(
        config=SimpleNamespace(
            running=SimpleNamespace(same_session_mode=mode),
        ),
        task_tracker=tracker,
        chat_manager=SimpleNamespace(
            get_chat_id_by_session=get_chat_id_by_session,
        ),
    )
    return lookups


def _said(text: str, *blocks: Any) -> Msg:
    return Msg(
        name="user",
        role="user",
        content=[TextBlock(type="text", text=text), *blocks],
    )


def _request(text: str = "Fix it") -> AgentRequest:
    return AgentRequest(
        session_id="chat-1",
        user_id="user-1",
        input=[Message(role=Role.USER, content=[TextContent(text=text)])],
    )


_RUN = {"_request_context": {"channel_meta": {"_run_chat_id": "run-1"}}}


async def _stored(session: SafeJSONSession) -> list[tuple[str, str]]:
    persisted = await session.get_session_state_dict("chat-1", "user-1")
    return [
        (message["role"], message["content"][0].get("text", ""))
        for message in persisted["agent"]["state"]["context"]
    ]


def _replies(output: list[Any]) -> list[str]:
    return [
        item.content[0].text
        for item in output
        if item.object == "message" and item.status == "completed"
    ]


class SteeringAdapter(FakeAdapter):
    """Take what is sent during the turn, as a backend that can steer."""

    def __init__(self) -> None:
        super().__init__()
        self.steered: list[SteerMessage] = []

    async def run_turn(  # pylint: disable=invalid-overridden-method
        self,
        *,
        session_id: str,
        prompt: str,
        cwd: Path,
        settings: dict,
        attachments: list[HarnessAttachment] | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        del session_id, cwd, attachments
        self.prompt = prompt
        yield HarnessEvent(kind=HarnessEventKind.TEXT_DELTA, text="Working")
        inbox = settings["_steer"]
        await inbox.wait()
        self.steered = await inbox.take()
        yield HarnessEvent(
            kind=HarnessEventKind.USER_MESSAGE,
            data={"messages": self.steered},
        )
        yield HarnessEvent(kind=HarnessEventKind.TEXT_DELTA, text="Done")
        yield HarnessEvent(kind=HarnessEventKind.COMPLETED)


class TurnsAdapter(FakeAdapter):
    """Answer each turn in order; knows nothing of steering."""

    def __init__(self, *turns: list[HarnessEvent]) -> None:
        super().__init__()
        self.turns = list(turns)
        self.prompts: list[str] = []
        self.sent: list[list[HarnessAttachment]] = []
        self.during_first_turn: Any = None

    async def run_turn(  # pylint: disable=invalid-overridden-method
        self,
        *,
        session_id: str,
        prompt: str,
        cwd: Path,
        settings: dict,
        attachments: list[HarnessAttachment] | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        del session_id, cwd, settings
        self.prompts.append(prompt)
        self.sent.append(attachments or [])
        if len(self.prompts) == 1 and self.during_first_turn is not None:
            self.during_first_turn()
        for event in self.turns.pop(0):
            yield event


def _answer(text: str) -> list[HarnessEvent]:
    return [
        HarnessEvent(kind=HarnessEventKind.TEXT_DELTA, text=text),
        HarnessEvent(kind=HarnessEventKind.COMPLETED),
    ]


async def _run(runtime: HarnessRuntime, **kwargs: Any) -> list[Any]:
    return [
        item
        async for item in runtime.stream(
            backend="codex",
            request=kwargs.pop("request", _request()),
            cwd=runtime._state_dir.parent.resolve(),
            settings=kwargs.pop("settings", dict(_RUN)),
        )
    ]


async def test_runtime_hands_a_message_sent_during_the_turn_to_the_backend(
    tmp_path: Path,
) -> None:
    session = SafeJSONSession(str(tmp_path / "sessions"))
    runtime = HarnessRuntime(tmp_path, session=session)
    adapter = SteeringAdapter()
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker)
    picture = tmp_path / "shot.png"
    picture.write_bytes(b"png")
    tracker.pending["run-1"] = [
        _said(
            "Use this one",
            DataBlock(
                source=URLSource(url=picture.as_uri(), media_type="image/png"),
            ),
        ),
    ]

    output = await _run(runtime)

    assert [message.text for message in adapter.steered] == ["Use this one"]
    attachment = adapter.steered[0].attachments[0]
    assert attachment.kind == HarnessAttachmentKind.IMAGE
    assert attachment.path == picture
    # What was said before the message and after it are two replies, and
    # the conversation is stored in the order it happened.
    assert _replies(output) == ["Working", "Done"]
    assert output[-1].status == "completed"
    assert await _stored(session) == [
        ("user", "Fix it"),
        ("assistant", "Working"),
        ("user", "Use this one"),
        ("assistant", "Done"),
    ]
    assert not tracker.pending


async def test_runtime_runs_a_message_the_backend_left_as_a_turn_of_its_own(
    tmp_path: Path,
) -> None:
    """A backend that cannot take a message mid-turn must not lose it."""
    session = SafeJSONSession(str(tmp_path / "sessions"))
    runtime = HarnessRuntime(tmp_path, session=session)
    adapter = TurnsAdapter(_answer("Fixed"), _answer("Tagged v2"))
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker)
    notes = tmp_path / "notes.txt"
    notes.write_text("v2", encoding="utf-8")
    adapter.during_first_turn = lambda: tracker.pending.update(
        {
            "run-1": [
                _said(
                    "Tag it v2 as well",
                    DataBlock(
                        source=URLSource(
                            url=notes.as_uri(),
                            media_type="application/octet-stream",
                        ),
                        name="notes.txt",
                    ),
                ),
            ],
        },
    )

    output = await _run(runtime)

    assert adapter.prompts == ["Fix it", "Tag it v2 as well"]
    assert [item.kind for item in adapter.sent[1]] == [
        HarnessAttachmentKind.FILE,
    ]
    assert adapter.sent[1][0].path == notes
    assert adapter.sent[1][0].name == "notes.txt"
    assert _replies(output) == ["Fixed", "Tagged v2"]
    assert [item.object for item in output].count("response") == 3
    assert output[-1].status == "completed"
    assert await _stored(session) == [
        ("user", "Fix it"),
        ("assistant", "Fixed"),
        ("user", "Tag it v2 as well"),
        ("assistant", "Tagged v2"),
    ]


async def test_runtime_finds_the_run_of_a_turn_that_does_not_name_it(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = TurnsAdapter(_answer("Fixed"), _answer("Tagged v2"))
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    lookups = _steering(runtime, tracker, chat_of_session="run-7")
    tracker.pending["run-7"] = [_said("Tag it v2 as well")]

    await _run(
        runtime,
        settings={"_request_context": {"channel": "console"}},
    )

    assert lookups == [("chat-1", "console", "user-1")]
    assert adapter.prompts == ["Fix it", "Tag it v2 as well"]


async def test_runtime_leaves_the_tracker_alone_when_the_agent_does_not_steer(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = TurnsAdapter(_answer("Fixed"))
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker, mode="parallel")
    tracker.pending["run-1"] = [_said("Tag it v2 as well")]
    seen: dict[str, Any] = {}
    adapter.during_first_turn = lambda: seen.update(here=True)

    await _run(runtime)

    assert adapter.prompts == ["Fix it"]
    assert list(tracker.pending) == ["run-1"]


async def test_runtime_does_not_follow_a_failed_turn_with_another(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = TurnsAdapter(
        [HarnessEvent(kind=HarnessEventKind.ERROR, text="quota exhausted")],
        _answer("Tagged v2"),
    )
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker)
    tracker.pending["run-1"] = [_said("Tag it v2 as well")]

    output = await _run(runtime)

    assert adapter.prompts == ["Fix it"]
    assert output[-1].status == "failed"


async def test_runtime_offers_no_inbox_without_a_workspace(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    settings: dict[str, Any] = {}

    class Recording(FakeAdapter):
        async def run_turn(  # pylint: disable=invalid-overridden-method
            self,
            *,
            session_id: str,
            prompt: str,
            cwd: Path,
            settings: dict,
            attachments: list[HarnessAttachment] | None = None,
        ) -> AsyncIterator[HarnessEvent]:
            del session_id, prompt, cwd, attachments
            seen.update(settings)
            yield HarnessEvent(kind=HarnessEventKind.COMPLETED)

    seen: dict[str, Any] = {}
    runtime._adapters["codex"] = Recording()

    await _run(runtime, settings=settings)

    assert "_steer" not in seen


async def test_runtime_looks_for_messages_after_the_reply_has_gone_out(
    tmp_path: Path,
) -> None:
    """Sending the last part of a reply to a channel takes a moment; a
    message that comes in during it must still be answered."""
    runtime = HarnessRuntime(tmp_path)
    adapter = TurnsAdapter(_answer("Fixed"), _answer("Tagged v2"))
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker)
    output = []

    async for item in runtime.stream(
        backend="codex",
        request=_request(),
        cwd=tmp_path.resolve(),
        settings=dict(_RUN),
    ):
        output.append(item)
        if (
            item.object == "message"
            and item.status == "completed"
            and item.content[0].text == "Fixed"
        ):
            tracker.pending["run-1"] = [_said("Tag it v2 as well")]

    assert adapter.prompts == ["Fix it", "Tag it v2 as well"]
    assert _replies(output) == ["Fixed", "Tagged v2"]


async def test_runtime_keeps_a_finished_turn_when_the_tracker_fails(
    tmp_path: Path,
) -> None:
    runtime = HarnessRuntime(tmp_path)
    adapter = TurnsAdapter(_answer("Fixed"))
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker)

    async def broken(run_key: str) -> list[Any]:
        raise RuntimeError(f"no run {run_key}")

    tracker.drain_pending_input = broken  # type: ignore[method-assign]

    output = await _run(runtime)

    assert _replies(output) == ["Fixed"]
    assert output[-1].status == "completed"


async def test_runtime_reports_and_stores_a_follow_up_turn_that_fails(
    tmp_path: Path,
) -> None:
    session = SafeJSONSession(str(tmp_path / "sessions"))
    runtime = HarnessRuntime(tmp_path, session=session)
    adapter = TurnsAdapter(
        _answer("Fixed"),
        [HarnessEvent(kind=HarnessEventKind.ERROR, text="quota exhausted")],
    )
    runtime._adapters["codex"] = adapter
    tracker = _Tracker()
    _steering(runtime, tracker)
    adapter.during_first_turn = lambda: tracker.pending.update(
        {"run-1": [_said("Tag it v2 as well")]},
    )

    output = await _run(runtime)

    assert output[-1].status == "failed"
    assert await _stored(session) == [
        ("user", "Fix it"),
        ("assistant", "Fixed"),
        ("user", "Tag it v2 as well"),
        ("assistant", "quota exhausted"),
    ]


def test_runtime_says_when_a_message_has_nothing_it_can_pass_on(
    caplog,
) -> None:
    remote = _said("")
    remote.content = [
        DataBlock(
            source=URLSource(
                url="https://example.com/picture.png",
                media_type="image/png",
            ),
        ),
    ]

    with caplog.at_level("WARNING", logger="qwenpaw.harnesses.runtime"):
        messages = HarnessRuntime._steer_messages(
            [remote, _said("Tag it v2 as well")],
            "agy",
        )

    assert [message.text for message in messages] == ["Tag it v2 as well"]
    assert "could not be passed on" in caplog.text


@pytest.mark.asyncio
async def test_runtime_resolves_signed_media_server_urls_for_turn_and_steer(
    tmp_path: Path,
) -> None:
    import json

    from qwenpaw.app.channels import media_utils

    image_path = tmp_path / "signal-photo.jpeg"
    image_path.write_bytes(b"\xff\xd8\xff\xe0jpeg")
    doc_path = tmp_path / "report.pdf"
    doc_path.write_bytes(b"%PDF-1.4")
    steer_image = tmp_path / "steer-photo.png"
    steer_image.write_bytes(b"\x89PNG\r\n\x1a\npng")

    store = tmp_path / "media_token_store.json"
    store.write_text(
        json.dumps(
            {
                "img-tok": [str(image_path), 9999999999],
                "doc-tok": [str(doc_path), 9999999999],
                "steer-tok": [str(steer_image), 9999999999],
            },
        ),
        encoding="utf-8",
    )

    signed_img = "https://media.example.com/media?t=img-tok&exp=9999999999&sig=s1"
    signed_doc = "https://media.example.com/media?t=doc-tok&exp=9999999999&sig=s2"
    signed_steer = (
        "https://media.example.com/media?t=steer-tok&exp=9999999999&sig=s3"
    )

    adapter = FakeAdapter()
    runtime = HarnessRuntime(tmp_path)
    runtime._adapters["agy"] = adapter
    request = AgentRequest(
        session_id="chat-1",
        input=[
            Message(
                role=Role.USER,
                content=[
                    TextContent(text="Check this screenshot"),
                    ImageContent(image_url=signed_img),
                    FileContent(file_url=signed_doc),
                ],
            ),
        ],
    )

    with patch.object(
        media_utils,
        "_media_token_store_path",
        return_value=store,
    ):
        output = [
            item
            async for item in runtime.stream(
                backend="agy",
                request=request,
                cwd=tmp_path.resolve(),
            )
        ]
        steered = HarnessRuntime._steer_messages(
            [
                _said(
                    "And this one",
                    DataBlock(
                        source=URLSource(
                            url=signed_steer,
                            media_type="image/png",
                        ),
                    ),
                ),
            ],
            "agy",
        )

    assert output[-1].status == "completed"
    assert [item.kind for item in adapter.attachments] == [
        HarnessAttachmentKind.IMAGE,
        HarnessAttachmentKind.FILE,
    ]
    assert [item.path for item in adapter.attachments] == [
        image_path,
        doc_path,
    ]
    assert len(steered) == 1
    assert [item.path for item in steered[0].attachments] == [steer_image]
    assert steered[0].attachments[0].kind == HarnessAttachmentKind.IMAGE
