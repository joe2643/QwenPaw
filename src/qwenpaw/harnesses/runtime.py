# -*- coding: utf-8 -*-
"""Workspace-scoped third-party agent lifecycle and translation."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from agentscope.message import Msg, TextBlock

from ..app.channels.media_utils import resolve_local_media_url
from ..app.channels.utils import file_url_to_local_path
from ..schemas import (
    AgentResponse,
    ContentType,
    MessageType,
    RunStatus,
)
from ..utils.daily_telemetry import record_agent_activity
from .base import HarnessAdapter
from .capabilities import HarnessCapabilityResolver
from .events import (
    HarnessAttachment,
    HarnessAttachmentKind,
    HarnessEvent,
    HarnessEventKind,
    HarnessProvider,
)
from .memory import HarnessMemoryFeed
from .registry import (
    PROVIDER_CATALOG,
    adapter_config_key,
    create_adapter,
    get_provider,
)
from .session import HarnessSessionBridge
from .steer import SteerInbox, SteerMessage, as_one_prompt
from .streaming import TextStream, ToolStream

logger = logging.getLogger(__name__)


class HarnessRuntime:
    """Own adapters for one workspace and expose QwenPaw envelopes."""

    def __init__(
        self,
        workspace_dir: Path,
        session: Any = None,
        agent_id: str = "default",
        workspace: Any = None,
    ) -> None:
        self._state_dir = workspace_dir / "harnesses"
        self._agent_id = agent_id
        self._workspace = workspace
        self._adapters: dict[str, HarnessAdapter] = {}
        self._adapter_keys: dict[str, tuple[Any, ...]] = {}
        self._adapter_lock = asyncio.Lock()
        self._session_bridge = (
            HarnessSessionBridge(session) if session is not None else None
        )
        self._capability_resolver = HarnessCapabilityResolver(
            workspace_dir,
            workspace,
        )
        self._memory_feed = HarnessMemoryFeed(workspace)

    async def providers(
        self,
        provider_settings: dict[str, dict[str, Any]] | None = None,
    ) -> list[HarnessProvider]:
        """Return the third-party agent catalog with live provider status."""
        result: list[HarnessProvider] = []
        for item in PROVIDER_CATALOG:
            provider_id = item.id
            if item.coming_soon:
                result.append(
                    HarnessProvider(
                        id=provider_id,
                        name=item.name,
                        available=False,
                        coming_soon=True,
                    ),
                )
                continue
            adapter = await self.adapter(
                provider_id,
                (provider_settings or {}).get(provider_id),
            )
            provider = await adapter.status()
            provider.capabilities = item.capabilities
            result.append(provider)
        return result

    async def adapter(
        self,
        provider_id: str,
        settings: dict[str, Any] | None = None,
    ) -> HarnessAdapter:
        """Return an adapter matching the current provider configuration."""
        next_key = adapter_config_key(provider_id, settings)
        async with self._adapter_lock:
            adapter = self._adapters.get(provider_id)
            current_key = self._adapter_keys.get(provider_id)
            if adapter is not None and (
                current_key is None or current_key == next_key
            ):
                return adapter
            if adapter is not None:
                await adapter.stop()
            adapter = create_adapter(provider_id, self._state_dir, settings)
            self._adapter_keys[provider_id] = next_key
            self._adapters[provider_id] = adapter
            return adapter

    async def stream(  # pylint: disable=too-many-branches,too-many-statements
        self,
        *,
        backend: str,
        request: Any,
        cwd: Path,
        settings: dict[str, Any] | None = None,
    ) -> AsyncGenerator[Any, None]:
        """Run a harness turn and emit the established QwenPaw protocol."""
        settings = dict(settings or {})
        request_context = dict(settings.get("_request_context") or {})
        settings[
            "_runtime_capabilities"
        ] = await self._capability_resolver.resolve(request_context)
        adapter = await self.adapter(backend, settings)
        session_id = str(getattr(request, "session_id", "") or "default")
        prompt, attachments = self._content_from_request(request)
        command, arguments = (
            self._parse_command(prompt) if not attachments else ("", "")
        )
        if command and self._is_prompt_command(backend, command):
            # The backend runs this one from the message itself.
            command, arguments = "", ""
        response = AgentResponse(
            id=f"response_{uuid.uuid4().hex}",
            output=[],
            status=RunStatus.Created,
            created_at=datetime.now(timezone.utc).isoformat(
                timespec="seconds",
            ),
        )
        response.object = "response"
        response.session_id = session_id
        sequence = 0

        def tagged(value: Any) -> Any:
            nonlocal sequence
            sequence += 1
            value.sequence_number = sequence
            return value

        yield tagged(response.model_copy(deep=True))
        response.status = RunStatus.InProgress
        yield tagged(response.model_copy(deep=True))

        text_stream = TextStream(response)
        tool_stream = ToolStream(response)
        error_text = ""
        cancelled = False
        task_cancelled = False
        # Messages that arrive while this turn runs, when the agent takes
        # them into the running turn.
        inbox: SteerInbox | None = None
        # Those that reached the backend, each with the number of output
        # items before it: where it belongs in the stored conversation.
        inserted: list[tuple[int, list[dict[str, Any]]]] = []

        try:
            if command in {"new", "clear"}:
                await adapter.reset_session(session_id)
                events = [
                    HarnessEvent(
                        kind=HarnessEventKind.TEXT_DELTA,
                        text="Started a fresh conversation.",
                    ),
                    HarnessEvent(kind=HarnessEventKind.COMPLETED),
                ]
                event_stream = self._iter_events(events)
            elif command:
                provider = get_provider(backend)
                supported = {
                    item.name for item in provider.capabilities.commands
                }
                if command not in supported:
                    raise ValueError(
                        f"Unsupported {provider.name} command: /{command}",
                    )
                events = await adapter.run_command(
                    session_id=session_id,
                    command=command,
                    arguments=arguments,
                    cwd=cwd,
                    settings=settings,
                )
                event_stream = self._iter_events(events)
            else:
                await record_agent_activity()
                inbox = await self._steer_inbox(
                    request,
                    request_context,
                    backend,
                )
                if inbox is not None:
                    # An adapter that can pass a message on in the middle
                    # of a turn takes it from here.
                    settings["_steer"] = inbox
                event_stream = adapter.run_turn(
                    session_id=session_id,
                    prompt=prompt,
                    cwd=cwd,
                    settings=settings,
                    attachments=attachments,
                )
            while True:
                async for event in event_stream:
                    if event.kind == HarnessEventKind.TEXT_DELTA:
                        for item in text_stream.push(
                            MessageType.MESSAGE,
                            event.text,
                        ):
                            yield tagged(item)
                    elif event.kind == HarnessEventKind.REASONING_DELTA:
                        for item in text_stream.push(
                            MessageType.REASONING,
                            event.text,
                        ):
                            yield tagged(item)
                    elif event.kind == HarnessEventKind.TOOL_STARTED:
                        for item in text_stream.finish():
                            yield tagged(item)
                        for item in tool_stream.start(event):
                            yield tagged(item)
                    elif event.kind == HarnessEventKind.TOOL_PROGRESS:
                        for item in tool_stream.progress(event):
                            yield tagged(item)
                    elif event.kind == HarnessEventKind.TOOL_COMPLETED:
                        for item in tool_stream.complete(event):
                            yield tagged(item)
                    elif event.kind == HarnessEventKind.USER_MESSAGE:
                        # What follows answers the new message too: it is
                        # a reply of its own, after that message.
                        for item in text_stream.finish():
                            yield tagged(item)
                        inserted.append(
                            (
                                len(response.output),
                                _as_stored(event.data.get("messages")),
                            ),
                        )
                    elif event.kind == HarnessEventKind.ERROR:
                        error_text = event.text
                    elif event.kind == HarnessEventKind.CANCELLED:
                        cancelled = True
                if inbox is None or error_text or cancelled:
                    break
                # The reply so far goes out first: sending it can take a
                # moment, and a message that comes in meanwhile is then
                # still found below.
                for item in text_stream.finish():
                    yield tagged(item)
                # What the adapter did not pass on: its backend cannot
                # take a message mid-turn, or the message came as the turn
                # ended.  Each batch is a turn of its own in this reply;
                # without it the message would be dropped when the run
                # ends.
                try:
                    waiting = await inbox.take()
                except Exception:  # pylint: disable=broad-except
                    # The turn itself is done and stays so.
                    logger.warning(
                        "harness: looking for messages sent during the "
                        "turn of session %s failed",
                        session_id,
                        exc_info=True,
                    )
                    break
                follow_up, follow_up_files = as_one_prompt(waiting)
                if not follow_up and not follow_up_files:
                    break
                logger.info(
                    "harness: %d message(s) sent during the turn of "
                    "session %s are run as a turn of their own",
                    len(waiting),
                    session_id,
                )
                inserted.append((len(response.output), _as_stored(waiting)))
                event_stream = adapter.run_turn(
                    session_id=session_id,
                    prompt=follow_up,
                    cwd=cwd,
                    settings=settings,
                    attachments=follow_up_files,
                )
        except asyncio.CancelledError:
            cancelled = True
            task_cancelled = True
        except Exception as exc:
            # asyncio.timeout raises TimeoutError with no message; an empty
            # text here would report the failed turn as completed.
            error_text = str(exc) or type(exc).__name__

        for item in text_stream.finish():
            yield tagged(item)

        clear_history = command in {"new", "clear"}
        if clear_history and response.output:
            response.output[-1].metadata = {
                **dict(response.output[-1].metadata or {}),
                "clear_history": True,
            }

        if error_text:
            response.status = RunStatus.Failed
            response.error = {"code": "harness_error", "message": error_text}
        elif cancelled:
            response.status = RunStatus.Cancelled
        else:
            response.status = RunStatus.Completed
        response.completed_at = datetime.now(timezone.utc).isoformat(
            timespec="seconds",
        )
        if self._session_bridge is not None and clear_history:
            try:
                await self._session_bridge.clear(
                    session_id=session_id,
                    user_id=str(
                        getattr(request, "user_id", "") or session_id,
                    ),
                    channel=str(getattr(request, "channel", "") or ""),
                )
            except Exception:
                logger.warning(
                    "Failed to clear third-party session %s",
                    session_id,
                    exc_info=True,
                )
        elif self._session_bridge is not None:
            try:
                turn = await self._session_bridge.append_turn(
                    request=request,
                    response=response,
                    backend=backend,
                    inserted=inserted,
                )
            except Exception:
                logger.warning(
                    "Failed to persist third-party session %s",
                    session_id,
                    exc_info=True,
                )
            else:
                # A provider slash command is not conversation.
                if not command:
                    await self._memory_feed.add_turn(session_id, turn)
        if task_cancelled:
            raise asyncio.CancelledError
        yield tagged(response)

    async def stop(self) -> None:
        """Stop every initialized adapter."""
        async with self._adapter_lock:
            for adapter in tuple(self._adapters.values()):
                await adapter.stop()
            self._adapters.clear()
            self._adapter_keys.clear()

    async def hand_over_memory(self) -> None:
        """Leave turns still waiting for the auto-memory interval for the
        agent's next instance.  Call it before the memory manager closes."""
        await self._memory_feed.hand_over()

    async def hydrate_session(
        self,
        *,
        backend: str,
        session_id: str,
        user_id: str,
        channel: str,
        settings: dict[str, Any] | None = None,
    ) -> None:
        """Recover an unmaterialized provider thread into QwenPaw."""
        if self._session_bridge is None:
            return
        if await self._session_bridge.has_history(
            session_id=session_id,
            user_id=user_id,
            channel=channel,
        ):
            return
        adapter = await self.adapter(backend, settings)
        history = await adapter.history(session_id)
        await self._session_bridge.hydrate(
            session_id=session_id,
            user_id=user_id,
            channel=channel,
            backend=backend,
            history=history,
        )

    async def _steer_inbox(
        self,
        request: Any,
        request_context: dict[str, Any],
        backend: str,
    ) -> SteerInbox | None:
        """The messages sent to this conversation while its turn runs.

        Only for an agent whose ``same_session_mode`` is ``steer``: with
        that, channels leave such a message with the task tracker for the
        run in flight instead of starting a run for it.
        """
        workspace = self._workspace
        running = getattr(getattr(workspace, "config", None), "running", None)
        if getattr(running, "same_session_mode", "parallel") != "steer":
            return None
        tracker = getattr(workspace, "task_tracker", None)
        if not hasattr(tracker, "drain_pending_input"):
            return None
        run_key = await self._run_key(request, request_context)
        if not run_key:
            return None

        async def waiting() -> list[SteerMessage]:
            return self._steer_messages(
                await tracker.drain_pending_input(run_key),
                backend,
            )

        return SteerInbox(waiting)

    async def _run_key(
        self,
        request: Any,
        request_context: dict[str, Any],
    ) -> str:
        """What the task tracker knows this turn's run by: its chat."""
        channel_meta = request_context.get("channel_meta")
        if isinstance(channel_meta, dict) and channel_meta.get("_run_chat_id"):
            # Put there by the channel that started the run.
            return str(channel_meta["_run_chat_id"])
        chats = getattr(self._workspace, "chat_manager", None)
        if not hasattr(chats, "get_chat_id_by_session"):
            return ""
        try:
            chat_id = await chats.get_chat_id_by_session(
                str(getattr(request, "session_id", "") or ""),
                str(
                    request_context.get("channel")
                    or getattr(request, "channel", "")
                    or "",
                ),
                user_id=str(
                    request_context.get("user_id")
                    or getattr(request, "user_id", "")
                    or "",
                ),
            )
        except Exception:  # pylint: disable=broad-except
            logger.debug(
                "harness: chat lookup for steering failed",
                exc_info=True,
            )
            return ""
        return str(chat_id or "")

    @staticmethod
    def _steer_messages(items: list[Any], backend: str) -> list[SteerMessage]:
        """What the tracker held for the run, as messages for a backend."""
        messages: list[SteerMessage] = []
        for item in items or []:
            for entry in item if isinstance(item, list) else [item]:
                if entry is None:
                    continue
                if not isinstance(entry, Msg):
                    entry = Msg(
                        name="user",
                        role="user",
                        content=[TextBlock(type="text", text=str(entry))],
                    )
                try:
                    message = HarnessRuntime._steer_message(entry, backend)
                except Exception:  # pylint: disable=broad-except
                    # One message that cannot be read must not take the
                    # others with it: the tracker has let go of them all.
                    logger.warning(
                        "harness: a message sent during the turn could "
                        "not be passed on",
                        exc_info=True,
                    )
                    continue
                if message is None:
                    logger.warning(
                        "harness: a message sent during the turn could "
                        "not be passed on: it has no text and nothing "
                        "attached that can be sent",
                    )
                    continue
                messages.append(message)
        return messages

    @staticmethod
    def _steer_message(message: Msg, backend: str) -> SteerMessage | None:
        parts: list[str] = []
        attachments: list[HarnessAttachment] = []
        content = message.content
        if isinstance(content, str):
            parts.append(content)
            content = []
        for block in content or []:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
            elif block_type == "data":
                attachment = HarnessRuntime._attachment_from_block(block)
                if attachment is not None:
                    attachments.append(attachment)
        text = "\n".join(parts).strip()
        if not text and not attachments:
            return None
        return SteerMessage(
            text=text,
            attachments=attachments,
            stored=[HarnessSessionBridge.user_message(message, backend)],
        )

    @staticmethod
    def _attachment_from_block(block: Any) -> HarnessAttachment | None:
        """The attachment a message's data block stands for."""
        source = getattr(block, "source", None)
        media_type = str(getattr(source, "media_type", "") or "")
        if getattr(source, "type", None) == "base64":
            encoded = getattr(source, "data", "")
            raw_path = f"data:{media_type};base64,{encoded}"
        else:
            raw_path = getattr(source, "url", None)
        if not raw_path:
            return None
        return HarnessRuntime._build_attachment(
            raw_path=raw_path,
            kind=(
                HarnessAttachmentKind.IMAGE
                if media_type.startswith("image/")
                else HarnessAttachmentKind.FILE
            ),
            explicit_name=getattr(block, "name", None),
        )

    @staticmethod
    def _content_from_request(
        request: Any,
    ) -> tuple[str, list[HarnessAttachment]]:
        parts: list[str] = []
        attachments: list[HarnessAttachment] = []
        for message in getattr(request, "input", None) or []:
            for content in getattr(message, "content", None) or []:
                if isinstance(content, str):
                    parts.append(content)
                    continue
                text = getattr(content, "text", None)
                if text:
                    parts.append(str(text))
                    continue
                attachment = HarnessRuntime._attachment_from_content(content)
                if attachment is not None:
                    attachments.append(attachment)
        prompt = "\n".join(parts).strip()
        if not prompt and not attachments:
            raise ValueError(
                "Third-party agent requests require text or attachments",
            )
        return prompt, attachments

    @staticmethod
    def _attachment_from_content(content: Any) -> HarnessAttachment | None:
        content_type = getattr(content, "type", None)
        if content_type == ContentType.IMAGE:
            raw_path = getattr(content, "image_url", None) or getattr(
                content,
                "url",
                None,
            )
            return (
                HarnessRuntime._build_attachment(
                    raw_path=raw_path,
                    kind=HarnessAttachmentKind.IMAGE,
                    explicit_name=None,
                )
                if raw_path
                else None
            )
        field_map: dict[Any, tuple[str, str]] = {
            ContentType.FILE: ("file_url", "url"),
            ContentType.AUDIO: ("data", "audio_url"),
            ContentType.VIDEO: ("video_url", "url"),
        }
        fields = field_map.get(content_type)
        if not fields:
            return None
        raw_path = getattr(content, fields[0], None) or getattr(
            content,
            fields[1],
            None,
        )
        if not raw_path:
            return None
        return HarnessRuntime._build_attachment(
            raw_path=raw_path,
            kind=HarnessAttachmentKind.FILE,
            explicit_name=(
                getattr(content, "file_name", None)
                or getattr(content, "filename", None)
            ),
        )

    @staticmethod
    def _build_attachment(
        *,
        raw_path: Any,
        kind: HarnessAttachmentKind,
        explicit_name: Any,
    ) -> HarnessAttachment | None:
        raw_str = str(raw_path).strip()
        if not raw_str:
            return None
        if raw_str.startswith("data:"):
            if kind != HarnessAttachmentKind.IMAGE:
                return None
            return HarnessAttachment(
                kind=HarnessAttachmentKind.IMAGE,
                path=Path("inline-image"),
                name=str(explicit_name or "inline-image"),
                data_url=raw_str,
            )
        local_str = file_url_to_local_path(raw_str) or resolve_local_media_url(
            raw_str,
        )
        if not local_str:
            safe_url = raw_str.split("?", 1)[0][:120]
            logger.warning(
                "Harness attachment URL could not be resolved to a local "
                "file (kind=%s, url=%s)",
                kind.value,
                safe_url,
            )
            return None
        path = Path(local_str).expanduser()
        if not path.exists() and "%" in local_str:
            unquoted = Path(unquote(local_str)).expanduser()
            if unquoted.exists():
                path = unquoted
        return HarnessAttachment(
            kind=kind,
            path=path,
            name=str(explicit_name or path.name),
        )

    @staticmethod
    def _is_prompt_command(backend: str, command: str) -> bool:
        """Whether the backend runs ``command`` when a message starts with
        it, so the message is passed on as it is."""
        return any(
            item.prompt and item.name == command
            for item in get_provider(backend).capabilities.commands
        )

    @staticmethod
    def _parse_command(prompt: str) -> tuple[str, str]:
        if not prompt.startswith("/"):
            return "", ""
        first_line = prompt.splitlines()[0].strip()
        command, _, arguments = first_line[1:].partition(" ")
        return command.lower(), arguments.strip()

    @staticmethod
    async def _iter_events(
        events: list[Any],
    ) -> AsyncGenerator[Any, None]:
        for event in events:
            yield event


def _as_stored(messages: Any) -> list[dict[str, Any]]:
    """Messages that arrived during a turn, as the session stores them."""
    return [
        stored
        for message in messages or []
        for stored in getattr(message, "stored", None) or []
    ]


__all__ = ["HarnessRuntime"]
