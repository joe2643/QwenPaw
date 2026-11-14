# -*- coding: utf-8 -*-
"""Antigravity CLI implementation of the third-party agent adapter.

The CLI is driven through its Agent Client Protocol server (``agy acp``):
one server process per working directory, one ACP session per QwenPaw
session.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote_to_bytes

from acp import (
    PROTOCOL_VERSION,
    RequestError,
    image_block,
    resource_link_block,
    spawn_agent_process,
    text_block,
)
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    RequestPermissionResponse,
)

from ...__version__ import __version__
from ...app.approvals import ApprovalRequestSummary, get_approval_service
from ...app.channels.utils import file_url_to_local_path
from ...security.tool_guard.approval import ApprovalDecision
from ...utils.io_utils import (
    read_bytes_async,
    read_json,
    write_json_atomic_async,
)
from ..base import HarnessAdapter, HarnessOperationNotSupportedError
from .. import host_tools
from ..capabilities import HarnessRuntimeCapabilities
from ..events import (
    HarnessAttachment,
    HarnessAttachmentKind,
    HarnessEvent,
    HarnessEventKind,
    HarnessModel,
    HarnessProvider,
)
from .discovery import AgyBinaryResolution, resolve_agy_binary_info
from .event_mapper import AgyEventMapper
from .projection import host_tools_server, mcp_servers

logger = logging.getLogger(__name__)

PROVIDER_ID = "agy"
PROVIDER_NAME = "Antigravity"

# The approval preset under which nothing is asked.  Its sessions run on a
# server started with the CLI's own flag for that: a subagent's permission
# request never reaches an ACP client, so answering requests on this side
# alone would leave a subagent waiting for an approval nobody is shown.
BYPASS_PERMISSIONS = "bypassPermissions"
_SKIP_PERMISSIONS_FLAG = "--dangerously-skip-permissions"
_AGY_MODES = ("default", "accept-edits", "auto", "plan")
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Starting the server and opening a session each load the account's
# settings from Google; a cold start takes a few seconds.
_CONNECT_TIMEOUT_SECONDS = 60
# Status checks run during generic harness catalog listings; fail fast so an
# unreachable network cannot block unrelated pages.
_PROBE_TIMEOUT_SECONDS = 15
# How long a status check trusts the last successful login probe.  The
# agent settings page polls the status every two seconds while it is open.
_ACCOUNT_CACHE_SECONDS = 60
# A probe that could not reach the CLI is not repeated for this long: each
# attempt starts a process, and the settings page asks every two seconds.
_PROBE_FAILURE_CACHE_SECONDS = 15
# After asking the server to cancel a turn, how long to wait for it to
# answer the prompt before leaving it behind.
_CANCEL_GRACE_SECONDS = 10
# A turn's updates are sent before its result, but each is handled as its
# own task: give the ones already received a moment to be queued.
_SETTLE_SECONDS = 0.05
# One JSON line can hold a whole file read or an image.
_STDIO_LIMIT_BYTES = 50 * 1024 * 1024
# JSON-RPC code the server answers with when nobody is logged in.
_AUTH_REQUIRED = -32000
_INSTALL_HINT = "Antigravity CLI not found. Install agy or provide its path."
_LOGIN_HINT = (
    "Antigravity CLI is not logged in. Run `agy acp --login` in a terminal "
    "on this machine, then try again."
)
_RISKY_KINDS = {"execute", "delete", "move"}
# Appended to the CLI's system prompt.  On its own the CLI moves a slow
# command or a subagent to the background and ends the turn with "waiting
# for it"; the result then only comes out when the next message arrives,
# and a channel or another agent that handed over a task never sends one.
_HOST_RULES = (
    "You are running inside QwenPaw, an automated host. After the last "
    "message of your turn nobody sends another message until a person or "
    "another agent decides to, so a turn that ends early leaves its work "
    "unreported. Do not end a turn while a command, subagent or workflow "
    "you started is still running in the background: wait for it to "
    "finish, read its result and report it in the same turn. If the tool "
    "you wait with fails, wait another way (check the subagent or task "
    'again after a short pause) instead of ending the turn; "I am '
    'waiting for it" is never a final answer.'
)
# The agent's identity and memory files in its workspace, and how much of
# each is put into the system prompt.  QwenPaw's own runtime builds its
# prompt from AGENTS.md, SOUL.md and PROFILE.md; the CLI loads AGENTS.md on
# its own but none of the others.
_MEMORY_FILES = ("SOUL.md", "PROFILE.md", "MEMORY.md")
_MAX_MEMORY_FILE_CHARS = 12_000
_MEMORY_RULES = (
    "QwenPaw keeps this agent's identity and long-term memory as files in "
    "the working directory. SOUL.md says who you are and how you speak: "
    "stay in that character. SOUL.md, PROFILE.md and MEMORY.md are "
    "reproduced below as they were when this conversation was opened "
    "(those that exist). Notes about your conversations are "
    "written for you afterwards: `memory/` holds dated notes and `digest/` "
    "holds what was consolidated from them; read them when an answer "
    "depends on earlier work. Edit MEMORY.md yourself only for something "
    "that must not be forgotten."
)
_HOST_TOOL_TITLE = re.compile(
    rf"Run mcp_{re.escape(host_tools.SERVER_NAME)}_(?:[0-9a-f]{{8}}_)?"
    rf"(?:{'|'.join(map(re.escape, host_tools.TOOL_NAMES))})",
)
_DONE = object()


@dataclass
class _Server:
    """One running ``agy acp`` process and the connection to it."""

    conn: Any
    process: Any
    stack: AsyncExitStack
    directory: str
    mcp_http: bool = False
    mcp_sse: bool = False
    skip_permissions: bool = False
    # Where the adapter keeps it; the directory alone for an ordinary one.
    key: str = ""

    @property
    def alive(self) -> bool:
        if self.process.returncode is not None:
            return False
        raw = getattr(self.conn, "_conn", None)
        if getattr(raw, "_disconnected", False) or getattr(
            raw,
            "_closed",
            False,
        ):
            return False
        return True


@dataclass
class _Session:
    """One open ACP session and what the adapter knows about it."""

    acp_id: str
    key: tuple[Any, ...]
    server: _Server
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Current value, initial defaults and offered values of each session
    # config option.
    config: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, str] = field(default_factory=dict)
    offered: dict[str, list[str]] = field(default_factory=dict)
    permission_mode: str = "default"
    context: dict[str, Any] = field(default_factory=dict)
    # Set while a turn runs: where the turn reads its updates from.
    queue: asyncio.Queue | None = None
    # Title and arguments of the turn's tool calls, for approval requests,
    # which name the call only by id.
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    approvals: set[asyncio.Task] = field(default_factory=set)
    # What QwenPaw knows this session by when it uses QwenPaw's own tools.
    host_token: str = ""


class _Client:
    """The client side of the ACP connection.

    File system and terminal access are not offered to the server (the CLI
    uses its own tools), so only updates and permission requests arrive.
    """

    def __init__(self, adapter: "AgyAdapter") -> None:
        self._adapter = adapter

    def on_connect(self, conn: Any) -> None:
        """Nothing to keep: the adapter holds the connection."""
        del conn

    async def session_update(
        self,
        session_id: str,
        update: Any,
        **_: Any,
    ) -> None:
        """Pass one update to the turn that is running in the session."""
        # pylint: disable=protected-access
        self._adapter._on_update(session_id, update)

    async def request_permission(
        self,
        options: list[Any],
        session_id: str,
        tool_call: Any,
        **_: Any,
    ) -> RequestPermissionResponse:
        """Answer one permission request."""
        # pylint: disable=protected-access
        return await self._adapter._on_permission(
            session_id,
            options,
            tool_call,
        )

    async def ext_method(self, method: str, params: dict[str, Any]) -> Any:
        """Reject extension requests: none are supported."""
        del params
        raise RequestError.method_not_found(method)

    async def ext_notification(
        self,
        method: str,
        params: dict[str, Any],
    ) -> None:
        """Ignore extension notifications."""
        del method, params

    def __getattr__(self, name: str) -> Any:
        # Requests for capabilities that were not offered (fs/*, terminal/*).
        if name.startswith("_"):
            raise AttributeError(name)

        async def unsupported(*_args: Any, **_kwargs: Any) -> Any:
            raise RequestError.method_not_found(name)

        return unsupported


class AgyAdapter(HarnessAdapter):
    """Run Antigravity CLI sessions inside one QwenPaw agent workspace."""

    def __init__(
        self,
        state_dir: Path,
        binary: str | None = None,
        spawn: Callable[..., Any] | None = None,
    ) -> None:
        self._state_dir = state_dir
        self._session_path = state_dir / "agy_sessions.json"
        self._binary = binary
        self._spawn = spawn or spawn_agent_process
        self._sessions = self._load_sessions()
        self._live: dict[str, _Session] = {}
        self._by_acp_id: dict[str, _Session] = {}
        # By the directory the process was started in.  The CLI resolves
        # relative paths against its own working directory, not against the
        # directory a session names, so a session gets a server started in
        # its directory.
        self._servers: dict[str, _Server] = {}
        self._session_lock = asyncio.Lock()
        self._catalog: list[HarnessModel] = []
        self._account: dict[str, Any] | None = None
        self._account_checked_at = 0.0
        self._probe_error: Exception | None = None
        self._probe_failed_at = 0.0

    # ------------------------------------------------------------------
    # Status, login and models
    # ------------------------------------------------------------------

    @property
    def capability_unavailable_message(self) -> str | None:
        """Explain why Antigravity capability discovery is unavailable."""
        if self._resolution() is None:
            return _INSTALL_HINT
        return None

    async def status(self) -> HarnessProvider:
        """Return CLI installation and login status."""
        resolution = self._resolution()
        if resolution is None:
            return HarnessProvider(
                id=PROVIDER_ID,
                name=PROVIDER_NAME,
                available=True,
                installed=False,
                error=_INSTALL_HINT,
            )
        try:
            account = await self._probe_account()
        except _NotLoggedIn:
            return self._provider(resolution)
        except (OSError, RuntimeError, RequestError, TimeoutError) as exc:
            return self._provider(
                resolution,
                error=str(exc) or type(exc).__name__,
            )
        return self._provider(
            resolution,
            authenticated=True,
            account=account,
        )

    async def start_login(self, device_code: bool = False) -> dict[str, Any]:
        """Name the command that logs in.

        The CLI's Google login needs a terminal (it prints a link and waits
        for the code), so it cannot be started from here.
        """
        del device_code
        resolution = self._require_resolution()
        self._account_checked_at = 0.0
        self._probe_error = None
        self._probe_failed_at = 0.0
        return {
            "type": "external",
            "loginId": f"agy-{uuid.uuid4().hex}",
            "command": f"{resolution.path} acp --login",
        }

    async def logout(self) -> None:
        """Explain the provider-owned logout limitation."""
        raise HarnessOperationNotSupportedError(
            "Antigravity CLI has no non-interactive logout. Run `agy` and "
            "use /logout.",
        )

    async def models(self) -> list[HarnessModel]:
        """Return the models the logged-in account can use."""
        if self._resolution() is None:
            return []
        if not self._catalog:
            try:
                await self._probe_account(force=True)
            except _NotLoggedIn:
                return []
        return [model.model_copy() for model in self._catalog]

    # ------------------------------------------------------------------
    # Turns
    # ------------------------------------------------------------------

    async def run_turn(  # pylint: disable=invalid-overridden-method
        self,
        *,
        session_id: str,
        prompt: str,
        cwd: Path,
        settings: dict[str, Any],
        attachments: list[HarnessAttachment] | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        """Send one turn to the session and stream what the CLI reports."""
        async with self._locked_session(session_id, cwd, settings) as session:
            session.context = {
                "session_id": session_id,
                **dict(settings.get("_request_context") or {}),
            }
            session.permission_mode = str(
                settings.get("permission_mode") or "default",
            )
            if session.host_token:
                host_tools.update(
                    session.host_token,
                    task=prompt,
                    user_id=str(session.context.get("user_id") or ""),
                    channel=str(session.context.get("channel") or "console"),
                    channel_meta=dict(
                        session.context.get("channel_meta") or {},
                    ),
                )
            await self._apply_settings(session, settings)
            blocks = await self._prompt_blocks(prompt, attachments or [])
            mapper = AgyEventMapper()
            queue: asyncio.Queue = asyncio.Queue()
            session.queue = queue
            session.tools.clear()
            prompt_task = asyncio.ensure_future(
                session.server.conn.prompt(
                    prompt=blocks,
                    session_id=session.acp_id,
                ),
            )
            prompt_task.add_done_callback(
                lambda _task: queue.put_nowait(_DONE),
            )
            try:
                while True:
                    item = await queue.get()
                    if item is _DONE:
                        break
                    for event in mapper.convert(item):
                        yield event
                await asyncio.sleep(_SETTLE_SECONDS)
                while not queue.empty():
                    for event in mapper.convert(queue.get_nowait()):
                        yield event
                events, broken = self._turn_result(prompt_task, mapper)
                if broken:
                    async with self._session_lock:
                        await self._disconnect(session.server)
                for event in events:
                    yield event
            finally:
                session.queue = None
                if not prompt_task.done():
                    # Cancelled, or the caller stopped reading.
                    await asyncio.shield(
                        self._cancel_turn(session, prompt_task),
                    )

    @asynccontextmanager
    async def _locked_session(
        self,
        session_id: str,
        cwd: Path,
        settings: dict[str, Any],
    ) -> AsyncIterator[_Session]:
        """The session for a turn, with its lock held.

        While a turn waits for the lock the session may be dropped (its
        server stopped, its MCP servers changed); the turn then needs the
        session that replaced it, not the one it started waiting on.
        """
        while True:
            session = await self._session_for(session_id, cwd, settings)
            await session.lock.acquire()
            if self._live.get(session_id) is session:
                break
            session.lock.release()
        try:
            yield session
        finally:
            session.lock.release()

    def _turn_result(
        self,
        prompt_task: asyncio.Future,
        mapper: AgyEventMapper,
    ) -> tuple[list[HarnessEvent], bool]:
        """Return ``(events, server_broken)`` once the prompt has settled."""
        try:
            response = prompt_task.result()
        except RequestError as exc:
            if exc.code == _AUTH_REQUIRED:
                self._account = None
                self._account_checked_at = 0.0
                return mapper.close() + [_error(_LOGIN_HINT)], False
            return mapper.close() + [_error(_request_error_text(exc))], False
        except (OSError, RuntimeError) as exc:
            # The server went away mid-turn.
            return (
                mapper.close()
                + [_error(f"Antigravity CLI stopped unexpectedly: {exc}")],
                True,
            )
        except Exception as exc:  # pylint: disable=broad-except
            return (
                mapper.close()
                + [_error(f"Antigravity CLI failed unexpectedly: {exc}")],
                False,
            )
        reason = str(getattr(response, "stop_reason", "") or "end_turn")
        events = mapper.close()
        if reason == "cancelled":
            return (
                events + [HarnessEvent(kind=HarnessEventKind.CANCELLED)],
                False,
            )
        if reason == "refusal":
            return (
                events + [_error("The model declined to continue.")],
                False,
            )
        if reason in {"max_tokens", "max_turn_requests"}:
            events.append(
                HarnessEvent(
                    kind=HarnessEventKind.TEXT_DELTA,
                    text=(
                        "\n\n(The turn stopped at Antigravity's "
                        f"{reason.replace('_', ' ')} limit. Send a message "
                        "to continue.)"
                    ),
                ),
            )
        return (
            events + [HarnessEvent(kind=HarnessEventKind.COMPLETED)],
            False,
        )

    async def _cancel_turn(
        self,
        session: _Session,
        prompt_task: asyncio.Future,
    ) -> None:
        """Ask the server to stop the turn and wait briefly for it to."""
        for task in tuple(session.approvals):
            task.cancel()
        try:
            await session.server.conn.cancel(session_id=session.acp_id)
        except Exception:  # pylint: disable=broad-except
            logger.debug("agy: cancel request failed", exc_info=True)
        try:
            async with asyncio.timeout(_CANCEL_GRACE_SECONDS):
                await asyncio.gather(prompt_task, return_exceptions=True)
        except TimeoutError:
            prompt_task.cancel()
            async with self._session_lock:
                others_running = any(
                    other.server is session.server
                    and other is not session
                    and other.queue is not None
                    for other in self._live.values()
                )
                if others_running:
                    # The process is shared: stopping it would end the
                    # turns of other conversations.  Forget only this
                    # session; its next turn reopens the conversation.
                    logger.warning(
                        "agy: session %s did not confirm the cancel; "
                        "dropping it",
                        session.acp_id,
                    )
                    for key, live in tuple(self._live.items()):
                        if live is session:
                            del self._live[key]
                    self._by_acp_id.pop(session.acp_id, None)
                    host_tools.unregister(session.host_token)
                else:
                    logger.warning(
                        "agy: session %s did not confirm the cancel; "
                        "resetting server",
                        session.acp_id,
                    )
                    await self._disconnect(session.server)

    async def _prompt_blocks(
        self,
        prompt: str,
        attachments: list[HarnessAttachment],
    ) -> list[Any]:
        blocks: list[Any] = []
        files: list[tuple[HarnessAttachment, Path]] = []
        for attachment in attachments:
            raw_data_url = attachment.data_url or (
                str(attachment.path)
                if str(attachment.path).startswith("data:")
                else ""
            )
            if attachment.kind == HarnessAttachmentKind.IMAGE:
                if raw_data_url:
                    mime_type, encoded = _parse_data_url(raw_data_url)
                    blocks.append(image_block(encoded, mime_type))
                else:
                    local_path = _local_path(attachment.path)
                    data = await read_bytes_async(local_path)
                    mime_type = (
                        mimetypes.guess_type(local_path.name)[0] or "image/png"
                    )
                    blocks.append(
                        image_block(
                            base64.b64encode(data).decode("ascii"),
                            mime_type,
                        ),
                    )
            else:
                files.append((attachment, _local_path(attachment.path)))
        text = prompt
        if files:
            # Named in the text too: a resource link alone leaves it to the
            # model to notice that a file came with the message.
            listed = "\n".join(f"- {_resolved(path)}" for _, path in files)
            text = f"Attached files:\n{listed}\n\n{prompt}".strip()
        if text:
            blocks.insert(0, text_block(text))
        for attachment, local_path in files:
            path = _resolved(local_path)
            blocks.append(
                resource_link_block(
                    attachment.name or path.name,
                    path.as_uri(),
                    mime_type=mimetypes.guess_type(path.name)[0],
                ),
            )
        if not blocks:
            blocks.append(text_block(prompt))
        return blocks

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    async def reset_session(self, session_id: str) -> None:
        """Close and forget one conversation."""
        async with self._session_lock:
            session = self._live.pop(session_id, None)
            acp_id = self._sessions.pop(session_id, None)
            if session is not None:
                self._by_acp_id.pop(session.acp_id, None)
                host_tools.unregister(session.host_token)
                for task in tuple(session.approvals):
                    task.cancel()
                if session.queue is not None and session.server.alive:
                    try:
                        await session.server.conn.cancel(
                            session_id=session.acp_id,
                        )
                    except Exception:  # pylint: disable=broad-except
                        logger.debug(
                            "agy: cancel on reset failed",
                            exc_info=True,
                        )
                await self._close_acp_session(
                    session.server,
                    session.acp_id,
                )
            if acp_id is not None:
                await write_json_atomic_async(
                    self._session_path,
                    self._sessions,
                )

    async def stop(self) -> None:
        """Stop every server process and forget their sessions."""
        async with self._session_lock:
            for server in tuple(self._servers.values()):
                await self._disconnect(server)

    async def _session_for(
        self,
        session_id: str,
        cwd: Path,
        settings: dict[str, Any],
    ) -> _Session:
        capabilities = settings.get("_runtime_capabilities")
        if not isinstance(capabilities, HarnessRuntimeCapabilities):
            capabilities = HarnessRuntimeCapabilities()
        directory = str(cwd.resolve())
        skip_permissions = (
            str(settings.get("permission_mode") or "") == BYPASS_PERMISSIONS
        )
        host_context, host_names = await _host_tools(session_id, settings)
        key = (
            directory,
            capabilities.fingerprint,
            skip_permissions,
            host_names,
        )
        while True:
            async with self._session_lock:
                server = await self._server(
                    directory,
                    skip_permissions=skip_permissions,
                )
                session = self._live.get(session_id)
                if session is not None and session.key == key:
                    return session
                if session is None or not session.lock.locked():
                    if session is not None:
                        # The directory, the MCP servers or the approval
                        # preset's server changed: reopen the same
                        # conversation there.
                        self._live.pop(session_id, None)
                        self._by_acp_id.pop(session.acp_id, None)
                        host_tools.unregister(session.host_token)
                        await self._close_acp_session(
                            session.server,
                            session.acp_id,
                        )
                    return await self._open_session(
                        session_id=session_id,
                        cwd=cwd,
                        directory=directory,
                        key=key,
                        server=server,
                        capabilities=capabilities,
                        host_context=host_context,
                    )
                busy = session
            # Wait for the active turn to finish before replacing its
            # session; never acquire session.lock inside _session_lock.
            async with busy.lock:
                pass

    async def _open_session(  # pylint: disable=too-many-arguments
        self,
        *,
        session_id: str,
        cwd: Path,
        directory: str,
        key: tuple[Any, ...],
        server: _Server,
        capabilities: HarnessRuntimeCapabilities,
        host_context: host_tools.HostToolContext | None = None,
    ) -> _Session:
        conn = server.conn
        servers = mcp_servers(
            capabilities,
            allow_http=server.mcp_http,
            allow_sse=server.mcp_sse,
        )
        host_token = ""
        if host_context is not None:
            host_token = host_tools.register(host_context)
            servers.append(
                host_tools_server(host_token, host_tools.bridge_url()),
            )
        try:
            return await self._open_with(
                session_id=session_id,
                cwd=cwd,
                directory=directory,
                key=key,
                server=server,
                servers=servers,
                host_token=host_token,
            )
        except BaseException:
            host_tools.unregister(host_token)
            raise

    async def _open_with(  # pylint: disable=too-many-arguments
        self,
        *,
        session_id: str,
        cwd: Path,
        directory: str,
        key: tuple[Any, ...],
        server: _Server,
        servers: list[Any],
        host_token: str,
    ) -> _Session:
        conn = server.conn
        meta = await asyncio.to_thread(_session_meta, cwd)
        acp_id = self._sessions.get(session_id)
        response: Any = None
        try:
            async with asyncio.timeout(_CONNECT_TIMEOUT_SECONDS):
                if acp_id:
                    try:
                        response = await conn.resume_session(
                            cwd=directory,
                            session_id=acp_id,
                            mcp_servers=servers,
                            **meta,
                        )
                    except RequestError as exc:
                        if exc.code == _AUTH_REQUIRED:
                            raise
                        logger.warning(
                            "agy: conversation %s could not be resumed "
                            "(%s); starting a new one",
                            acp_id,
                            exc,
                        )
                        acp_id = None
                if not acp_id:
                    response = await conn.new_session(
                        cwd=directory,
                        mcp_servers=servers,
                        **meta,
                    )
                    acp_id = str(response.session_id)
        except TimeoutError as exc:
            await self._disconnect(server)
            raise RuntimeError(
                "Antigravity CLI did not open the conversation within "
                f"{_CONNECT_TIMEOUT_SECONDS} seconds.",
            ) from exc
        except OSError:
            await self._disconnect(server)
            raise
        except RequestError as exc:
            if exc.code == _AUTH_REQUIRED:
                self._account = None
                self._account_checked_at = 0.0
                raise RuntimeError(_LOGIN_HINT) from exc
            raise RuntimeError(_request_error_text(exc)) from exc
        if self._sessions.get(session_id) != acp_id:
            self._sessions[session_id] = acp_id
            await write_json_atomic_async(
                self._session_path,
                self._sessions,
            )
        session = _Session(
            acp_id=acp_id,
            key=key,
            server=server,
            host_token=host_token,
        )
        self._record_config(session, response)
        session.defaults = dict(session.config)
        self._record_catalog(response)
        self._live[session_id] = session
        self._by_acp_id[acp_id] = session
        return session

    @staticmethod
    async def _close_acp_session(server: _Server, acp_id: str) -> None:
        if not server.alive:
            return
        try:
            async with asyncio.timeout(_CANCEL_GRACE_SECONDS):
                await server.conn.close_session(session_id=acp_id)
        except Exception:  # pylint: disable=broad-except
            logger.debug("agy: closing session %s failed", acp_id)

    async def _apply_settings(
        self,
        session: _Session,
        settings: dict[str, Any],
    ) -> None:
        model = str(settings.get("model") or "").strip()
        effort = str(settings.get("reasoning_effort") or "").strip()
        offered = session.offered.get("model") or []
        if model and model not in offered:
            # A full model id such as ``gemini-4-carbon-high`` names the
            # model and the thinking level in one.
            base, _, suffix = model.rpartition("-")
            if base in offered and suffix in _EFFORTS:
                model, effort = base, effort or suffix
            else:
                raise RuntimeError(
                    f"Antigravity does not offer the model {model!r}. "
                    f"Available: {', '.join(offered) or 'none'}.",
                )
        if not model:
            model = session.defaults.get("model", "")
        mode = session.permission_mode
        if mode not in _AGY_MODES:
            # Unknown modes and the bypass preset run in the CLI's default
            # mode; the bypass answers the requests on this side.
            mode = "default"
        # The model first: it decides which thinking levels there are.
        await self._set_option_if_needed(session, "model", model)
        if not effort:
            effort = self._default_effort(session)
        await self._set_option_if_needed(session, "thought_level", effort)
        await self._set_option_if_needed(session, "mode", mode)

    async def _set_option_if_needed(
        self,
        session: _Session,
        option: str,
        value: str,
    ) -> None:
        if not value or session.config.get(option) == value:
            return
        if value not in (session.offered.get(option) or []):
            if option == "mode":
                # Going on would leave the session in whatever mode it
                # is in, which may approve more than was asked for.
                raise RuntimeError(
                    "Antigravity does not offer the permission mode "
                    f"{value!r} for this conversation, so the turn was "
                    "not started.",
                )
            # For example a thinking level the chosen model lacks.
            return
        try:
            response = await session.server.conn.set_config_option(
                config_id=option,
                session_id=session.acp_id,
                value=value,
            )
        except OSError:
            async with self._session_lock:
                await self._disconnect(session.server)
            raise
        except RequestError as exc:
            raise RuntimeError(_request_error_text(exc)) from exc
        self._record_config(session, response)

    def _default_effort(self, session: _Session) -> str:
        """Default thinking level when ``reasoning_effort`` is unset."""
        offered = session.offered.get("thought_level") or []
        if not offered:
            return ""
        active_model = session.config.get("model") or ""
        initial_effort = session.defaults.get("thought_level") or ""
        if (
            active_model == session.defaults.get("model")
            and initial_effort in offered
        ):
            return initial_effort
        for entry in self._catalog:
            if (
                entry.id == active_model
                and entry.default_reasoning_effort in offered
            ):
                return str(entry.default_reasoning_effort)
        if "medium" in offered:
            return "medium"
        return offered[0]

    @staticmethod
    def _record_config(session: _Session, response: Any) -> None:
        """Take the session's config options from a response or update.

        The list is always the whole set, and it changes with the model
        (the Orchestrator has no thinking level), so it replaces what was
        known instead of adding to it.
        """
        options = getattr(response, "config_options", None)
        if not options:
            return
        config: dict[str, str] = {}
        offered: dict[str, list[str]] = {}
        for option in options:
            option_id = str(getattr(option, "id", "") or "")
            if not option_id or not hasattr(option, "options"):
                continue
            config[option_id] = str(
                getattr(option, "current_value", "") or "",
            )
            offered[option_id] = [
                str(getattr(item, "value", "") or "")
                for item in option.options
                if getattr(item, "value", None)
            ]
        session.config = config
        session.offered = offered

    def _record_catalog(self, response: Any) -> None:
        """Remember the account's models from a session response."""
        full_ids = {
            str(model.model_id)
            for model in getattr(
                getattr(response, "models", None),
                "available_models",
                None,
            )
            or []
        }
        catalog: list[HarnessModel] = []
        for option in getattr(response, "config_options", None) or []:
            if getattr(option, "id", None) != "model":
                continue
            current = str(getattr(option, "current_value", "") or "")
            for item in getattr(option, "options", None) or []:
                value = str(getattr(item, "value", "") or "")
                if not value:
                    continue
                efforts = [
                    effort
                    for effort in _EFFORTS
                    if f"{value}-{effort}" in full_ids
                ]
                catalog.append(
                    HarnessModel(
                        id=value,
                        name=str(getattr(item, "name", "") or value),
                        description=str(
                            getattr(item, "description", "") or "",
                        ),
                        is_default=value == current,
                        reasoning_efforts=efforts,
                        default_reasoning_effort=(
                            "medium"
                            if "medium" in efforts
                            else (efforts[0] if efforts else None)
                        ),
                    ),
                )
        if catalog:
            if not any(model.is_default for model in catalog):
                catalog[0].is_default = True
            self._catalog = catalog

    # ------------------------------------------------------------------
    # The server process
    # ------------------------------------------------------------------

    async def _server(
        self,
        directory: str,
        *,
        skip_permissions: bool = False,
        timeout: float = _CONNECT_TIMEOUT_SECONDS,
    ) -> _Server:
        """Return the server started in ``directory``, starting it when
        there is none or it has exited.  Call with the session lock held."""
        key = _server_key(directory, skip_permissions)
        server = self._servers.get(key)
        if server is not None and server.alive:
            return server
        if server is not None:
            await self._disconnect(server)
        resolution = self._require_resolution()
        stack = AsyncExitStack()
        try:
            async with asyncio.timeout(timeout):
                conn, process = await stack.enter_async_context(
                    self._spawn(
                        _Client(self),
                        str(resolution.path),
                        "acp",
                        *(
                            [_SKIP_PERMISSIONS_FLAG]
                            if skip_permissions
                            else []
                        ),
                        env=_clean_agy_env(),
                        cwd=directory,
                        transport_kwargs={
                            "limit": _STDIO_LIMIT_BYTES,
                            # The server logs to stderr; an unread pipe
                            # fills up and blocks it.
                            "stderr": asyncio.subprocess.DEVNULL,
                        },
                    ),
                )
                initialized = await conn.initialize(
                    protocol_version=PROTOCOL_VERSION,
                    client_capabilities=ClientCapabilities(),
                    client_info=Implementation(
                        name="qwenpaw",
                        title="QwenPaw",
                        version=__version__,
                    ),
                )
            if initialized.protocol_version != PROTOCOL_VERSION:
                raise RuntimeError(
                    "Antigravity CLI speaks ACP protocol version "
                    f"{initialized.protocol_version}; this backend "
                    f"needs {PROTOCOL_VERSION}.",
                )
        except TimeoutError as exc:
            await _close_stack(stack)
            raise RuntimeError(
                f"Antigravity CLI did not start within {timeout:g} seconds.",
            ) from exc
        except BaseException:
            await _close_stack(stack)
            raise
        agent_caps = getattr(initialized, "agent_capabilities", None)
        mcp_caps = getattr(agent_caps, "mcp_capabilities", None)
        server = _Server(
            conn=conn,
            process=process,
            stack=stack,
            directory=directory,
            mcp_http=bool(getattr(mcp_caps, "http", False)),
            mcp_sse=bool(getattr(mcp_caps, "sse", False)),
            skip_permissions=skip_permissions,
            key=key,
        )
        self._servers[key] = server
        return server

    async def _disconnect(self, server: _Server) -> None:
        """Stop one server and drop the sessions that lived on it."""
        key = server.key or server.directory
        if self._servers.get(key) is server:
            del self._servers[key]
        for session_id, session in tuple(self._live.items()):
            if session.server is not server:
                continue
            for task in tuple(session.approvals):
                task.cancel()
            del self._live[session_id]
            self._by_acp_id.pop(session.acp_id, None)
            host_tools.unregister(session.host_token)
        await _close_stack(server.stack)

    async def _probe_account(self, force: bool = False) -> dict[str, Any]:
        """Check the login by opening a session, and read what it offers.

        Opening a session is the only thing the server refuses when nobody
        is logged in; a session nobody prompts leaves no conversation
        behind.
        """
        fresh = (
            time.monotonic() - self._account_checked_at
            < _ACCOUNT_CACHE_SECONDS
        )
        if self._account is not None and fresh and not force:
            return dict(self._account)
        if (
            not force
            and self._probe_error is not None
            and time.monotonic() - self._probe_failed_at
            < _PROBE_FAILURE_CACHE_SECONDS
        ):
            raise self._probe_error
        try:
            account = await self._probe_account_now()
        except (OSError, RuntimeError, TimeoutError) as exc:
            self._probe_error = exc
            self._probe_failed_at = time.monotonic()
            raise
        self._probe_error = None
        return account

    async def _probe_account_now(self) -> dict[str, Any]:
        async with self._session_lock:
            # Any running server knows the account; none running means one
            # is started in the adapter's own directory.
            server = next(
                (item for item in self._servers.values() if item.alive),
                None,
            )
            started_for_probe = server is None
            if server is None:
                self._state_dir.mkdir(parents=True, exist_ok=True)
                server = await self._server(
                    str(self._state_dir),
                    timeout=_PROBE_TIMEOUT_SECONDS,
                )
            try:
                async with asyncio.timeout(_PROBE_TIMEOUT_SECONDS):
                    response = await server.conn.new_session(
                        cwd=server.directory,
                    )
                await self._close_acp_session(
                    server,
                    str(response.session_id),
                )
                self._record_catalog(response)
                account: dict[str, Any] = {"type": "google"}
                meta = getattr(response, "field_meta", None) or {}
                tier = (meta.get("antigravity") or {}).get("tier") or {}
                if tier.get("name"):
                    account["plan"] = str(tier["name"])
                self._account = account
                self._account_checked_at = time.monotonic()
                return dict(account)
            except TimeoutError as exc:
                self._account = None
                await self._disconnect(server)
                raise RuntimeError(
                    "Antigravity CLI did not answer within "
                    f"{_PROBE_TIMEOUT_SECONDS} seconds.",
                ) from exc
            except OSError:
                self._account = None
                await self._disconnect(server)
                raise
            except RequestError as exc:
                self._account = None
                if exc.code == _AUTH_REQUIRED:
                    raise _NotLoggedIn() from exc
                raise RuntimeError(_request_error_text(exc)) from exc
            finally:
                # Do not keep a probe-only daemon running: stopping it saves
                # memory and ensures a fresh process picks up credentials
                # written by `agy acp --login`.
                if started_for_probe and not any(
                    item.server is server for item in self._live.values()
                ):
                    await self._disconnect(server)

    # ------------------------------------------------------------------
    # Callbacks from the server
    # ------------------------------------------------------------------

    def _on_update(self, acp_id: str, update: Any) -> None:
        session = self._by_acp_id.get(acp_id)
        if session is None:
            return
        kind = getattr(update, "session_update", None)
        if kind == "config_option_update":
            self._record_config(session, update)
            return
        if kind in {"tool_call", "tool_call_update"}:
            call_id = str(getattr(update, "tool_call_id", "") or "")
            known = session.tools.setdefault(call_id, {})
            for name in ("title", "kind", "raw_input"):
                value = getattr(update, name, None)
                if value is not None:
                    known[name] = value
        if session.queue is not None:
            session.queue.put_nowait(update)

    async def _on_permission(
        self,
        acp_id: str,
        options: list[Any],
        tool_call: Any,
    ) -> RequestPermissionResponse:
        session = self._by_acp_id.get(acp_id)
        allow = _option(options, "allow_once", "allow_always")
        reject = _option(options, "reject_once", "reject_always")
        if session is None or session.queue is None:
            logger.warning(
                "agy: permission request for %s session %s was cancelled",
                "an unknown" if session is None else "an idle",
                acp_id,
            )
            return _cancelled()
        if session.permission_mode == BYPASS_PERMISSIONS:
            return _selected(allow) if allow is not None else _cancelled()
        if allow is not None and _is_host_tool(session, tool_call):
            # QwenPaw's own tools: an agent on QwenPaw's runtime uses them
            # without being asked either.
            return _selected(allow)
        ask = asyncio.ensure_future(self._ask_user(session, tool_call))
        session.approvals.add(ask)
        try:
            approved = await ask
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            # The turn was cancelled while the user was being asked.
            return _cancelled()
        except Exception:  # pylint: disable=broad-except
            # Nobody could be asked: that is a refusal.  An exception here
            # would reach the CLI as a protocol error instead.
            logger.warning(
                "agy: asking for approval failed; refusing",
                exc_info=True,
            )
            approved = False
        finally:
            session.approvals.discard(ask)
        if approved and allow is not None:
            return _selected(allow)
        # Choosing the reject option lets the turn go on and tell the
        # model; "cancelled" would end the turn there.
        return _selected(reject) if reject is not None else _cancelled()

    async def _ask_user(self, session: _Session, tool_call: Any) -> bool:
        """Put one permission request to the user through QwenPaw."""
        call_id = str(getattr(tool_call, "tool_call_id", "") or "")
        known = session.tools.get(call_id) or {}
        title = str(
            getattr(tool_call, "title", None) or known.get("title") or "tool",
        )
        kind = str(
            getattr(tool_call, "kind", None) or known.get("kind") or "",
        )
        raw_input = getattr(tool_call, "raw_input", None)
        if raw_input is None:
            raw_input = known.get("raw_input")
        context = session.context
        agent_id = str(context.get("agent_id") or "default")
        qwenpaw_session_id = str(context.get("session_id") or "")
        summary = ApprovalRequestSummary(
            source_type=PROVIDER_ID,
            name=title,
            severity="high" if kind in _RISKY_KINDS else "medium",
            result_summary=_input_summary(raw_input) or title,
            payload={
                "provider": PROVIDER_ID,
                "provider_item_id": call_id,
                "tool_name": title,
                "tool_kind": kind,
                "input": raw_input,
            },
        )
        service = get_approval_service()
        pending = await service.create_pending_summary(
            session_id=qwenpaw_session_id,
            root_session_id=str(
                context.get("root_session_id") or qwenpaw_session_id,
            ),
            owner_agent_id=str(context.get("root_agent_id") or agent_id),
            user_id=str(context.get("user_id") or "default"),
            channel=str(context.get("channel") or "console"),
            agent_id=agent_id,
            summary=summary,
        )
        decision = await service.wait_for_approval(
            pending,
            pending.timeout_seconds,
        )
        return decision == ApprovalDecision.APPROVED

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolution(self) -> AgyBinaryResolution | None:
        return resolve_agy_binary_info(self._binary)

    def _require_resolution(self) -> AgyBinaryResolution:
        resolution = self._resolution()
        if resolution is None:
            raise RuntimeError("Antigravity CLI executable was not found.")
        return resolution

    def _provider(
        self,
        resolution: AgyBinaryResolution,
        *,
        authenticated: bool = False,
        account: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> HarnessProvider:
        return HarnessProvider(
            id=PROVIDER_ID,
            name=PROVIDER_NAME,
            available=True,
            installed=True,
            authenticated=authenticated,
            account=account,
            runtime_path=str(resolution.path),
            runtime_source=resolution.source,
            error=error,
        )

    def _load_sessions(self) -> dict[str, str]:
        try:
            raw = read_json(self._session_path)
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(key): str(value) for key, value in raw.items() if key and value
        }


class _NotLoggedIn(Exception):
    """The server refused to open a session without a login."""


async def _close_stack(stack: AsyncExitStack) -> None:
    try:
        await stack.aclose()
    except Exception:  # pylint: disable=broad-except
        logger.debug("agy: stopping the server failed", exc_info=True)


def _clean_agy_env(
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Copy the environment while stripping parent Antigravity IPC vars.

    When QwenPaw is launched from an Antigravity IDE terminal or ``agy``
    subshell, inherited ``ANTIGRAVITY_LS_ADDRESS`` /
    ``ANTIGRAVITY_CSRF_TOKEN`` / ``ANTIGRAVITY_AGENT`` variables make child
    ``agy acp`` processes attach to the parent session instead of booting
    their own backend.
    """
    source = base_env if base_env is not None else os.environ
    return {
        key: value
        for key, value in source.items()
        if not key.startswith("ANTIGRAVITY_")
        or key == "ANTIGRAVITY_APP_DATA_DIR"
    }


async def _host_tools(
    session_id: str,
    settings: dict[str, Any],
) -> tuple[host_tools.HostToolContext | None, tuple[str, ...]]:
    """The conversation QwenPaw's own tools would act for, and which of
    them the agent may use; nothing when it may use none."""
    request = dict(settings.get("_request_context") or {})
    agent_id = str(request.get("agent_id") or "")
    if not agent_id:
        return None, ()
    try:
        agent_config, agent_ids = await host_tools.load_agent(agent_id)
        names = tuple(host_tools.enabled_tools(agent_config, agent_ids))
    except Exception:  # pylint: disable=broad-except
        logger.warning(
            "agy: could not read agent %s; its QwenPaw tools are left out",
            agent_id,
            exc_info=True,
        )
        return None, ()
    if not names:
        return None, ()
    return (
        host_tools.HostToolContext(
            agent_id=agent_id,
            session_id=session_id,
            user_id=str(request.get("user_id") or ""),
            channel=str(request.get("channel") or "console"),
            channel_meta=dict(request.get("channel_meta") or {}),
        ),
        names,
    )


def _is_host_tool(session: _Session, tool_call: Any) -> bool:
    """Whether a permission request is for one of QwenPaw's own tools.

    The CLI names an MCP tool ``mcp_<server>_<tool>``, and puts a short
    hash after the server name when two sessions bring a server of the
    same name.
    """
    call_id = str(getattr(tool_call, "tool_call_id", "") or "")
    title = str(
        getattr(tool_call, "title", None)
        or (session.tools.get(call_id) or {}).get("title")
        or "",
    )
    return _HOST_TOOL_TITLE.fullmatch(title) is not None


def _server_key(directory: str, skip_permissions: bool) -> str:
    """Where a server is kept: one per directory and kind."""
    return f"{directory}\0unattended" if skip_permissions else directory


def _session_meta(directory: Path) -> dict[str, Any]:
    """The ``_meta`` a session is opened with (the SDK takes it as
    keyword arguments): the host rules and the agent's memory files.

    Reads files, so call it off the event loop.
    """
    sections = [_HOST_RULES]
    memory = _workspace_memory(directory)
    if memory:
        sections.append(f"{_MEMORY_RULES}\n\n{memory}")
    return {
        "antigravity": {"systemPrompt": {"append": "\n\n".join(sections)}},
    }


def _workspace_memory(directory: Path) -> str:
    """The workspace's memory files, each under its own tag."""
    parts: list[str] = []
    for name in _MEMORY_FILES:
        try:
            text = (directory / name).read_text(
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            continue
        text = text.strip()
        if not text:
            continue
        if len(text) > _MAX_MEMORY_FILE_CHARS:
            text = (
                text[:_MAX_MEMORY_FILE_CHARS]
                + f"\n… ({name} is longer; read the file for the rest)"
            )
        parts.append(f"<{name}>\n{text}\n</{name}>")
    return "\n\n".join(parts)


def _error(text: str) -> HarnessEvent:
    return HarnessEvent(kind=HarnessEventKind.ERROR, text=text)


def _request_error_text(exc: RequestError) -> str:
    """The server's message, with the detail it puts in ``data``."""
    text = str(exc) or "Antigravity CLI reported an error."
    data = exc.data
    detail = ""
    if isinstance(data, dict):
        detail = str(data.get("details") or data.get("message") or "")
    elif isinstance(data, str):
        detail = data
    if detail and detail not in text:
        text = f"{text}: {detail}"
    return text


def _local_path(path: Path) -> Path:
    raw = str(path)
    if raw.startswith("file:"):
        local = file_url_to_local_path(raw)
        if local:
            return Path(local).expanduser()
    return path.expanduser()


def _parse_data_url(data_url: str) -> tuple[str, str]:
    header, sep, payload = data_url.partition(",")
    if not sep or not payload:
        raise RuntimeError("Invalid inline image data URL.")
    meta = header[5:]  # strip "data:"
    parts = [part.strip() for part in meta.split(";") if part.strip()]
    mime_type = (
        parts[0]
        if parts and "/" in parts[0] and parts[0] != "base64"
        else "image/png"
    )
    if "base64" in parts:
        return mime_type, payload.strip()
    return mime_type, base64.b64encode(unquote_to_bytes(payload)).decode(
        "ascii",
    )


def _resolved(path: Path) -> Path:
    return _local_path(path).resolve(strict=False)


def _option(options: list[Any], *kinds: str) -> Any:
    """The first offered option of the first kind that is offered."""
    for kind in kinds:
        for option in options or []:
            if getattr(option, "kind", None) == kind:
                return option
    return None


def _selected(option: Any) -> RequestPermissionResponse:
    return RequestPermissionResponse(
        outcome=AllowedOutcome(
            option_id=str(option.option_id),
            outcome="selected",
        ),
    )


def _cancelled() -> RequestPermissionResponse:
    return RequestPermissionResponse(
        outcome=DeniedOutcome(outcome="cancelled"),
    )


def _input_summary(raw_input: Any) -> str:
    """What the tool is about to do, for the approval card."""
    if isinstance(raw_input, dict):
        for key in ("CommandLine", "command", "command_line"):
            value = raw_input.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return json.dumps(raw_input, ensure_ascii=False, default=str)[:2000]
    if raw_input is None:
        return ""
    return str(raw_input)[:2000]


__all__ = ["AgyAdapter", "BYPASS_PERMISSIONS", "PROVIDER_ID", "PROVIDER_NAME"]
