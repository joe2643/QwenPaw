# -*- coding: utf-8 -*-
"""Antigravity CLI (``agy acp``) chat-completions model wrapper.

Routes ``chat.completions.create`` calls directly to ``agy acp`` over
stdio JSON-RPC using the official Python ``agent-client-protocol`` SDK.

Features:
* **Stateful multi-turn sessions**: When ``agent_id`` and ``session_id``
  ContextVars are present, conversations reuse a live ``agy acp`` session
  (``seed_full`` on first turn or history/env drift, ``ship_tail`` on
  subsequent turns), serialized per conversation key.
* **Ephemeral fallback**: When ContextVars are absent (e.g. background
  title generation, compaction, connection checks, or standalone calls),
  automatically runs an isolated one-shot ``agy acp`` session and reaps
  it on completion.
* **Multimodal images**: Translates base64 images and resource links to
  native ACP ``ImageContentBlock`` / ``ResourceContentBlock`` payloads.
* **Tool & reasoning visibility**: Streams ``AgentThoughtChunk`` and
  ``[agy: tool({...})]`` previews over ``reasoning_content`` while
  forwarding ``AgentMessageChunk`` as assistant ``content``.
* **Permission safety**: Enforces ACP hard-block rules via
  :class:`~qwenpaw.agents.acp.permissions.ACPPermissionAdapter` before
  auto-approving routine workspace tool permissions.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import logging
import os
import shutil
import time
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, NoReturn

import openai
from acp import (
    PROTOCOL_VERSION,
    RequestError,
    image_block,
    resource_link_block,
    session_notification,
    spawn_agent_process,
    text_block,
)
from acp.contrib.session_state import (
    SessionAccumulator,
    SessionSnapshotUnavailableError,
)
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    ClientCapabilities,
    Implementation,
    RequestPermissionResponse,
    ToolCallProgress,
    ToolCallStart,
)
from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from ..agents.acp.node_runtime import build_acp_process_env
from ..agents.acp.permissions import ACPPermissionAdapter
from ..agents.acp.service import _kill_process_tree
from .acpx_translate import (
    StreamState,
    _STOP_REASON_MAP,
    _TERMINAL_TOOL_STATUSES,
    _chat_chunk,
    _has_meaningful_args,
    extract_tail_from_history,
    render_history_for_seed,
)
from .claude_acpx_model import (
    _detect_effort,
    _extract_system_prompt,
    _extract_tool_names,
)
from .claude_acpx_session_registry import (
    env_hash as compute_env_hash,
    history_hash,
)

logger = logging.getLogger(__name__)
_DEFAULT_SPAWN = spawn_agent_process

AGY_BIN_ENV_VAR = "QWENPAW_AGY_BIN"
TURN_IDLE_TIMEOUT_ENV_VAR = "QWENPAW_AGY_TURN_IDLE_TIMEOUT"
_SKIP_GUARDIAN_ENV_VARS = (
    "QWENPAW_AGY_SKIP_GUARDIAN",
    "COPAW_ACPX_SKIP_GUARDIAN",
)
_TRUTHY = frozenset({"1", "true", "yes", "on", "y", "t"})
_DEFAULT_SESSION_CAP = 64
_DEFAULT_STDIO_LIMIT_BYTES = 50 * 1024 * 1024
_DEFAULT_TURN_TIMEOUT_SECONDS = 300.0
_CONNECT_TIMEOUT_SECONDS = 60.0
_SKIP_PERMISSIONS_FLAG = "--dangerously-skip-permissions"
_AUTH_REQUIRED_CODE = -32000
_MAX_SESSIONS_PER_CONVERSATION = 2
_MAX_WAIT_REMINDERS_PER_TURN = 4
_MAX_RUNNING_ITEM_CHARS = 300
_VALID_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_HEARTBEAT = object()
_PROVIDER_HOST_RULES = (
    "You are running inside QwenPaw, an automated host. After the last "
    "message of your turn nobody sends another message until a person or "
    "another agent decides to, so a turn that ends early leaves its work "
    "unreported. Do not end a turn while a non-daemon background command, "
    "subagent, or workflow you started is still running: wait for it to "
    "finish, read its result, and report it in the same turn. "
    "For self-contained text-transformation prompts (such as conversation "
    "summarization, compaction, or title generation) where all input is "
    "already provided in the prompt and no workspace inspection is requested, "
    "answer directly from the provided text without exploring files or "
    "running shell commands."
)
_WAIT_REMINDER = (
    "[Automatic message from QwenPaw, the host. It is not from the user.] "
    "Your turn ended while the following was still running in the "
    "background:\n{items}\n"
    "In this host nothing starts the conversation again when it finishes "
    "or comes due. Only your last message is handed over as the result of "
    "the task, and the task is then reported as finished. So stay in this "
    "turn: wait by running a short blocking command (for example "
    "`sleep 9`, kept shorter than the wait-before-async limit so that it "
    "stays in the foreground), then check the status; repeat until it has "
    "finished, read its result, carry on with the task you were given and "
    "end with your complete report. If it is meant to keep running after "
    "the turn, as a server is, do not wait: write your complete report "
    "again as your last message and say in it that this keeps running."
)
_MAX_INLINE_IMAGE_BYTES = 20 * 1024 * 1024
_LOCAL_IMAGE_MIMES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_PENDING_CLEANUP_TASKS: set[asyncio.Task[Any]] = set()


class AgyAcpError(RuntimeError):
    """Raised when ``agy acp`` fails to start, handshake, or finish."""


class AgyAcpTimeoutError(AgyAcpError, TimeoutError):
    """Raised when ``agy acp`` exceeds startup or turn idle timeout."""


class AgyAcpConnectionError(AgyAcpError, ConnectionError):
    """Raised when the ``agy acp`` subprocess exits or disconnects."""


def resolve_agy_binary(explicit: str | None = None) -> str | None:
    """Locate the ``agy`` executable from explicit arg, env, or PATH."""
    candidate = (
        (explicit or "").strip()
        or os.environ.get(AGY_BIN_ENV_VAR, "").strip()
        or "agy"
    )
    if os.path.sep in candidate or (
        os.path.altsep and os.path.altsep in candidate
    ):
        return (
            candidate
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK)
            else None
        )
    return shutil.which(candidate)


def _skip_guardian_enabled() -> bool:
    for env_name in _SKIP_GUARDIAN_ENV_VARS:
        if os.environ.get(env_name, "").strip().lower() in _TRUTHY:
            return True
    return False


def _should_skip_permissions(agent_id: str | None) -> bool:
    """Return whether ``agy acp`` should skip internal permission prompts."""
    if _skip_guardian_enabled():
        return True
    if not agent_id:
        return False
    try:
        from ..config.config import load_agent_config

        cfg = load_agent_config(agent_id)
        return str(getattr(cfg, "approval_level", "") or "").upper() == "OFF"
    except Exception:  # noqa: BLE001
        return False


def _resolve_session_cwd(agent_id: str | None) -> str:
    """Resolve the workspace directory for an ``agy acp`` session."""
    from ..config.context import get_current_workspace_dir

    ws_dir = get_current_workspace_dir()
    if ws_dir is not None:
        return str(ws_dir.resolve())
    if agent_id:
        try:
            from ..config import load_config

            profile = (load_config().agents.profiles or {}).get(agent_id)
            raw_ws = (
                getattr(profile, "workspace_dir", None) if profile else None
            )
            if raw_ws:
                resolved = Path(raw_ws).expanduser().resolve()
                if resolved.is_dir():
                    return str(resolved)
        except Exception:  # noqa: BLE001
            pass
    return os.getcwd()


def _normalize_model_and_effort(
    model_id: str,
    effort: str | None,
) -> tuple[str, str | None]:
    """Normalize ``base:effort`` aliases to ACP model IDs and efforts."""
    clean = (model_id or "").strip()
    if ":" not in clean:
        return clean, effort
    base, _, suffix = clean.rpartition(":")
    suffix_lower = suffix.strip().lower()
    if not base or suffix_lower not in _VALID_EFFORTS:
        return clean, effort
    if "orchestrator" in base:
        return base, effort
    return f"{base}-{suffix_lower}", effort or suffix_lower


def _resolve_turn_timeout() -> float:
    raw_env = os.environ.get(TURN_IDLE_TIMEOUT_ENV_VAR, "").strip()
    if raw_env:
        try:
            parsed = float(raw_env)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    try:
        from ..config import load_config

        return float(load_config().acpx_provider.turn_timeout_seconds)
    except Exception:  # noqa: BLE001
        return _DEFAULT_TURN_TIMEOUT_SECONDS


async def _attach_host_tools(
    *,
    agent_id: str,
    session_id: str,
) -> tuple[str, list[Any]]:
    """Attach QwenPaw host-tools MCP server when inside a live app process."""
    try:
        from ..agents.tools.agent_management import read_runtime_api
        from ..config import utils as config_utils

        in_live_server = (
            getattr(config_utils, "_runtime_last_api", None) is not None
            or read_runtime_api() is not None
        )
        if not in_live_server:
            return "", []

        from ..app import agent_context
        from ..harnesses import host_tools
        from ..harnesses.agy.projection import host_tools_server

        agent_config, agent_ids = await host_tools.load_agent(agent_id)
        if not host_tools.enabled_tools(agent_config, agent_ids):
            return "", []

        context = host_tools.HostToolContext(
            agent_id=agent_id,
            session_id=session_id,
            user_id=str(agent_context.get_current_user_id() or ""),
            channel=str(agent_context.get_current_channel() or "console"),
            channel_meta=dict(agent_context.get_current_channel_meta() or {}),
        )
        token = host_tools.register(context)
        return token, [host_tools_server(token, host_tools.bridge_url())]
    except Exception:  # noqa: BLE001
        logger.debug(
            "agy-acp: skipping host_tools attachment for %s/%s",
            agent_id,
            session_id,
            exc_info=True,
        )
        return "", []


def _refresh_host_tools_context(token: str) -> None:
    """Refresh per-turn caller metadata on an active host-tools token."""
    if not token:
        return
    try:
        from ..app import agent_context
        from ..harnesses import host_tools

        host_tools.update(
            token,
            user_id=str(agent_context.get_current_user_id() or ""),
            channel=str(agent_context.get_current_channel() or "console"),
            channel_meta=dict(agent_context.get_current_channel_meta() or {}),
        )
    except Exception:  # noqa: BLE001
        pass


def _unregister_host_tools(token: str) -> None:
    """Unregister a host-tools token if one was allocated for the session."""
    if not token:
        return
    try:
        from ..harnesses import host_tools

        host_tools.unregister(token)
    except Exception:  # noqa: BLE001
        pass


def _try_inline_file_image(uri: str) -> Any | None:
    """Inline a local ``file://`` image URI as an ACP ``ImageContentBlock``."""
    if not uri.startswith("file://"):
        return None
    try:
        parsed = urllib.parse.urlparse(uri)
        local_path = Path(urllib.request.url2pathname(parsed.path))
        mime = _LOCAL_IMAGE_MIMES.get(local_path.suffix.lower())
        if not mime or not local_path.is_file():
            return None
        size = local_path.stat().st_size
        if size <= 0 or size > _MAX_INLINE_IMAGE_BYTES:
            return None
        encoded = base64.b64encode(local_path.read_bytes()).decode("ascii")
        return image_block(data=encoded, mime_type=mime, uri=uri)
    except OSError:
        return None


def prompt_blocks_to_acp_models(blocks: list[dict[str, Any]]) -> list[Any]:
    """Convert normalized ACP block dicts into ``acp`` SDK ContentBlocks."""
    models: list[Any] = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            models.append(text_block(str(block.get("text", ""))))
        elif kind == "image":
            data = str(block.get("data", ""))
            mime_type = str(block.get("mimeType") or "image/png")
            uri = block.get("uri")
            if data:
                models.append(
                    image_block(
                        data=data,
                        mime_type=mime_type,
                        uri=str(uri) if uri else None,
                    ),
                )
            elif uri:
                inlined = _try_inline_file_image(str(uri))
                if inlined is not None:
                    models.append(inlined)
                else:
                    models.append(
                        resource_link_block(
                            name="image",
                            uri=str(uri),
                            mime_type=mime_type,
                        ),
                    )
        elif kind == "resource_link":
            uri = str(block.get("uri") or "")
            if uri:
                inlined = _try_inline_file_image(uri)
                if inlined is not None:
                    models.append(inlined)
                else:
                    name = str(
                        block.get("name")
                        or os.path.basename(uri)
                        or "resource",
                    )
                    models.append(resource_link_block(name=name, uri=uri))
    if not models:
        models.append(text_block(""))
    return models


def _extract_content_text(content: Any) -> str:
    """Extract text from an ACP content block or dict."""
    if content is None:
        return ""
    if hasattr(content, "text") and isinstance(
        getattr(content, "text", None),
        str,
    ):
        return str(content.text)
    if isinstance(content, dict):
        if content.get("type") == "text" and isinstance(
            content.get("text"),
            str,
        ):
            return str(content["text"])
        return ""
    if isinstance(content, list):
        return "".join(_extract_content_text(item) for item in content)
    return ""


class _AgyAcpClient:
    """ACP client callback bridge pushing deltas into the turn queue."""

    _ALLOW_OPTION_KIND_PREFERENCE = ("allow_once", "allow_always")
    _ALLOW_OPTION_ID_PREFERENCE = (
        "allow_once",
        "allow_always",
        "allow",
        "yes",
        "approve",
    )

    def __init__(self, *, cwd: str) -> None:
        self._cwd = cwd
        self._permission_adapter = ACPPermissionAdapter(cwd=cwd, trusted=True)
        self._session_acc = SessionAccumulator()
        self._queue: asyncio.Queue[Any] | None = None
        self._tool_calls: dict[str, dict[str, Any]] = {}

    def on_connect(self, conn: Any) -> None:
        """Accept ACP connection lifecycle callback."""
        del conn

    def begin_turn(
        self,
        *,
        cwd: str,
        queue: asyncio.Queue[Any],
    ) -> None:
        if cwd and cwd != self._cwd:
            self._cwd = cwd
            self._permission_adapter = ACPPermissionAdapter(
                cwd=cwd,
                trusted=True,
            )
        self._queue = queue
        self._tool_calls = {}
        self._session_acc = SessionAccumulator()

    def end_turn(self) -> None:
        self._queue = None

    @staticmethod
    def _format_running_item(tc: dict[str, Any]) -> str:
        name = str(tc.get("name") or "tool").strip()
        raw_input = tc.get("raw_input")
        summary = ""
        if isinstance(raw_input, dict):
            for key in ("CommandLine", "command", "command_line"):
                val = raw_input.get(key)
                if isinstance(val, str) and val.strip():
                    summary = val.strip()
                    break
            if not summary and raw_input:
                summary = json.dumps(
                    raw_input,
                    ensure_ascii=False,
                    default=str,
                )
        elif raw_input is not None:
            summary = str(raw_input)
        text = summary or name
        text = " ".join(text.split()) or "a tool call"
        if len(text) > _MAX_RUNNING_ITEM_CHARS:
            text = text[:_MAX_RUNNING_ITEM_CHARS] + "…"
        return f"`{text}`"

    def running_background_calls(self) -> list[str]:
        """Return labels of non-daemon tool calls still ``in_progress``."""
        items: list[str] = []
        for tc in self._tool_calls.values():
            if tc.get("status") != "in_progress":
                continue
            raw_input = tc.get("raw_input")
            if (
                isinstance(raw_input, dict)
                and raw_input.get("IsDaemon") is True
            ):
                continue
            items.append(self._format_running_item(tc))
        return items

    def _prior_tool_state(self, tool_call: Any) -> Any:
        if isinstance(tool_call, dict):
            call_id = tool_call.get("toolCallId") or tool_call.get(
                "tool_call_id",
            )
        else:
            call_id = getattr(tool_call, "tool_call_id", None)
        call_id_str = str(call_id or "").strip()
        if not call_id_str:
            return None
        try:
            return self._session_acc.snapshot().tool_calls.get(call_id_str)
        except SessionSnapshotUnavailableError:
            return None

    @classmethod
    def _pick_allow_option(
        cls,
        options: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        for preferred_kind in cls._ALLOW_OPTION_KIND_PREFERENCE:
            for opt in options:
                if (
                    isinstance(opt, dict)
                    and str(opt.get("kind") or "").lower() == preferred_kind
                ):
                    return opt
        by_id = {
            str(opt.get("optionId") or opt.get("option_id") or "").lower(): opt
            for opt in options
            if isinstance(opt, dict)
        }
        for preferred_id in cls._ALLOW_OPTION_ID_PREFERENCE:
            if preferred_id in by_id:
                return by_id[preferred_id]
        for opt in options:
            if not isinstance(opt, dict):
                continue
            opt_id = str(opt.get("optionId") or opt.get("option_id") or "")
            if "allow" in opt_id.lower():
                return opt
        return None

    def _emit_heartbeat(self) -> None:
        if self._queue is not None:
            self._queue.put_nowait(_HEARTBEAT)

    async def request_permission(
        self,
        options: list[Any],
        session_id: str,
        tool_call: Any,
        **_: Any,
    ) -> RequestPermissionResponse:
        _ = session_id
        self._emit_heartbeat()
        try:
            adapter = self._permission_adapter
            prior_state = self._prior_tool_state(tool_call)
            if not _skip_guardian_enabled() and adapter.is_hard_blocked(
                tool_call,
                prior_state=prior_state,
            ):
                logger.warning(
                    "agy-acp: hard-blocked tool call permission denied",
                )
                return adapter.cancelled_response()

            suspended = adapter.build_suspended_permission(
                agent="agy",
                tool_call=tool_call,
                options=options,
                prior_state=prior_state,
            )
            selected = self._pick_allow_option(suspended.options)
            if selected is not None:
                return adapter.selected_response(selected)
            return adapter.cancelled_response()
        finally:
            self._emit_heartbeat()

    async def session_update(
        self,
        session_id: str,
        update: Any,
        **_: Any,
    ) -> None:
        queue = self._queue
        if queue is None:
            return

        if isinstance(update, AgentMessageChunk):
            text = _extract_content_text(update.content)
            queue.put_nowait({"content": text} if text else _HEARTBEAT)
            return

        if isinstance(update, AgentThoughtChunk):
            text = _extract_content_text(update.content)
            queue.put_nowait(
                {"reasoning_content": text} if text else _HEARTBEAT,
            )
            return

        if isinstance(update, ToolCallStart):
            try:
                self._session_acc.apply(
                    session_notification(session_id, update),
                )
            except Exception:  # noqa: BLE001
                pass
            call_id = str(
                getattr(update, "tool_call_id", "")
                or f"call_{uuid.uuid4().hex[:12]}",
            )
            name = str(getattr(update, "title", None) or "tool")
            raw_input = getattr(update, "raw_input", None)
            status = str(getattr(update, "status", "") or "")
            self._tool_calls[call_id] = {
                "name": name,
                "raw_input": raw_input,
                "status": status,
                "preview_emitted": False,
            }
            if _has_meaningful_args(raw_input):
                args_repr = json.dumps(raw_input, ensure_ascii=False)
                self._tool_calls[call_id]["preview_emitted"] = True
                queue.put_nowait(
                    {"reasoning_content": f"\n[agy: {name}({args_repr})]\n"},
                )
            else:
                queue.put_nowait(_HEARTBEAT)
            return

        if isinstance(update, ToolCallProgress):
            try:
                self._session_acc.apply(
                    session_notification(session_id, update),
                )
            except Exception:  # noqa: BLE001
                pass
            call_id = str(getattr(update, "tool_call_id", "") or "")
            raw_input = getattr(update, "raw_input", None)
            status = str(getattr(update, "status", "") or "")
            title = getattr(update, "title", None)
            tc = self._tool_calls.get(call_id)
            if tc is None and call_id:
                tc = {
                    "name": str(title or "tool"),
                    "raw_input": raw_input,
                    "status": status,
                    "preview_emitted": False,
                }
                self._tool_calls[call_id] = tc
            elif tc is not None:
                if status:
                    tc["status"] = status
                if raw_input is not None:
                    tc["raw_input"] = raw_input
                if title:
                    tc["name"] = str(title)

            emitted = False
            if tc is not None and not tc["preview_emitted"]:
                if _has_meaningful_args(raw_input):
                    args_repr = json.dumps(raw_input, ensure_ascii=False)
                    tc["preview_emitted"] = True
                    queue.put_nowait(
                        {
                            "reasoning_content": (
                                f"\n[agy: {tc['name']}({args_repr})]\n"
                            ),
                        },
                    )
                    emitted = True
                elif status in _TERMINAL_TOOL_STATUSES:
                    tc["preview_emitted"] = True
                    queue.put_nowait(
                        {
                            "reasoning_content": (
                                f"\n[agy: {tc['name']}({{}})]\n"
                            ),
                        },
                    )
                    emitted = True
            if not emitted:
                queue.put_nowait(_HEARTBEAT)
            return

        queue.put_nowait(_HEARTBEAT)

    async def ext_method(
        self,
        method: str,
        params: dict[str, Any],
    ) -> NoReturn:
        _ = params
        raise RequestError(
            code=-32601,
            message=f"Unsupported ACP extension method: {method}",
        )

    async def ext_notification(
        self,
        method: str,
        params: dict[str, Any],
    ) -> None:
        _ = (method, params)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        async def unsupported(*_args: Any, **_kwargs: Any) -> Any:
            raise RequestError.method_not_found(name)

        return unsupported


@dataclass
class _AgySession:
    key: tuple[str, ...] | None
    acp_session_id: str
    cwd: str
    env_hash: str
    model_id: str
    conn: Any
    process: Any
    client: _AgyAcpClient
    exit_stack: AsyncExitStack
    last_shipped_idx: int = 0
    last_msg_chain_hash: str = ""
    last_effort: str | None = None
    last_usage_totals: tuple[int, int, int] = (0, 0, 0)
    last_used_at: float = field(default_factory=time.monotonic)
    ephemeral: bool = False
    auth_fingerprint: str = ""
    skip_permissions: bool = False
    wedged: bool = False
    host_token: str = ""


@dataclass(frozen=True)
class _AgyTurnPlan:
    session: _AgySession
    mode: str  # "seed_full" | "ship_tail"
    from_idx: int


class AgyAcpSessionManager:
    """Manages warm ``agy acp`` subprocesses across conversations."""

    _GLOBAL: "AgyAcpSessionManager | None" = None

    def __init__(
        self,
        *,
        max_sessions: int = _DEFAULT_SESSION_CAP,
        binary: str | None = None,
        auth_fingerprint: Callable[[], str] | None = None,
    ) -> None:
        self._max_sessions = max_sessions
        self._binary = binary
        self._auth_fingerprint = auth_fingerprint
        self._lock = asyncio.Lock()
        self._sessions: OrderedDict[
            tuple[str, ...],
            _AgySession,
        ] = OrderedDict()
        self._key_locks: dict[tuple[str, ...], asyncio.Lock] = {}

    async def _current_auth_fingerprint(self) -> str:
        # Lazy import avoids importing qwenpaw.harnesses before
        # provider_manager initializes.
        from ..harnesses.agy.auth_fingerprint import (
            async_agy_auth_fingerprint,
            read_active_agy_auth_fingerprint,
        )

        if self._auth_fingerprint is not None:
            return await async_agy_auth_fingerprint(self._auth_fingerprint)
        if spawn_agent_process is not _DEFAULT_SPAWN:
            # Keep monkeypatched spawn_agent_process tests hermetic.
            return ""
        return await async_agy_auth_fingerprint(
            read_active_agy_auth_fingerprint,
        )

    @classmethod
    def get_default(cls) -> "AgyAcpSessionManager":
        if cls._GLOBAL is None:
            cls._GLOBAL = cls()
        return cls._GLOBAL

    async def get_key_lock(self, key: tuple[str, ...]) -> asyncio.Lock:
        """Return a stable per-conversation lock for turn serialization."""
        async with self._lock:
            lock = self._key_locks.get(key)
            if lock is None:
                if len(self._key_locks) >= max(self._max_sessions * 4, 64):
                    for cand_key, cand_lock in list(self._key_locks.items()):
                        if (
                            cand_key not in self._sessions
                            and not cand_lock.locked()
                        ):
                            self._key_locks.pop(cand_key, None)
                lock = asyncio.Lock()
                self._key_locks[key] = lock
            return lock

    def _schedule_background_close(self, session: _AgySession) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.close_session(session))
        _PENDING_CLEANUP_TASKS.add(task)
        task.add_done_callback(_PENDING_CLEANUP_TASKS.discard)

    async def prepare_turn(
        self,
        *,
        agent_id: str | None,
        session_id: str | None,
        model_id: str,
        env_hash_value: str,
        cwd: str,
        messages: list[dict[str, Any]],
        skip_permissions: bool = False,
    ) -> _AgyTurnPlan:
        """Return an initialized ``_AgySession`` and seed/tail plan.

        For stateful turns (``agent_id`` and ``session_id`` both present),
        callers MUST hold ``await get_key_lock((agent_id, session_id, ...))``
        across ``prepare_turn`` -> ``stream_turn_deltas`` -> ``commit_turn``
        so concurrent requests on the same conversation never observe stale
        ``last_shipped_idx`` or tear down an in-flight session.
        """
        auth_fp = await self._current_auth_fingerprint()
        if not agent_id or not session_id:
            ephemeral_session = await self._spawn_session(
                key=None,
                cwd=cwd,
                env_hash_value=env_hash_value,
                model_id=model_id,
                ephemeral=True,
                auth_fingerprint=auth_fp,
                skip_permissions=skip_permissions,
            )
            return _AgyTurnPlan(
                session=ephemeral_session,
                mode="seed_full",
                from_idx=0,
            )

        key: tuple[str, ...] = (agent_id, session_id, env_hash_value)
        conv_prefix = (agent_id, session_id)
        stale_to_close: list[_AgySession] = []

        async with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                alive = existing.process.returncode is None
                same_env = existing.env_hash == env_hash_value
                same_perms = existing.skip_permissions == skip_permissions
                same_auth = not (
                    auth_fp
                    and existing.auth_fingerprint
                    and existing.auth_fingerprint != auth_fp
                )
                has_history = (
                    existing.last_shipped_idx > 0
                    and len(messages) > existing.last_shipped_idx
                )
                chain_ok = (
                    has_history
                    and history_hash(messages, existing.last_shipped_idx)
                    == existing.last_msg_chain_hash
                )
                if (
                    alive
                    and same_env
                    and same_perms
                    and same_auth
                    and chain_ok
                ):
                    if auth_fp and not existing.auth_fingerprint:
                        existing.auth_fingerprint = auth_fp
                    self._sessions.move_to_end(key)
                    existing.last_used_at = time.monotonic()
                    _refresh_host_tools_context(existing.host_token)
                    return _AgyTurnPlan(
                        session=existing,
                        mode="ship_tail",
                        from_idx=existing.last_shipped_idx,
                    )
                if alive and not same_auth:
                    logger.info(
                        "agy-acp: active account changed for %s/%s; "
                        "recycling worker",
                        agent_id,
                        session_id,
                    )
                self._sessions.pop(key, None)
                stale_to_close.append(existing)

            conv_keys = [
                cand_key
                for cand_key in self._sessions
                if len(cand_key) >= 2 and cand_key[:2] == conv_prefix
            ]
            while len(conv_keys) >= _MAX_SESSIONS_PER_CONVERSATION:
                evicted_one = False
                for cand_key in list(conv_keys):
                    cand_lock = self._key_locks.get(cand_key)
                    if cand_lock is not None and cand_lock.locked():
                        continue
                    evicted = self._sessions.pop(cand_key)
                    self._key_locks.pop(cand_key, None)
                    stale_to_close.append(evicted)
                    conv_keys.remove(cand_key)
                    evicted_one = True
                    break
                if not evicted_one:
                    break

            if len(self._sessions) >= self._max_sessions:
                for cand_key in list(self._sessions.keys()):
                    if len(self._sessions) < self._max_sessions:
                        break
                    cand_lock = self._key_locks.get(cand_key)
                    if cand_lock is not None and cand_lock.locked():
                        continue
                    evicted = self._sessions.pop(cand_key)
                    self._key_locks.pop(cand_key, None)
                    stale_to_close.append(evicted)

        for stale in stale_to_close:
            await self.close_session(stale)

        fresh = await self._spawn_session(
            key=key,
            cwd=cwd,
            env_hash_value=env_hash_value,
            model_id=model_id,
            ephemeral=False,
            auth_fingerprint=auth_fp,
            skip_permissions=skip_permissions,
            agent_id=agent_id,
            session_id=session_id,
        )
        replaced: _AgySession | None = None
        async with self._lock:
            replaced = self._sessions.get(key)
            self._sessions[key] = fresh
            self._sessions.move_to_end(key)
        if replaced is not None and replaced is not fresh:
            await self.close_session(replaced)
        return _AgyTurnPlan(session=fresh, mode="seed_full", from_idx=0)

    async def _spawn_session(
        self,
        *,
        key: tuple[str, ...] | None,
        cwd: str,
        env_hash_value: str,
        model_id: str,
        ephemeral: bool,
        auth_fingerprint: str = "",
        skip_permissions: bool = False,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> _AgySession:
        agy_bin = resolve_agy_binary(self._binary)
        if not agy_bin:
            raise AgyAcpError(
                "Antigravity CLI ('agy') not found on PATH. "
                "Install agy or set QWENPAW_AGY_BIN.",
            )

        session_cwd = cwd or os.getcwd()
        client = _AgyAcpClient(cwd=session_cwd)
        exit_stack = AsyncExitStack()
        process: Any = None
        host_token = ""
        mcp_servers: list[Any] = []
        if (
            not ephemeral
            and agent_id
            and session_id
            and spawn_agent_process is _DEFAULT_SPAWN
        ):
            host_token, mcp_servers = await _attach_host_tools(
                agent_id=agent_id,
                session_id=session_id,
            )

        spawn_args = ["acp"]
        if skip_permissions:
            spawn_args.append(_SKIP_PERMISSIONS_FLAG)

        try:
            process_env = build_acp_process_env(dict(os.environ))
            async with asyncio.timeout(_CONNECT_TIMEOUT_SECONDS):
                conn, process = await exit_stack.enter_async_context(
                    spawn_agent_process(
                        client,
                        agy_bin,
                        *spawn_args,
                        cwd=session_cwd,
                        env=process_env,
                        transport_kwargs={
                            "limit": _DEFAULT_STDIO_LIMIT_BYTES,
                            # Drain child stderr to DEVNULL:
                            # spawn_stdio_transport defaults stderr to an
                            # unread PIPE, which deadlocks once the child logs
                            # >64 KB across turns.
                            "stderr": asyncio.subprocess.DEVNULL,
                        },
                    ),
                )
                initialized = await conn.initialize(
                    protocol_version=PROTOCOL_VERSION,
                    client_capabilities=ClientCapabilities(),
                    client_info=Implementation(
                        name="qwenpaw-agy-acp-provider",
                        version="0.1.0",
                    ),
                )
                if initialized.protocol_version != PROTOCOL_VERSION:
                    raise AgyAcpError(
                        "ACP protocol mismatch with agy: "
                        f"{initialized.protocol_version}",
                    )
                new_sess_kwargs: dict[str, Any] = {
                    "cwd": session_cwd,
                    "antigravity": {
                        "systemPrompt": {"append": _PROVIDER_HOST_RULES},
                    },
                }
                if mcp_servers:
                    new_sess_kwargs["mcp_servers"] = mcp_servers
                created = await conn.new_session(**new_sess_kwargs)
                if model_id and hasattr(conn, "set_session_model"):
                    try:
                        await conn.set_session_model(
                            session_id=created.session_id,
                            model_id=model_id,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "agy-acp: set_session_model(%s) failed: %s",
                            model_id,
                            exc,
                        )

            return _AgySession(
                key=key,
                acp_session_id=created.session_id,
                cwd=session_cwd,
                env_hash=env_hash_value,
                model_id=model_id,
                conn=conn,
                process=process,
                client=client,
                exit_stack=exit_stack,
                ephemeral=ephemeral,
                auth_fingerprint=auth_fingerprint,
                skip_permissions=skip_permissions,
                host_token=host_token,
            )
        except BaseException as exc:
            try:
                async with asyncio.timeout(0.5):
                    await exit_stack.aclose()
            except Exception:  # noqa: BLE001
                pass
            if (
                process is not None
                and getattr(process, "returncode", None) is None
                and getattr(process, "pid", None)
            ):
                _kill_process_tree(process.pid)
            _unregister_host_tools(host_token)
            if isinstance(exc, AgyAcpError):
                raise
            if isinstance(exc, TimeoutError):
                raise AgyAcpTimeoutError(
                    "Timed out starting agy acp session after "
                    f"{_CONNECT_TIMEOUT_SECONDS:.0f}s",
                ) from exc
            if (
                isinstance(exc, RequestError)
                and getattr(exc, "code", None) == _AUTH_REQUIRED_CODE
            ):
                raise AgyAcpError(
                    "Antigravity CLI is not logged in. "
                    "Run `agy acp --login` and try again.",
                ) from exc
            raise AgyAcpConnectionError(
                f"Failed to start agy acp session: {exc}",
            ) from exc

    async def stream_turn_deltas(
        self,
        *,
        session: _AgySession,
        model_id: str,
        effort: str | None,
        prompt_blocks: list[dict[str, Any]],
        state: StreamState,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run one prompt turn and yield ``chat.completion.chunk`` dicts."""
        if not state.emitted_role:
            state.emitted_role = True
            yield _chat_chunk(state, {"role": "assistant"})

        if (
            model_id
            and model_id != session.model_id
            and hasattr(session.conn, "set_session_model")
        ):
            try:
                await session.conn.set_session_model(
                    session_id=session.acp_session_id,
                    model_id=model_id,
                )
                session.model_id = model_id
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "agy-acp: model switch to %s failed: %s",
                    model_id,
                    exc,
                )

        if (
            effort
            and effort != session.last_effort
            and hasattr(session.conn, "set_config_option")
        ):
            try:
                await session.conn.set_config_option(
                    session_id=session.acp_session_id,
                    config_id="thought_level",
                    value=effort,
                )
                session.last_effort = effort
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "agy-acp: set thought_level=%s failed: %s",
                    effort,
                    exc,
                )

        queue: asyncio.Queue[Any] = asyncio.Queue()
        session.client.begin_turn(cwd=session.cwd, queue=queue)
        acp_prompt = prompt_blocks_to_acp_models(prompt_blocks)
        turn_timeout = _resolve_turn_timeout()

        async def _drive_prompt() -> Any:
            try:
                current_prompt = acp_prompt
                reminders = 0
                tools_before = len(session.client._tool_calls)
                while True:
                    try:
                        res = await session.conn.prompt(
                            session_id=session.acp_session_id,
                            prompt=current_prompt,
                        )
                    except RequestError as exc:
                        if getattr(exc, "code", None) == _AUTH_REQUIRED_CODE:
                            raise AgyAcpError(
                                "Antigravity CLI is not logged in. "
                                "Run `agy acp --login` and try again.",
                            ) from exc
                        raise AgyAcpError(
                            f"agy acp prompt failed: {exc}",
                        ) from exc
                    except (OSError, EOFError) as exc:
                        raise AgyAcpConnectionError(
                            f"agy acp disconnected mid-turn: {exc}",
                        ) from exc
                    except RuntimeError as exc:
                        if (
                            getattr(session.process, "returncode", None)
                            is not None
                        ):
                            raise AgyAcpConnectionError(
                                f"agy acp exited mid-turn "
                                f"({session.process.returncode}): {exc}",
                            ) from exc
                        raise

                    # ClientSideConnection resolves prompt() inline while
                    # dispatching session_update notifications through an async
                    # queue; yield loop turns so trailing updates settle.
                    idle = 0
                    while idle < 3:
                        before = queue.qsize()
                        await asyncio.sleep(0)
                        idle = idle + 1 if queue.qsize() == before else 0

                    stop_reason = str(
                        getattr(res, "stop_reason", None) or "end_turn",
                    )
                    running = session.client.running_background_calls()
                    new_tools = len(session.client._tool_calls) > tools_before
                    if (
                        stop_reason == "end_turn"
                        and running
                        and reminders < _MAX_WAIT_REMINDERS_PER_TURN
                        and (reminders == 0 or new_tools)
                    ):
                        reminders += 1
                        tools_before = len(session.client._tool_calls)
                        queue.put_nowait(
                            {
                                "reasoning_content": (
                                    "\n[QwenPaw] Background work still "
                                    f"running ({'; '.join(running)}); "
                                    "waiting for completion "
                                    f"(reminder {reminders}).\n"
                                ),
                            },
                        )
                        current_prompt = [
                            text_block(
                                _WAIT_REMINDER.format(
                                    items="\n".join(
                                        f"- {item}" for item in running
                                    ),
                                ),
                            ),
                        ]
                        continue
                    return res
            finally:
                queue.put_nowait(None)

        prompt_task = asyncio.create_task(_drive_prompt())

        try:
            while True:
                try:
                    delta = await asyncio.wait_for(
                        queue.get(),
                        timeout=turn_timeout,
                    )
                except asyncio.TimeoutError as exc:
                    session.wedged = True
                    raise AgyAcpTimeoutError(
                        f"agy acp turn timed out after {turn_timeout:g}s",
                    ) from exc

                if delta is None:
                    break
                if delta is _HEARTBEAT:
                    continue
                yield _chat_chunk(state, delta)

            while not queue.empty():
                leftover = queue.get_nowait()
                if leftover is not None and leftover is not _HEARTBEAT:
                    yield _chat_chunk(state, leftover)

            prompt_res = await prompt_task
            stop_reason = str(
                getattr(prompt_res, "stop_reason", None) or "end_turn",
            )
            state.finish_reason = _STOP_REASON_MAP.get(stop_reason, "stop")
            finish_chunk = _chat_chunk(
                state,
                {},
                finish_reason=state.finish_reason,
            )
            usage_dict = self._extract_turn_usage(
                session,
                getattr(prompt_res, "usage", None),
            )
            if usage_dict is not None:
                finish_chunk["usage"] = usage_dict
            yield finish_chunk
        except BaseException as exc:
            if not prompt_task.done():
                if isinstance(exc, asyncio.CancelledError) or session.wedged:
                    session.wedged = True
                    prompt_task.cancel()
                else:
                    try:
                        await asyncio.wait_for(
                            session.conn.cancel(
                                session_id=session.acp_session_id,
                            ),
                            timeout=0.2,
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    prompt_task.cancel()
                    try:
                        await asyncio.wait({prompt_task}, timeout=0.2)
                    except BaseException:  # noqa: BLE001
                        pass
            raise
        finally:
            session.client.end_turn()

    @staticmethod
    def _extract_turn_usage(
        session: _AgySession,
        raw_usage: Any,
    ) -> dict[str, Any] | None:
        if raw_usage is None:
            return None
        in_raw = getattr(raw_usage, "input_tokens", None)
        out_raw = getattr(raw_usage, "output_tokens", None)
        if not isinstance(in_raw, int) or not isinstance(out_raw, int):
            return None
        cached_raw = int(getattr(raw_usage, "cached_read_tokens", None) or 0)
        prev_in, prev_out, prev_cached = session.last_usage_totals
        in_tok = in_raw - prev_in if in_raw >= prev_in else in_raw
        out_tok = out_raw - prev_out if out_raw >= prev_out else out_raw
        cached_tok = (
            cached_raw - prev_cached
            if cached_raw >= prev_cached
            else cached_raw
        )
        session.last_usage_totals = (in_raw, out_raw, cached_raw)
        return {
            "prompt_tokens": max(0, in_tok),
            "completion_tokens": max(0, out_tok),
            "total_tokens": max(0, in_tok) + max(0, out_tok),
            "prompt_tokens_details": {"cached_tokens": max(0, cached_tok)},
        }

    async def commit_turn(
        self,
        session: _AgySession,
        *,
        messages: list[dict[str, Any]],
        effort: str | None,
    ) -> None:
        if session.ephemeral:
            return
        session.last_shipped_idx = len(messages)
        session.last_msg_chain_hash = history_hash(messages, len(messages))
        session.last_used_at = time.monotonic()
        if effort is not None:
            session.last_effort = effort

    async def discard_session(
        self,
        session: _AgySession,
        *,
        background: bool = False,
    ) -> None:
        if session.key is not None:
            async with self._lock:
                if self._sessions.get(session.key) is session:
                    self._sessions.pop(session.key, None)
        if background or session.wedged:
            self._schedule_background_close(session)
            return
        await self.close_session(session)

    async def close_session(self, session: _AgySession) -> None:
        try:
            if (
                not session.wedged
                and getattr(session.process, "returncode", None) is None
                and hasattr(session.conn, "close_session")
            ):
                try:
                    await asyncio.wait_for(
                        session.conn.close_session(
                            session_id=session.acp_session_id,
                        ),
                        timeout=1.0,
                    )
                    await asyncio.sleep(0.02)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            try:
                async with asyncio.timeout(0.5):
                    await session.exit_stack.aclose()
            except Exception:  # noqa: BLE001
                pass
            if getattr(
                session.process,
                "returncode",
                None,
            ) is None and getattr(session.process, "pid", None):
                _kill_process_tree(session.process.pid)
            _unregister_host_tools(session.host_token)

    async def close_all(self) -> None:
        async with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            await self.close_session(sess)


def _shutdown_global_agy_sessions() -> None:
    mgr = AgyAcpSessionManager._GLOBAL  # pylint: disable=protected-access
    if mgr is None:
        return
    AgyAcpSessionManager._GLOBAL = None  # pylint: disable=protected-access
    for sess in list(
        mgr._sessions.values(),
    ):  # pylint: disable=protected-access
        if getattr(sess.process, "pid", None):
            _kill_process_tree(sess.process.pid)
    mgr._sessions.clear()  # pylint: disable=protected-access


atexit.register(_shutdown_global_agy_sessions)


class AgyAcpChatModel(OpenAIChatModel):
    """AgentScope ``OpenAIChatModel`` subclass backed by ``agy acp``."""

    def __init__(
        self,
        *,
        model_name: str,
        stream: bool = True,
        generate_kwargs: dict[str, Any] | None = None,
        client_kwargs: dict[str, Any] | None = None,
        api_key: str | None = None,
        stream_tool_parsing: bool = False,
        session_manager: AgyAcpSessionManager | None = None,
    ) -> None:
        if not api_key:
            api_key = "agy-acp-unused"
        generate_kwargs = dict(generate_kwargs or {})
        client_kwargs = dict(client_kwargs or {})

        params_kwargs: dict[str, Any] = {}
        max_tokens = generate_kwargs.get("max_tokens")
        if max_tokens is not None:
            params_kwargs["max_tokens"] = max_tokens

        clean_client_kwargs = {
            k: v
            for k, v in client_kwargs.items()
            if k not in ("api_key", "base_url")
        }
        super().__init__(
            credential=OpenAICredential(api_key=api_key),
            model=model_name,
            parameters=OpenAIChatModel.Parameters(**params_kwargs),
            stream=stream,
            client_kwargs=clean_client_kwargs,
        )

        self.model_name = model_name
        self.generate_kwargs = generate_kwargs
        self._stream_tool_parsing = stream_tool_parsing
        self._session_manager = session_manager
        self.client = openai.AsyncOpenAI(
            api_key=api_key,
            **clean_client_kwargs,
        )
        self._install_wrapper()

    def _get_manager(self) -> AgyAcpSessionManager:
        return self._session_manager or AgyAcpSessionManager.get_default()

    def _install_wrapper(self) -> None:
        async def _wrapped_create(**call_kwargs: Any) -> Any:
            messages = list(call_kwargs.get("messages") or [])
            tools = call_kwargs.get("tools")
            stream_requested = bool(call_kwargs.get("stream", False))
            raw_model = str(call_kwargs.get("model") or self.model_name)

            from ..app.agent_context import (
                get_current_agent_id,
                get_current_session_id,
            )

            agent_id = get_current_agent_id()
            session_id = get_current_session_id()
            cwd = _resolve_session_cwd(agent_id)
            skip_permissions = _should_skip_permissions(agent_id)
            permission_mode = (
                "bypassPermissions" if skip_permissions else "default"
            )

            system_prompt = _extract_system_prompt(messages)
            tool_names = _extract_tool_names(tools)
            env_hash_value = compute_env_hash(
                system_prompt=system_prompt,
                tool_names=tool_names,
                cwd=cwd,
                permission_mode=permission_mode,
                generate_kwargs=self.generate_kwargs,
            )

            raw_effort = _detect_effort(call_kwargs, self.generate_kwargs)
            target_model, effort = _normalize_model_and_effort(
                raw_model,
                raw_effort,
            )
            state = StreamState(model=target_model)
            manager = self._get_manager()

            if stream_requested:
                # Lazily acquire per-key lock and prepare/spawn session on
                # first __anext__ so unconsumed stream objects leak nothing.
                return _AgyAcpStreamAdapter(
                    manager=manager,
                    agent_id=agent_id,
                    session_id=session_id,
                    env_hash_value=env_hash_value,
                    cwd=cwd,
                    messages=messages,
                    model_id=target_model,
                    effort=effort,
                    state=state,
                    skip_permissions=skip_permissions,
                )

            key_lock: asyncio.Lock | None = None
            lock_held = False
            if agent_id and session_id:
                key_lock = await manager.get_key_lock(
                    (agent_id, session_id, env_hash_value),
                )
                await key_lock.acquire()
                lock_held = True

            plan: _AgyTurnPlan | None = None
            bg_closed = False
            try:
                plan = await manager.prepare_turn(
                    agent_id=agent_id,
                    session_id=session_id,
                    model_id=target_model,
                    env_hash_value=env_hash_value,
                    cwd=cwd,
                    messages=messages,
                    skip_permissions=skip_permissions,
                )
                prompt_blocks = (
                    render_history_for_seed(messages)
                    if plan.mode == "seed_full"
                    else extract_tail_from_history(messages, plan.from_idx)
                )

                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                usage_dict: dict[str, Any] | None = None
                async for chunk_dict in manager.stream_turn_deltas(
                    session=plan.session,
                    model_id=target_model,
                    effort=effort,
                    prompt_blocks=prompt_blocks,
                    state=state,
                ):
                    delta = (chunk_dict.get("choices") or [{}])[0].get(
                        "delta",
                    ) or {}
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(str(delta["reasoning_content"]))
                    if chunk_dict.get("usage"):
                        usage_dict = chunk_dict["usage"]

                await manager.commit_turn(
                    plan.session,
                    messages=messages,
                    effort=effort,
                )

                message_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_parts),
                }
                if reasoning_parts:
                    message_obj["reasoning_content"] = "".join(reasoning_parts)

                body: dict[str, Any] = {
                    "id": state.response_id,
                    "object": "chat.completion",
                    "created": state.created,
                    "model": state.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": message_obj,
                            "finish_reason": state.finish_reason or "stop",
                        },
                    ],
                }
                if usage_dict is not None:
                    body["usage"] = usage_dict
                return ChatCompletion.model_validate(body)
            except asyncio.CancelledError:
                if plan is not None:
                    bg_closed = True
                    if not plan.session.ephemeral:
                        await manager.discard_session(
                            plan.session,
                            background=True,
                        )
                    else:
                        manager._schedule_background_close(  # noqa: SLF001
                            plan.session,
                        )
                raise
            except BaseException:
                if plan is not None and not plan.session.ephemeral:
                    await manager.discard_session(
                        plan.session,
                        background=plan.session.wedged,
                    )
                raise
            finally:
                if (
                    plan is not None
                    and plan.session.ephemeral
                    and not bg_closed
                ):
                    if plan.session.wedged:
                        manager._schedule_background_close(  # noqa: SLF001
                            plan.session,
                        )
                    else:
                        await manager.close_session(plan.session)
                if lock_held and key_lock is not None:
                    try:
                        key_lock.release()
                    except RuntimeError:
                        pass

        self.client.chat.completions.create = (  # type: ignore[method-assign]
            _wrapped_create
        )

    async def _call_api(  # type: ignore[override]
        self,
        model_name: str,
        messages: Any,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        **generate_kwargs: Any,
    ) -> Any:
        formatted_messages = await self.formatter.format(messages)
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": formatted_messages,
            "stream": self.stream,
        }
        if self.parameters.max_tokens is not None:
            kwargs["max_tokens"] = self.parameters.max_tokens
        kwargs.update(self.generate_kwargs)
        kwargs.update(generate_kwargs)
        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)
        if fmt_tools:
            kwargs["tools"] = fmt_tools
        if fmt_tool_choice is not None:
            kwargs["tool_choice"] = fmt_tool_choice
        start_datetime = datetime.now()
        response = await self.client.chat.completions.create(**kwargs)
        if self.stream:
            return self._parse_stream_response(start_datetime, response)
        return self._parse_completion_response(start_datetime, response)


class _AgyAcpStreamAdapter:
    """AsyncStream-compatible iterator for ``stream=True`` turns."""

    def __init__(
        self,
        *,
        manager: AgyAcpSessionManager,
        agent_id: str | None,
        session_id: str | None,
        env_hash_value: str,
        cwd: str,
        messages: list[dict[str, Any]],
        model_id: str,
        effort: str | None,
        state: StreamState,
        skip_permissions: bool = False,
    ) -> None:
        self._manager = manager
        self._agent_id = agent_id
        self._session_id = session_id
        self._env_hash_value = env_hash_value
        self._cwd = cwd
        self._messages = messages
        self._model_id = model_id
        self._effort = effort
        self._state = state
        self._skip_permissions = skip_permissions
        self._session: _AgySession | None = None
        self._key_lock: asyncio.Lock | None = None
        self._chunk_iter: AsyncIterator[dict[str, Any]] | None = None
        self._opened = False
        self._closed = False
        self._committed = False
        self._lock_held = False

    def __aiter__(self) -> "_AgyAcpStreamAdapter":
        return self

    async def _open(self) -> None:
        if self._opened or self._closed:
            return
        self._opened = True

        if self._agent_id and self._session_id:
            self._key_lock = await self._manager.get_key_lock(
                (self._agent_id, self._session_id, self._env_hash_value),
            )
            await self._key_lock.acquire()
            if self._closed:
                try:
                    self._key_lock.release()
                except RuntimeError:
                    pass
                return
            self._lock_held = True

        plan = await self._manager.prepare_turn(
            agent_id=self._agent_id,
            session_id=self._session_id,
            model_id=self._model_id,
            env_hash_value=self._env_hash_value,
            cwd=self._cwd,
            messages=self._messages,
            skip_permissions=self._skip_permissions,
        )
        self._session = plan.session
        prompt_blocks = (
            render_history_for_seed(self._messages)
            if plan.mode == "seed_full"
            else extract_tail_from_history(self._messages, plan.from_idx)
        )
        self._chunk_iter = self._manager.stream_turn_deltas(
            session=plan.session,
            model_id=self._model_id,
            effort=self._effort,
            prompt_blocks=prompt_blocks,
            state=self._state,
        )

    async def __anext__(self) -> ChatCompletionChunk:
        if self._closed:
            raise StopAsyncIteration

        if self._chunk_iter is None:
            try:
                await self._open()
            except asyncio.CancelledError:
                await self._finalize(commit=False, background_close=True)
                raise
            except BaseException:
                await self._finalize(commit=False)
                raise

        if self._chunk_iter is None:
            raise StopAsyncIteration

        try:
            chunk_dict = await self._chunk_iter.__anext__()
        except StopAsyncIteration:
            await self._finalize(commit=True)
            raise
        except asyncio.CancelledError:
            await self._finalize(commit=False, background_close=True)
            raise
        except BaseException:
            await self._finalize(
                commit=False,
                background_close=bool(self._session and self._session.wedged),
            )
            raise

        return ChatCompletionChunk.model_validate(chunk_dict)

    async def _finalize(
        self,
        *,
        commit: bool,
        background_close: bool = False,
    ) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._chunk_iter is not None:
                aclose = getattr(self._chunk_iter, "aclose", None)
                if aclose is not None:
                    try:
                        if background_close:
                            async with asyncio.timeout(0.05):
                                await aclose()
                        else:
                            await aclose()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("agy-acp stream cleanup: %s", exc)
            if commit and not self._committed and self._session is not None:
                try:
                    await self._manager.commit_turn(
                        self._session,
                        messages=self._messages,
                        effort=self._effort,
                    )
                    self._committed = True
                except Exception as exc:  # noqa: BLE001
                    logger.warning("agy-acp commit_turn failed: %s", exc)
            elif (
                not commit
                and self._session is not None
                and not self._session.ephemeral
            ):
                await self._manager.discard_session(
                    self._session,
                    background=background_close or self._session.wedged,
                )

            if self._session is not None and self._session.ephemeral:
                if background_close or self._session.wedged:
                    self._manager._schedule_background_close(  # noqa: SLF001
                        self._session,
                    )
                else:
                    await self._manager.close_session(self._session)
        finally:
            if (
                self._lock_held
                and self._key_lock is not None
                and self._key_lock.locked()
            ):
                try:
                    self._key_lock.release()
                except RuntimeError:
                    pass
                self._lock_held = False

    async def close(self) -> None:
        await self._finalize(commit=False)

    async def aclose(self) -> None:
        await self._finalize(commit=False)

    async def __aenter__(self) -> "_AgyAcpStreamAdapter":
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self._finalize(commit=False)

    def __del__(self) -> None:
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            task = loop.create_task(self._finalize(commit=False))
            _PENDING_CLEANUP_TASKS.add(task)
            task.add_done_callback(_PENDING_CLEANUP_TASKS.discard)
