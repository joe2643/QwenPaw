# -*- coding: utf-8 -*-
"""QwenPaw's own tools, offered to a third-party agent backend.

A third-party backend runs its own tools and cannot call QwenPaw's: it can
edit files and search the web, but it cannot talk to another QwenPaw agent
or ask the advisor.  The backend is given one MCP server (the bridge in
``host_tools_bridge.py``) whose tools are executed here, inside the QwenPaw
server, on behalf of the conversation the backend session belongs to.

A session is known to the bridge only by an opaque token.  Who is calling,
and from which conversation, is looked up from that token on this side and
never taken from what the bridge sends.
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass, field, replace
from typing import Any

logger = logging.getLogger(__name__)

# Name of the MCP server the backend sees; its tools appear to the model
# under this name.
SERVER_NAME = "qwenpaw"
TOKEN_HEADER = "X-QwenPaw-Host-Tools-Token"
CONSULT_ADVISOR = "consult_advisor"
SEND_FILE_TO_USER = "send_file_to_user"
# QwenPaw tools that only need to know who is calling.  They are offered
# when the agent has them enabled, as for a QwenPaw-backend agent.
_AGENT_TOOLS = (
    "list_agents",
    "chat_with_agent",
    "submit_to_agent",
    "check_agent_task",
)
# Every tool the bridge can offer.
TOOL_NAMES = (*_AGENT_TOOLS, CONSULT_ADVISOR, SEND_FILE_TO_USER)


@dataclass(frozen=True)
class HostToolContext:
    """The conversation a backend session works for."""

    agent_id: str
    session_id: str
    user_id: str = ""
    channel: str = "console"
    channel_meta: dict[str, Any] = field(default_factory=dict)
    # What the user asked for in the turn that is running.
    task: str = ""


_contexts: dict[str, HostToolContext] = {}
# Advisor consultations used, per conversation.
_consults: dict[tuple[str, str], int] = {}


def bridge_url() -> str:
    """Where a bridge on this machine reaches the host tools."""
    from urllib.parse import urlsplit, urlunsplit

    from ..agents.tools.agent_management import resolve_agent_api_base_url

    parts = urlsplit(resolve_agent_api_base_url())
    host = parts.hostname or "127.0.0.1"
    if host in {"0.0.0.0", "::"}:
        # The address the server listens on, not one to connect to.
        host = "127.0.0.1"
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    base = urlunsplit((parts.scheme or "http", netloc, parts.path, "", ""))
    return f"{base.rstrip('/')}/api/harnesses/host-tools"


def register(context: HostToolContext) -> str:
    """Admit one backend session; returns the token its bridge presents."""
    token = secrets.token_urlsafe(32)
    _contexts[token] = context
    return token


def update(token: str, **changes: Any) -> None:
    """Bring a session's context up to date for the turn that starts."""
    context = _contexts.get(token)
    if context is not None:
        _contexts[token] = replace(context, **changes)


def unregister(token: str) -> None:
    """Forget a session; its bridge is refused from now on."""
    _contexts.pop(token, None)


def context_for(token: str) -> HostToolContext | None:
    """The session a token belongs to, if it is still admitted."""
    return _contexts.get(token or "")


def enabled_tools(
    agent_config: Any,
    agent_ids: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """Names of the host tools this agent may use.

    ``agent_ids`` are the configured agents; whether there is an advisor
    agent to ask decides if ``consult_advisor`` is offered.
    """
    from .advisor import advisor_route

    names = [
        name for name in _AGENT_TOOLS if _builtin_enabled(agent_config, name)
    ]
    if _builtin_enabled(agent_config, SEND_FILE_TO_USER):
        names.append(SEND_FILE_TO_USER)
    if advisor_route(agent_config, agent_ids) is not None:
        names.append(CONSULT_ADVISOR)
    return names


def _builtin_enabled(agent_config: Any, name: str) -> bool:
    builtin = (
        getattr(getattr(agent_config, "tools", None), "builtin_tools", None)
        or {}
    )
    return bool(getattr(builtin.get(name), "enabled", False))


def tool_specs(
    agent_config: Any,
    agent_ids: frozenset[str] | set[str] = frozenset(),
) -> list[dict[str, Any]]:
    """MCP descriptions of the host tools this agent may use."""
    return [_SPECS[name] for name in enabled_tools(agent_config, agent_ids)]


async def load_agent(agent_id: str) -> tuple[Any, frozenset[str]]:
    """An agent's config and the ids of the configured agents."""
    from ..config import load_config
    from ..config.config import load_agent_config
    from ..utils.io_utils import run_sync_io

    def read() -> tuple[Any, frozenset[str]]:
        profiles = load_config().agents.profiles
        return load_agent_config(agent_id), frozenset(profiles)

    return await run_sync_io(read)


async def call_tool(
    manager: Any,
    context: HostToolContext,
    name: str,
    arguments: dict[str, Any],
) -> str:
    """Run one host tool for ``context`` and return its text.

    Raises ``PermissionError`` for a tool the agent may not use and
    ``ValueError`` for arguments the tool cannot take.
    """
    agent_config, agent_ids = await load_agent(context.agent_id)
    if name not in enabled_tools(agent_config, agent_ids):
        raise PermissionError(f"tool {name!r} is not enabled for this agent")
    logger.info(
        "host tool %s: agent=%s session=%s channel=%s",
        name,
        context.agent_id,
        context.session_id[:40],
        context.channel,
    )
    if name == CONSULT_ADVISOR:
        from .advisor import consult_advisor

        return await consult_advisor(
            manager,
            context,
            agent_config,
            agent_ids,
            str(arguments.get("question") or ""),
            used=_consults,
        )
    if name == SEND_FILE_TO_USER:
        return await _call_send_file_to_user(manager, context, arguments)
    return await _call_agent_tool(context, name, arguments)


def _driver_request_context(context: HostToolContext) -> dict[str, str]:
    request_context: dict[str, str] = {
        "agent_id": context.agent_id,
        "session_id": context.session_id,
        "channel": context.channel or "console",
    }
    if context.user_id:
        request_context["user_id"] = context.user_id
    return request_context


async def _workspace_for(manager: Any, agent_id: str) -> Any:
    if manager is None:
        from ..app.multi_agent_manager import (
            get_registered_multi_agent_manager,
        )

        manager = get_registered_multi_agent_manager()
    if manager is None:
        raise RuntimeError("QwenPaw agent manager is not available.")
    return await manager.get_agent(agent_id)


async def _workspace_driver_manager(manager: Any, agent_id: str) -> Any:
    workspace = await _workspace_for(manager, agent_id)
    driver_manager = getattr(workspace, "driver_manager", None)
    if driver_manager is None:
        raise RuntimeError(
            f"Driver manager is not available for agent {agent_id!r}.",
        )
    return driver_manager


async def _call_send_file_to_user(
    manager: Any,
    context: HostToolContext,
    arguments: dict[str, Any],
) -> str:
    """Stage a local file and deliver it directly via the active channel."""
    from ..agents.tools.send_file import send_file_to_user
    from ..schemas import (
        AudioContent,
        ContentType,
        FileContent,
        ImageContent,
        VideoContent,
    )

    accepted = _SPECS[SEND_FILE_TO_USER]["inputSchema"]["properties"]
    unknown = sorted(set(arguments) - set(accepted))
    if unknown:
        raise ValueError(
            f"unknown argument(s) for {SEND_FILE_TO_USER}: {unknown}",
        )
    file_path = arguments.get("file_path")
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string")

    act_as(context)
    chunk = await send_file_to_user(file_path=file_path)

    file_url: str | None = None
    media_type = "application/octet-stream"
    filename = ""
    for block in getattr(chunk, "content", None) or []:
        source = (
            block.get("source")
            if isinstance(block, dict)
            else getattr(block, "source", None)
        )
        if source is None:
            continue
        url = (
            source.get("url")
            if isinstance(source, dict)
            else getattr(source, "url", None)
        )
        if not url:
            continue
        file_url = str(url)
        raw_mt = (
            source.get("media_type")
            if isinstance(source, dict)
            else getattr(source, "media_type", None)
        )
        if raw_mt:
            media_type = str(raw_mt)
        raw_name = (
            block.get("name")
            if isinstance(block, dict)
            else getattr(block, "name", None)
        )
        if raw_name:
            filename = str(raw_name)
        break

    if not file_url:
        raise ValueError(
            chunk_text(chunk) or f"{SEND_FILE_TO_USER} failed",
        )

    channel_name = (context.channel or "").strip().lower()
    if not channel_name:
        raise ValueError("Channel is not available for file delivery.")

    workspace = await _workspace_for(manager, context.agent_id)
    channel_manager = getattr(workspace, "channel_manager", None)
    if channel_manager is None:
        raise ValueError(
            f"Channel '{channel_name}' is not available for file delivery.",
        )
    ch = await channel_manager.get_channel(channel_name)
    if ch is None:
        raise ValueError(
            f"Channel '{channel_name}' is not available for file delivery.",
        )

    major, _, subtype = media_type.lower().partition("/")
    if major == "image":
        part: Any = ImageContent(type=ContentType.IMAGE, image_url=file_url)
    elif major == "video":
        part = VideoContent(type=ContentType.VIDEO, video_url=file_url)
    elif major == "audio":
        part = AudioContent(
            type=ContentType.AUDIO,
            data=file_url,
            format=subtype or None,
        )
    else:
        part = FileContent(
            type=ContentType.FILE,
            file_url=file_url,
            filename=filename or None,
        )

    to_handle = ch.to_handle_from_target(
        user_id=context.user_id,
        session_id=context.session_id,
    )
    merged_meta = {
        **dict(context.channel_meta or {}),
        "session_id": context.session_id,
        "user_id": context.user_id,
    }
    await ch.send_content_parts(to_handle, [part], merged_meta)
    return f"Sent {filename or file_path} ({media_type}) via {channel_name}."


async def list_mcp_tools(
    manager: Any,
    context: HostToolContext,
    driver_name: str,
) -> list[dict[str, Any]]:
    """Return MCP tool definitions exposed by one workspace driver."""
    from ..drivers.constants import CAPABILITY_KIND_TOOL
    from ..drivers.errors import DriverNotFoundError

    driver_manager = await _workspace_driver_manager(manager, context.agent_id)
    try:
        capabilities = await driver_manager.list_driver_capabilities(
            driver_name,
            kind=CAPABILITY_KIND_TOOL,
            request_context=_driver_request_context(context),
        )
    except DriverNotFoundError:
        return []
    return [
        {
            "name": cap.name,
            "description": cap.description,
            "inputSchema": cap.input_schema,
        }
        for cap in capabilities
        if cap.enabled
    ]


async def call_mcp_tool(
    manager: Any,
    context: HostToolContext,
    driver_name: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[str, bool]:
    """Run one MCP tool through the agent's DriverManager as ``context``."""
    from ..drivers.capabilities import DriverInvocation, format_capability_id
    from ..drivers.constants import (
        CAPABILITY_KIND_TOOL,
        DRIVER_OPERATION_INVOKE,
        PROTOCOL_MCP,
    )
    from ..drivers.handlers.mcp import _extract_mcp_text

    logger.info(
        "host MCP tool %s.%s: agent=%s session=%s channel=%s",
        driver_name,
        tool_name,
        context.agent_id,
        context.session_id[:40],
        context.channel,
    )
    act_as(context)
    driver_manager = await _workspace_driver_manager(manager, context.agent_id)
    capability_id = format_capability_id(
        PROTOCOL_MCP,
        driver_name,
        CAPABILITY_KIND_TOOL,
        DRIVER_OPERATION_INVOKE,
        tool_name,
    )
    result = await driver_manager.invoke_capability(
        DriverInvocation(
            capability_id=capability_id,
            payload=dict(arguments or {}),
            request_context=_driver_request_context(context),
        ),
    )
    if not result.ok:
        return (
            str(result.message or f"MCP tool '{tool_name}' failed."),
            True,
        )
    value = result.value
    is_error = bool(getattr(value, "isError", False))
    return _extract_mcp_text(value), is_error


async def _call_agent_tool(
    context: HostToolContext,
    name: str,
    arguments: dict[str, Any],
) -> str:
    """Run one of QwenPaw's inter-agent tools as the calling agent."""
    from ..agents.tools import agent_management

    act_as(context)
    accepted = _SPECS[name]["inputSchema"]["properties"]
    unknown = sorted(set(arguments) - set(accepted))
    if unknown:
        raise ValueError(f"unknown argument(s) for {name}: {unknown}")
    function = getattr(agent_management, name)
    try:
        chunk = await function(**arguments)
    except TypeError as exc:
        # A required argument is missing.
        raise ValueError(str(exc)) from exc
    return chunk_text(chunk)


def act_as(context: HostToolContext) -> None:
    """Make QwenPaw's tools see ``context`` as the caller.

    They read who is calling from context variables; the request that runs
    a host tool has its own copy, so nothing leaks into another request.
    """
    from ..app import agent_context

    agent_context.set_current_agent_id(context.agent_id)
    agent_context.set_current_session_id(context.session_id)
    agent_context.set_current_root_session_id(context.session_id)
    agent_context.set_current_user_id(context.user_id or None)
    agent_context.set_current_channel(context.channel or None)
    agent_context.set_current_channel_meta(dict(context.channel_meta))


def chunk_text(chunk: Any) -> str:
    """The text of a tool's result."""
    parts: list[str] = []
    for block in getattr(chunk, "content", None) or []:
        text = (
            block.get("text")
            if isinstance(block, dict)
            else getattr(block, "text", None)
        )
        if text:
            parts.append(str(text))
    return "\n".join(parts)


def _spec(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


_AGENT_ID = {
    "type": "string",
    "description": "The target agent's id, as returned by list_agents.",
}
_SESSION_ID = {
    "type": "string",
    "description": (
        "Session id from an earlier reply ([SESSION: ...]) to continue "
        "that conversation. Leave out to start a new one."
    ),
}
_SPECS: dict[str, dict[str, Any]] = {
    "list_agents": _spec(
        "list_agents",
        "List the other agents configured in QwenPaw (id, name, "
        "description). Call it before talking to an agent whose id you do "
        "not know.",
        {},
        [],
    ),
    "chat_with_agent": _spec(
        "chat_with_agent",
        "Send a message to another QwenPaw agent and wait for its reply. "
        "Use it for a question or a short task; for long work use "
        "submit_to_agent. Start the text with who you are, for example "
        "'[Agent <your id> requesting] ...'.",
        {
            "to_agent": _AGENT_ID,
            "text": {"type": "string", "description": "The message."},
            "session_id": _SESSION_ID,
            "timeout": {
                "type": "integer",
                "description": (
                    "Seconds to wait for the reply (default 300). The "
                    "other agent is stopped when it runs out."
                ),
            },
        },
        ["to_agent", "text"],
    ),
    "submit_to_agent": _spec(
        "submit_to_agent",
        "Hand a task to another QwenPaw agent to run in the background. "
        "Returns a task id at once. When the task finishes its result is "
        "delivered to this conversation as a system notification and you "
        "are woken up to handle it, so do not wait or poll.",
        {
            "to_agent": _AGENT_ID,
            "text": {"type": "string", "description": "The task."},
            "session_id": _SESSION_ID,
            "task_timeout": {
                "type": "integer",
                "description": "Seconds the task may run (default 3600).",
            },
            "notify": {
                "type": "boolean",
                "description": (
                    "Deliver the result here when the task finishes "
                    "(default true)."
                ),
            },
            "command": {
                "type": "string",
                "description": (
                    "Run the task with a command of the target agent's "
                    "backend. An agent on the Antigravity backend takes "
                    "'swarm': several agents work on the task in "
                    "parallel (uses much quota). Leave out normally."
                ),
            },
        },
        ["to_agent", "text"],
    ),
    "check_agent_task": _spec(
        "check_agent_task",
        "Look at a background task submitted with submit_to_agent: its "
        "status, and its result once it has finished.",
        {
            "task_id": {
                "type": "string",
                "description": "The id submit_to_agent returned.",
            },
        },
        ["task_id"],
    ),
    CONSULT_ADVISOR: _spec(
        CONSULT_ADVISOR,
        "Ask your advisor (a stronger model) for guidance. Use "
        "it at a real decision point, before committing to a costly or "
        "irreversible route, or when an approach keeps failing and you are "
        "unsure whether to abandon it. Do not use it for routine steps or "
        "for things you can check yourself. The advisor cannot see your "
        "files or run code, so say what you tried and what you are "
        "deciding between. Consultations are capped per conversation.",
        {
            "question": {
                "type": "string",
                "description": (
                    "What you are deciding or stuck on, including what "
                    "you already tried and which options you see."
                ),
            },
        },
        ["question"],
    ),
    SEND_FILE_TO_USER: _spec(
        SEND_FILE_TO_USER,
        "Send a local file (video, image, audio, or document) directly to "
        "the user in the active conversation channel (e.g. WhatsApp, Signal).",
        {
            "file_path": {
                "type": "string",
                "description": (
                    "Absolute or workspace-relative path to the local file "
                    "to send."
                ),
            },
        },
        ["file_path"],
    ),
}


__all__ = [
    "CONSULT_ADVISOR",
    "HostToolContext",
    "SEND_FILE_TO_USER",
    "SERVER_NAME",
    "TOKEN_HEADER",
    "TOOL_NAMES",
    "act_as",
    "bridge_url",
    "call_mcp_tool",
    "call_tool",
    "chunk_text",
    "context_for",
    "enabled_tools",
    "list_mcp_tools",
    "load_agent",
    "register",
    "tool_specs",
    "unregister",
    "update",
]
