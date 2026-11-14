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
# QwenPaw tools that only need to know who is calling.  They are offered
# when the agent has them enabled, as for a QwenPaw-backend agent.
_AGENT_TOOLS = (
    "list_agents",
    "chat_with_agent",
    "submit_to_agent",
    "check_agent_task",
)
# Every tool the bridge can offer.
TOOL_NAMES = (*_AGENT_TOOLS, CONSULT_ADVISOR)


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
    return await _call_agent_tool(context, name, arguments)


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
}


__all__ = [
    "CONSULT_ADVISOR",
    "HostToolContext",
    "SERVER_NAME",
    "TOKEN_HEADER",
    "TOOL_NAMES",
    "act_as",
    "bridge_url",
    "call_tool",
    "chunk_text",
    "context_for",
    "enabled_tools",
    "load_agent",
    "register",
    "tool_specs",
    "unregister",
    "update",
]
