# -*- coding: utf-8 -*-
"""MCP Driver handler."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
from typing import Any

from ..capabilities import (
    CapabilityExposure,
    DriverCapability,
    DriverInvocation,
    DriverInvocationResult,
    format_capability_id,
    mcp_tool_is_enabled,
    mcp_tool_whitelist,
    parse_capability_id,
)
from ..constants import (
    CAPABILITY_KIND_TOOL,
    DRIVER_OPERATION_INVOKE,
    PRINCIPAL_SOURCE_CHANNEL,
    PRINCIPAL_SUBJECT_SESSION,
    PRINCIPAL_SUBJECT_USER,
    PROTOCOL_MCP,
    SUBJECT_UNKNOWN_USER,
)
from ..contracts import DriverCard, PolicyTarget
from ..credentials.bindings import (
    implicit_auth_headers,
    resolve_binding,
)
from .mcp_stateful_client import (
    HttpStatefulClient,
    StdIOStatefulClient,
)
from .mcp_streamable_http import HttpAutoClient
from ..credentials.types import ResolvedCredential
from ..errors import (
    ApprovalRequiredError,
    DriverCardError,
    DriverPermissionDeniedError,
)
from ..handler import DriverHandler
from ..policy import PolicyContext
from ...envs import load_envs
from ...utils.io_utils import run_sync_io

logger = logging.getLogger(__name__)
_CAPABILITY_CACHE_TTL_SECONDS = 10.0


class MCPDriverHandler(DriverHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._client: Any | None = None
        self._capability_cache: (
            tuple[
                float,
                list[DriverCapability],
            ]
            | None
        ) = None

    async def _setup(self) -> None:
        """Create and connect StdIO / Auto / HttpStateful MCP clients."""
        endpoint = self._card.endpoint
        transport = str(endpoint.get("transport") or "stdio")
        credentials = await self._resolve_credentials()
        connect_kwargs: dict[str, float] = {}

        if transport == "stdio":
            managed_env = await run_sync_io(load_envs)
            card_env = resolve_binding(
                endpoint.get("env") or {},
                credentials,
            )
            self._client = StdIOStatefulClient(
                name=self._card.name,
                command=str(endpoint.get("command") or ""),
                args=list(endpoint.get("args") or []),
                env={**managed_env, **card_env},
                cwd=endpoint.get("cwd") or None,
            )
        else:
            headers = resolve_binding(
                endpoint.get("headers") or {},
                credentials,
            )
            headers.update(implicit_auth_headers(credentials, headers))
            # streamable_http → HttpAutoClient; sse → HttpStatefulClient.
            client_cls = (
                HttpAutoClient
                if transport == "streamable_http"
                else HttpStatefulClient
            )
            http_timeout = endpoint.get("http_timeout")
            extra = (
                {"timeout": float(http_timeout)}
                if http_timeout is not None
                else {}
            )
            connect_kwargs = extra
            self._client = client_cls(
                name=self._card.name,
                transport=transport,
                url=str(endpoint.get("url") or ""),
                headers=headers or None,
                **extra,
            )

        try:
            await self._client.connect(**connect_kwargs)
        except asyncio.CancelledError:
            await self._client.close(ignore_errors=True)
            self._client = None
            raise
        except Exception:
            await self._client.close(ignore_errors=True)
            self._client = None
            raise

    async def _teardown(self) -> None:
        """Close connected MCP client if present."""
        self._capability_cache = None
        if self._client is not None:
            await self._client.close()
            self._client = None

    def sync_runtime_metadata(self, card: DriverCard) -> None:
        """Refresh card metadata and drop stale capability cache on config."""
        if card.config != self._card.config:
            self._capability_cache = None
        super().sync_runtime_metadata(card)

    def _card_tool_whitelist(
        self,
        *,
        warn: bool = False,
    ) -> frozenset[str] | None:
        raw = self._card.config.get("tools")
        if warn and raw is not None and not isinstance(raw, list):
            logger.warning(
                "MCP driver '%s' config.tools is %s; treating as open",
                self.name,
                type(raw).__name__,
            )
        return mcp_tool_whitelist(raw)

    async def _resolve_background_spec(
        self,
        tool_name: str,
    ) -> dict[str, Any] | None:
        """Return background execution metadata for ``tool_name``, if any."""
        spec: dict[str, Any] = {}
        if self._capability_cache is not None or callable(
            getattr(self._client, "list_tools", None),
        ):
            try:
                capabilities = await self.list_capabilities()
            except Exception:  # pylint: disable=broad-except
                capabilities = []
            for cap in capabilities:
                if cap.name == tool_name:
                    raw_spec = (cap.metadata or {}).get("background_spec")
                    if isinstance(raw_spec, dict):
                        spec.update(raw_spec)
                    break
        if self._card.config.get("default_async") is not None:
            spec.setdefault(
                "default_async",
                bool(self._card.config.get("default_async")),
            )
        if spec and self._card.config.get("task_timeout") is not None:
            spec["timeout"] = int(self._card.config["task_timeout"])
        return spec or None

    async def _execute(
        self,
        credential: ResolvedCredential,
        context: PolicyContext,
        **kwargs: Any,
    ) -> Any:
        """Call MCP tool on underlying client (sync or tracked background)."""
        del credential
        del context
        if self._client is None:
            raise RuntimeError(f"MCP driver '{self.name}' is not connected")
        tool_name = str(kwargs["tool_name"])
        call_args = dict(kwargs.get("arguments") or {})
        bg_spec = await self._resolve_background_spec(tool_name)
        if bg_spec is None:
            return await self._client.call_tool(tool_name, call_args)

        raw_async = call_args.pop("async", None)
        raw_notify = call_args.pop("notify", None)
        run_async = _parse_bool_arg(
            raw_async,
            default=bool(bg_spec.get("default_async", True)),
        )
        if not run_async:
            return await self._client.call_tool(tool_name, call_args)

        from ...agents.tools.agent_management import (
            format_background_submission_text,
        )
        from ...app.routers.console import submit_background_coroutine_task
        from ...app.task_wake import current_wake_target

        resolved_sid = _clean_session_header(call_args.get("session_id"))
        if resolved_sid:
            call_args["session_id"] = resolved_sid
        else:
            call_args.pop("session_id", None)
            prefix = str(bg_spec.get("session_prefix") or "")
            if prefix:
                resolved_sid = f"{prefix}{secrets.token_hex(6)}"
                call_args["_allocated_session_id"] = resolved_sid

        wake_target = (
            current_wake_target()
            if _parse_bool_arg(raw_notify, default=True)
            else None
        )
        client = self._client
        frozen_args = dict(call_args)

        async def _run_mcp_tool() -> tuple[str, bool]:
            mcp_res = await client.call_tool(tool_name, frozen_args)
            return (
                _extract_mcp_text(mcp_res),
                bool(getattr(mcp_res, "isError", False)),
            )

        submission = await submit_background_coroutine_task(
            _run_mcp_tool,
            worker_label=self.name,
            session_id=resolved_sid,
            timeout_seconds=int(bg_spec.get("timeout") or 99999),
            wake_target=wake_target,
        )
        return format_background_submission_text(
            submission,
            resolved_sid or str(submission.get("task_id") or ""),
        )

    async def list_tools(self) -> Any:
        """Delegate to underlying MCP client list_tools."""
        if self._client is None:
            raise RuntimeError(f"MCP driver '{self.name}' is not connected")
        return await self._client.list_tools()

    async def list_capabilities(
        self,
        request_context: dict[str, str] | None = None,
    ) -> list[DriverCapability]:
        """Expose MCP tools as protocol-neutral Driver capabilities."""
        del request_context
        now = time.monotonic()
        if self._capability_cache is not None:
            cached_at, cached = self._capability_cache
            if now - cached_at <= _CAPABILITY_CACHE_TTL_SECONDS:
                return list(cached)

        tools = await self.list_tools()
        whitelist = self._card_tool_whitelist(warn=True)
        capabilities = [
            _mcp_tool_to_capability(
                self.name,
                tool,
                display_name=str(self._card.config.get("display_name") or ""),
                whitelist=whitelist,
            )
            for tool in tools
        ]
        self._capability_cache = (now, capabilities)
        return list(capabilities)

    async def invoke_capability(  # pylint: disable=too-many-return-statements
        self,
        invocation: DriverInvocation,
    ) -> DriverInvocationResult:
        """Invoke one MCP tool capability through Driver policy."""
        try:
            (
                protocol,
                driver_name,
                kind,
                action,
                tool_name,
            ) = parse_capability_id(
                invocation.capability_id,
            )
        except ValueError as exc:
            return DriverInvocationResult(
                ok=False,
                error_type="invalid_capability_id",
                message=str(exc),
            )
        if (
            protocol != PROTOCOL_MCP
            or driver_name != self.name
            or kind != CAPABILITY_KIND_TOOL
            or action != DRIVER_OPERATION_INVOKE
        ):
            return DriverInvocationResult(
                ok=False,
                error_type="unsupported_capability",
                message=(
                    f"Unsupported MCP capability: {invocation.capability_id}"
                ),
            )
        whitelist = self._card_tool_whitelist()
        if not mcp_tool_is_enabled(whitelist, tool_name):
            return DriverInvocationResult(
                ok=False,
                error_type="tool_disabled",
                message=(
                    f"MCP tool '{tool_name}' is disabled for driver "
                    f"'{self.name}'"
                ),
                metadata={
                    "driver_name": self.name,
                    "tool_name": tool_name,
                },
            )
        subjects = _subjects_from_context(invocation.request_context)
        subject = subjects[0]
        try:
            value = await self._guarded_execute(
                subject,
                operation=DRIVER_OPERATION_INVOKE,
                target=PolicyTarget(kind=CAPABILITY_KIND_TOOL, name=tool_name),
                request_context=invocation.request_context,
                subjects=subjects,
                tool_name=tool_name,
                arguments=dict(invocation.payload or {}),
            )
        except DriverPermissionDeniedError as exc:
            return DriverInvocationResult(
                ok=False,
                error_type="driver_policy_denied",
                message=exc.to_user_message(),
                metadata=exc.to_result(),
            )
        except ApprovalRequiredError as exc:
            return DriverInvocationResult(
                ok=False,
                error_type="driver_policy_approval_required",
                message=str(exc),
            )
        except Exception as exc:
            logger.warning(
                "MCP capability invocation failed for Driver '%s' "
                "tool '%s': %s",
                self.name,
                tool_name,
                exc,
                exc_info=True,
            )
            return DriverInvocationResult(
                ok=False,
                error_type="execution_error",
                message=str(exc),
                metadata={"driver_name": self.name, "tool_name": tool_name},
            )
        return DriverInvocationResult(ok=True, value=value)

    async def _guarded_execute(
        self,
        subject: str,
        operation: str = DRIVER_OPERATION_INVOKE,
        request_context: dict[str, str] | None = None,
        target: PolicyTarget | None = None,
        subjects: list[str] | tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> Any:
        """MCP request-response policy + credential scaffold."""
        context = await self._authorize_invocation(
            subject,
            operation=operation,
            target=target,
            request_context=request_context,
            subjects=subjects,
            extras=dict(kwargs),
        )
        credential = await self._credential_provider.resolve()
        return await self._execute(credential, context, **kwargs)


def validate_mcp_endpoint(card: DriverCard) -> None:
    """Validate MCP endpoint shape beyond generic DriverCard checks."""
    endpoint = card.endpoint
    transport = str(endpoint.get("transport") or "stdio")
    if transport == "stdio":
        command = endpoint.get("command")
        if not isinstance(command, str) or not command.strip():
            raise DriverCardError(
                f"DriverCard {card.name} stdio endpoint.command must be "
                "a non-empty string",
            )
        args = endpoint.get("args")
        if args is not None and (
            not isinstance(args, list)
            or not all(isinstance(item, str) for item in args)
        ):
            raise DriverCardError(
                f"DriverCard {card.name} endpoint.args must be a list "
                "of strings",
            )
        cwd = endpoint.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise DriverCardError(
                f"DriverCard {card.name} endpoint.cwd must be a string",
            )
        return

    if transport not in {"streamable_http", "sse"}:
        raise DriverCardError(
            f"DriverCard {card.name} has unsupported MCP transport: "
            f"{transport}",
        )
    url = endpoint.get("url")
    if not isinstance(url, str) or not url.strip():
        raise DriverCardError(
            f"DriverCard {card.name} HTTP MCP endpoint.url must be "
            "a non-empty string",
        )


def _subjects_from_context(request_context: dict[str, str]) -> tuple[str, ...]:
    subjects: list[str] = []

    def add(subject: str) -> None:
        if subject and subject not in subjects:
            subjects.append(subject)

    explicit = str(request_context.get("subject") or "").strip()
    if explicit:
        add(explicit)

    user_id = str(request_context.get("user_id") or "").strip()
    if user_id:
        add(_typed_subject(PRINCIPAL_SUBJECT_USER, user_id))

    session_id = str(request_context.get("session_id") or "").strip()
    if session_id:
        add(_typed_subject(PRINCIPAL_SUBJECT_SESSION, session_id))

    channel = str(request_context.get("channel") or "").strip()
    if channel:
        add(_typed_subject(PRINCIPAL_SOURCE_CHANNEL, channel))

    return tuple(subjects or (SUBJECT_UNKNOWN_USER,))


def _typed_subject(kind: str, value: str) -> str:
    if value.startswith(f"{kind}:"):
        return value
    return f"{kind}:{value}"


def _mcp_tool_to_capability(
    driver_name: str,
    tool: Any,
    *,
    display_name: str = "",
    whitelist: frozenset[str] | None = None,
) -> DriverCapability:
    raw_tool = getattr(tool, "_tool", tool)
    name = str(getattr(raw_tool, "name", getattr(tool, "name", tool)))
    if name.startswith(f"mcp__{driver_name}__"):
        name = name[len(f"mcp__{driver_name}__") :]
    display_namespace = _tool_namespace_from_display_name(
        display_name,
        fallback=driver_name,
    )
    description = str(
        getattr(raw_tool, "description", getattr(tool, "description", ""))
        or "",
    )
    if display_namespace != driver_name and display_name:
        description = (
            f"{description}\n\n"
            f"MCP server display name: {display_name}. "
            f"Stable MCP client key: {driver_name}."
        ).strip()
    input_schema = (
        getattr(raw_tool, "inputSchema", None)
        or getattr(raw_tool, "input_schema", None)
        or getattr(tool, "input_schema", None)
        or {}
    )
    if not isinstance(input_schema, dict):
        input_schema = {}
    input_schema = dict(input_schema)
    input_schema.setdefault("type", "object")
    raw_props = input_schema.get("properties")
    properties = dict(raw_props) if isinstance(raw_props, dict) else {}
    background_spec: dict[str, Any] | None = None
    async_prop = properties.get("async")
    if isinstance(async_prop, dict) and async_prop.get("x-qwenpaw-background"):
        background_spec = {
            "default_async": bool(async_prop.get("default", True)),
            "timeout": int(async_prop.get("x-qwenpaw-timeout") or 99999),
            "session_prefix": str(
                async_prop.get("x-qwenpaw-session-prefix") or "",
            ),
        }
        properties["async"] = {
            k: v
            for k, v in async_prop.items()
            if not str(k).startswith("x-qwenpaw-")
        }
    input_schema["properties"] = properties
    input_schema.setdefault("required", [])
    cap_metadata: dict[str, Any] = {
        "driver_key": driver_name,
        "display_name": display_name or driver_name,
    }
    if background_spec is not None:
        cap_metadata["background_spec"] = background_spec
    return DriverCapability(
        # capability_id keeps the original MCP tool name (URL-encoded) so
        # invoke routing always resolves to the server-side name.
        capability_id=format_capability_id(
            PROTOCOL_MCP,
            driver_name,
            CAPABILITY_KIND_TOOL,
            DRIVER_OPERATION_INVOKE,
            name,
        ),
        driver_name=driver_name,
        protocol=PROTOCOL_MCP,
        kind=CAPABILITY_KIND_TOOL,
        action=DRIVER_OPERATION_INVOKE,
        name=name,
        description=description,
        input_schema=input_schema,
        # A letter-led namespace keeps the complete name compatible with
        # stricter OpenAI-compatible providers without discarding valid
        # leading characters from the original MCP tool name.
        exposure=CapabilityExposure(
            as_tool=True,
            namespace=display_namespace,
            tool_name=f"{display_namespace}__{_sanitize_tool_name(name)}",
        ),
        metadata=cap_metadata,
        enabled=mcp_tool_is_enabled(whitelist, name),
    )


_BRACKET_SESSION_RE = re.compile(
    r"^\[?\s*session(?:_id)?\s*:\s*([A-Za-z0-9_-]{4,64})\s*\]?$",
    re.IGNORECASE,
)


def _clean_session_header(raw: Any) -> str:
    if raw is None:
        return ""
    cleaned = str(raw).strip()
    if not cleaned:
        return ""
    match = _BRACKET_SESSION_RE.match(cleaned)
    if match:
        return match.group(1)
    return cleaned


def _parse_bool_arg(raw: Any, *, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip().lower()
        if not stripped:
            return default
        if stripped in {"false", "0", "no", "off"}:
            return False
        if stripped in {"true", "1", "yes", "on"}:
            return True
    return bool(raw)


def _extract_mcp_text(value: Any) -> str:
    content = getattr(value, "content", None)
    if content is not None:
        parts = [
            str(getattr(item, "text", ""))
            for item in content
            if getattr(item, "text", None) is not None
        ]
        joined = "\n".join(part for part in parts if part).strip()
        if joined:
            return joined
    if isinstance(value, str):
        return value.strip()
    return str(value or "").strip()


# _TOOL_NAME_SAFE_CHARS matches characters *outside* the allowed set (for
# replacement);
# _TOOL_NAME_ALLOWED matches a string composed *entirely* of allowed
# characters (for fast-path check).
_TOOL_NAME_SAFE_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_TOOL_NAME_ALLOWED = re.compile(r"[A-Za-z0-9_-]+")


def _sanitize_tool_name(name: str) -> str:
    """Rewrite an MCP tool name using provider-compatible characters.

    Names that already match the pattern are returned unchanged.
    Characters outside the allowed set are replaced with ``_`` and leading/
    trailing replacement underscores are stripped. An empty result falls
    back to ``"tool"``. Valid leading characters are preserved so distinct
    MCP tool names remain distinct after exposure.
    """
    if _TOOL_NAME_ALLOWED.fullmatch(name):
        return name
    return _TOOL_NAME_SAFE_CHARS.sub("_", name).strip("_") or "tool"


def _sanitize_tool_namespace(name: str) -> str:
    """Return a letter-led namespace for strict provider compatibility."""
    cleaned = _TOOL_NAME_SAFE_CHARS.sub("_", name.strip())
    if not cleaned:
        return "tool"
    if re.match(r"[A-Za-z]", cleaned):
        return cleaned
    return f"tool_{cleaned}"


def _tool_namespace_from_display_name(
    display_name: str,
    *,
    fallback: str,
) -> str:
    cleaned = _TOOL_NAME_SAFE_CHARS.sub("_", display_name.strip())
    if not cleaned.strip("_"):
        cleaned = fallback
    return _sanitize_tool_namespace(cleaned)
