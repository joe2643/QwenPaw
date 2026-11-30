# -*- coding: utf-8 -*-
"""Third-party agent catalog and authentication endpoints."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..agent_context import get_agent_for_request
from ...harnesses import host_tools
from ...harnesses.base import HarnessAdapter, HarnessOperationNotSupportedError
from ...harnesses.registry import get_provider

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/harnesses", tags=["harnesses"])


class HarnessLoginRequest(BaseModel):
    """Options for starting a provider login."""

    device_code: bool = False
    settings: dict[str, Any] = Field(default_factory=dict)


class HarnessStatusRequest(BaseModel):
    """Provider settings used for one live status probe."""

    settings: dict[str, Any] = Field(default_factory=dict)


class HostToolCall(BaseModel):
    """One host tool call forwarded by a backend session's bridge."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


def _host_tool_context(request: Request):
    """The backend session a bridge speaks for, from its token alone."""
    context = host_tools.context_for(
        request.headers.get(host_tools.TOKEN_HEADER, ""),
    )
    if context is None:
        raise HTTPException(
            status_code=401,
            detail="Unknown or expired host tools token",
        )
    return context


@router.get("/host-tools")
async def get_host_tools(request: Request) -> dict:
    """List QwenPaw's own tools offered to one backend session."""
    context = _host_tool_context(request)
    agent_config, agent_ids = await host_tools.load_agent(context.agent_id)
    return {"tools": host_tools.tool_specs(agent_config, agent_ids)}


@router.post("/host-tools/call")
async def post_host_tool_call(body: HostToolCall, request: Request) -> dict:
    """Run one of QwenPaw's own tools for a backend session.

    A tool that fails, or may not be used, answers with ``is_error`` set:
    the model is to read why, as it does for any other tool.
    """
    context = _host_tool_context(request)
    manager = getattr(request.app.state, "multi_agent_manager", None)
    try:
        text = await host_tools.call_tool(
            manager,
            context,
            body.name,
            body.arguments,
        )
    except (PermissionError, ValueError) as exc:
        return {"text": str(exc), "is_error": True}
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning(
            "host tool %s failed for agent %s",
            body.name,
            context.agent_id,
            exc_info=True,
        )
        return {"text": f"{body.name} failed: {exc}", "is_error": True}
    return {"text": text, "is_error": False}


@router.get("/host-tools/mcp/{driver_name}")
async def get_host_mcp_tools(driver_name: str, request: Request) -> dict:
    """List tools exposed by one host-bridged MCP driver for a session."""
    context = _host_tool_context(request)
    manager = getattr(request.app.state, "multi_agent_manager", None)
    tools = await host_tools.list_mcp_tools(manager, context, driver_name)
    return {"tools": tools}


@router.post("/host-tools/mcp/{driver_name}/call")
async def post_host_mcp_tool_call(
    driver_name: str,
    body: HostToolCall,
    request: Request,
) -> dict:
    """Run one host-bridged MCP tool through the agent's DriverManager."""
    context = _host_tool_context(request)
    manager = getattr(request.app.state, "multi_agent_manager", None)
    try:
        text, is_error = await host_tools.call_mcp_tool(
            manager,
            context,
            driver_name,
            body.name,
            body.arguments,
        )
    except (PermissionError, ValueError) as exc:
        return {"text": str(exc), "is_error": True}
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning(
            "host MCP tool %s.%s failed for agent %s",
            driver_name,
            body.name,
            context.agent_id,
            exc_info=True,
        )
        return {"text": f"{body.name} failed: {exc}", "is_error": True}
    return {"text": text, "is_error": is_error}


@router.get("")
async def get_harnesses(request: Request) -> dict:
    """Return supported and planned third-party agent backends."""
    workspace = await get_agent_for_request(request)
    config = workspace.config
    provider_settings = {
        config.backend: dict(config.backend_settings),
    }
    providers = await workspace.harness_runtime.providers(provider_settings)
    return {"providers": [item.model_dump() for item in providers]}


def _supported_provider(provider_id: str):
    """Resolve an enabled provider or return a client-facing error."""
    try:
        provider = get_provider(provider_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if provider.coming_soon:
        raise HTTPException(
            status_code=409,
            detail=f"{provider.name} is not available yet",
        )
    return provider


async def _capability_unavailable_message(
    adapter: HarnessAdapter,
) -> str | None:
    """Read provider availability without blocking the event loop."""
    return await asyncio.to_thread(
        getattr,
        adapter,
        "capability_unavailable_message",
    )


@router.get("/{provider_id}/models")
async def get_harness_models(
    provider_id: str,
    request: Request,
) -> dict:
    """Return provider-owned models for the current account."""
    _supported_provider(provider_id)
    workspace = await get_agent_for_request(request)
    config = workspace.config
    settings = (
        dict(config.backend_settings) if config.backend == provider_id else {}
    )
    adapter = await workspace.harness_runtime.adapter(provider_id, settings)
    unavailable_message = await _capability_unavailable_message(adapter)
    if unavailable_message:
        return {
            "models": [],
            "message": unavailable_message,
        }
    models = await adapter.models()
    return {"models": [item.model_dump() for item in models]}


@router.get("/{provider_id}/mcp")
async def get_harness_mcp(
    provider_id: str,
    request: Request,
) -> dict:
    """Return read-only MCP servers owned by one Provider."""
    provider = _supported_provider(provider_id)
    if not provider.capabilities.provider_mcp_discovery:
        return {"servers": []}
    workspace = await get_agent_for_request(request)
    config = workspace.config
    settings = (
        dict(config.backend_settings) if config.backend == provider_id else {}
    )
    adapter = await workspace.harness_runtime.adapter(provider_id, settings)
    unavailable_message = await _capability_unavailable_message(adapter)
    if unavailable_message:
        return {
            "servers": [],
            "message": unavailable_message,
        }
    servers = await adapter.discover_mcp(workspace.workspace_dir.resolve())
    return {"servers": [item.model_dump() for item in servers]}


@router.get("/{provider_id}/skills")
async def get_harness_skills(
    provider_id: str,
    request: Request,
) -> dict:
    """Return read-only Skills owned by one Provider."""
    provider = _supported_provider(provider_id)
    if not provider.capabilities.provider_skills_discovery:
        return {"skills": []}
    workspace = await get_agent_for_request(request)
    config = workspace.config
    settings = (
        dict(config.backend_settings) if config.backend == provider_id else {}
    )
    adapter = await workspace.harness_runtime.adapter(provider_id, settings)
    unavailable_message = await _capability_unavailable_message(adapter)
    if unavailable_message:
        return {
            "skills": [],
            "message": unavailable_message,
        }
    skills = await adapter.discover_skills(
        workspace.workspace_dir.resolve(),
    )
    return {"skills": [item.model_dump() for item in skills]}


@router.post("/{provider_id}/status")
async def post_harness_status(
    provider_id: str,
    body: HarnessStatusRequest,
    request: Request,
) -> dict:
    """Probe a provider using unsaved agent backend settings."""
    _supported_provider(provider_id)
    workspace = await get_agent_for_request(request)
    adapter = await workspace.harness_runtime.adapter(
        provider_id,
        body.settings,
    )
    provider = await adapter.status()
    provider.capabilities = get_provider(provider_id).capabilities
    return provider.model_dump()


@router.post("/{provider_id}/login")
async def post_harness_login(
    provider_id: str,
    body: HarnessLoginRequest,
    request: Request,
) -> dict:
    """Start a provider-owned login flow."""
    _supported_provider(provider_id)
    workspace = await get_agent_for_request(request)
    adapter = await workspace.harness_runtime.adapter(
        provider_id,
        body.settings,
    )
    return await adapter.start_login(device_code=body.device_code)


@router.post("/{provider_id}/logout")
async def post_harness_logout(
    provider_id: str,
    body: HarnessStatusRequest,
    request: Request,
) -> dict:
    """Log out through the provider-owned runtime."""
    _supported_provider(provider_id)
    workspace = await get_agent_for_request(request)
    adapter = await workspace.harness_runtime.adapter(
        provider_id,
        body.settings,
    )
    try:
        await adapter.logout()
    except HarnessOperationNotSupportedError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "logout_not_supported",
                "message": str(exc),
            },
        ) from exc
    return {"ok": True}


__all__ = ["router"]
