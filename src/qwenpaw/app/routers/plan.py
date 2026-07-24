# -*- coding: utf-8 -*-
"""Plan mode API endpoints.

Provides read-only plan state, an enable/disable toggle, and an SSE stream.

Ported from the pre-2.0 fork.  Two things changed:

* the disk fallback that parsed ``agent.plan_notebook`` out of the session
  state file is gone — 2.0 persists only ``agent.state_dict()`` and plan
  mode is not part of the agent, so that key never exists.  The fallback is
  replaced by a direct read of the live ``PlanMode`` notebook, which covers
  the same "SSE client connected late" case within a process lifetime.
* ``agentscope.plan.Plan`` → ``qwenpaw.plan.models.Plan``.
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Body, Request
from starlette.responses import StreamingResponse

from ...config.config import PlanConfig, save_agent_config
from ...plan.broadcast import (
    get_live_plan,
    register_sse_client,
    unregister_sse_client,
)
from ...plan.schemas import (
    PlanConfigResponse,
    PlanStateResponse,
    plan_to_response,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/plan", tags=["plan"])


async def _get_workspace(request: Request):
    from ..agent_context import get_agent_for_request

    return await get_agent_for_request(request)


def _plan_mode(workspace):
    """Return the workspace's ``PlanMode`` instance, if registered."""
    plugins = getattr(workspace, "plugins", None)
    modes = getattr(plugins, "modes", None) or []
    for mode in modes:
        if getattr(mode, "name", "") == "plan":
            return mode
    return None


def _plan_from_mode(
    workspace,
    session_id: str | None,
) -> PlanStateResponse | None:
    """Read the plan straight off the in-memory notebook."""
    mode = _plan_mode(workspace)
    if mode is None:
        return None
    try:
        # pylint: disable-next=protected-access
        notebooks = mode._notebooks
    except AttributeError:  # pragma: no cover - defensive
        return None

    nb = notebooks.get(session_id) if session_id else None
    if nb is None and not session_id:
        nb = next(iter(notebooks.values()), None)
    if nb is None or nb.current_plan is None:
        return None
    return plan_to_response(nb.current_plan)


@router.get(
    "/current",
    response_model=PlanStateResponse | None,
    summary="Get current plan state",
)
async def get_current_plan(
    request: Request,
    session_id: str | None = None,
) -> PlanStateResponse | None:
    """Return the current plan for the active session.

    Checks the live in-memory broadcast cache first (populated while the
    agent runs), then falls back to the notebook held by ``PlanMode``.
    """
    workspace = await _get_workspace(request)
    agent_id = workspace.agent_id

    found, live = get_live_plan(agent_id, session_id=session_id)
    logger.debug(
        "get_current_plan: agent=%s session_id=%r found=%s has_plan=%s",
        agent_id,
        session_id,
        found,
        live is not None,
    )
    if found:
        if live is None:
            return None
        try:
            return PlanStateResponse(**live)
        except Exception:
            logger.debug("Failed to parse live plan cache", exc_info=True)

    return _plan_from_mode(workspace, session_id)


@router.get(
    "/config",
    response_model=PlanConfigResponse,
    summary="Get plan config",
)
async def get_plan_config(request: Request) -> PlanConfigResponse:
    """Return whether plan mode is enabled for this agent."""
    workspace = await _get_workspace(request)
    plan_cfg = workspace.config.plan
    enabled = bool(getattr(plan_cfg, "enabled", False))
    return PlanConfigResponse(enabled=enabled)


@router.put(
    "/config",
    response_model=PlanConfigResponse,
    summary="Update plan config",
)
async def put_plan_config(
    request: Request,
    body: PlanConfigResponse = Body(...),
) -> PlanConfigResponse:
    """Persist ``plan.enabled`` into ``agent.json``."""
    workspace = await _get_workspace(request)
    if workspace.config.plan is None:
        workspace.config.plan = PlanConfig()
    workspace.config.plan.enabled = body.enabled
    save_agent_config(workspace.agent_id, workspace.config)
    return PlanConfigResponse(enabled=workspace.config.plan.enabled)


@router.get(
    "/stream",
    summary="SSE stream for plan updates",
)
async def plan_stream(request: Request) -> StreamingResponse:
    """Server-Sent Events endpoint for real-time plan updates.

    Subscribes to updates for the agent resolved from the request context
    (``X-Agent-Id`` header or active-agent fallback).
    """
    workspace = await _get_workspace(request)
    agent_id = workspace.agent_id

    q = register_sse_client(agent_id)

    async def event_generator():
        try:
            yield 'data: {"type": "connected"}\n\n'
            while True:
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=30.0)
                    yield (
                        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    )
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            unregister_sse_client(agent_id, q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
