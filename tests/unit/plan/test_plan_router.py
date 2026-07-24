# -*- coding: utf-8 -*-
"""Smoke tests for the ``/plan`` HTTP endpoints.

``get_agent_for_request`` is patched with a fake workspace so the tests
exercise the real router code (response models, live-cache lookup,
notebook fallback, SSE framing) without booting an agent.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from qwenpaw.app.routers import plan as plan_router_mod
from qwenpaw.plan import broadcast
from qwenpaw.plan.mode import PlanMode
from qwenpaw.plan.models import SubTask
from qwenpaw.plan.schemas import plan_to_response

AGENT_ID = "test-agent"

app = FastAPI()
app.include_router(plan_router_mod.router, prefix="/api")


@pytest.fixture
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture(autouse=True)
def _clean_broadcast_state():
    """Keep the module-level SSE registries isolated per test."""
    # pylint: disable=protected-access
    broadcast._queues.clear()
    broadcast._live_plan_cache.clear()
    yield
    broadcast._queues.clear()
    broadcast._live_plan_cache.clear()


def _workspace(mode: PlanMode | None = None, enabled: bool = False):
    """Build the minimal duck-typed workspace the router touches."""
    plan_cfg = SimpleNamespace(enabled=enabled)
    return SimpleNamespace(
        agent_id=AGENT_ID,
        config=SimpleNamespace(plan=plan_cfg),
        plugins=SimpleNamespace(modes=[mode] if mode else []),
    )


def _patch_workspace(ws):
    async def _fake(_request):
        return ws

    return patch.object(
        plan_router_mod,
        "_get_workspace",
        side_effect=_fake,
    )


async def _seeded_mode(session_id: str = "sess-1") -> PlanMode:
    """A PlanMode whose ``session_id`` notebook holds a live plan."""
    mode = PlanMode()
    # pylint: disable=protected-access
    nb = mode._build_notebook(session_id)
    mode._notebooks[session_id] = nb
    await nb.create_plan(
        name="router demo",
        description="d",
        expected_outcome="e",
        subtasks=[
            SubTask(name="s0", description="d0", expected_outcome="e0"),
        ],
    )
    return mode


class TestCurrentPlan:
    @pytest.mark.asyncio
    async def test_returns_null_when_nothing_known(self, client) -> None:
        with _patch_workspace(_workspace()):
            resp = await client.get("/api/plan/current")
        assert resp.status_code == 200
        assert resp.json() is None

    @pytest.mark.asyncio
    async def test_serves_live_cache(self, client) -> None:
        mode = await _seeded_mode("sess-1")
        plan = mode._notebooks["sess-1"].current_plan
        broadcast.broadcast_plan_update(
            AGENT_ID,
            {"type": "plan_update", "plan": plan_to_response(plan).model_dump()},
            session_id="sess-1",
        )

        with _patch_workspace(_workspace(mode)):
            resp = await client.get("/api/plan/current?session_id=sess-1")

        body = resp.json()
        assert resp.status_code == 200
        assert body["name"] == "router demo"
        assert body["subtasks"][0]["name"] == "s0"
        assert body["state"] == "todo"

    @pytest.mark.asyncio
    async def test_live_cache_null_means_cleared(self, client) -> None:
        broadcast.broadcast_plan_update(
            AGENT_ID,
            {"type": "plan_update", "plan": None},
            session_id="sess-1",
        )
        mode = await _seeded_mode("sess-1")
        with _patch_workspace(_workspace(mode)):
            resp = await client.get("/api/plan/current?session_id=sess-1")
        assert resp.json() is None

    @pytest.mark.asyncio
    async def test_falls_back_to_notebook(self, client) -> None:
        """Cold API process: no cache entry, but the mode holds a plan."""
        mode = await _seeded_mode("sess-1")
        broadcast._live_plan_cache.clear()  # pylint: disable=W0212

        with _patch_workspace(_workspace(mode)):
            resp = await client.get("/api/plan/current?session_id=sess-1")

        assert resp.status_code == 200
        assert resp.json()["name"] == "router demo"

    @pytest.mark.asyncio
    async def test_unknown_session_is_null(self, client) -> None:
        mode = await _seeded_mode("sess-1")
        broadcast._live_plan_cache.clear()  # pylint: disable=W0212
        with _patch_workspace(_workspace(mode)):
            resp = await client.get("/api/plan/current?session_id=other")
        assert resp.json() is None


class TestPlanConfig:
    @pytest.mark.asyncio
    async def test_get_reflects_config(self, client) -> None:
        with _patch_workspace(_workspace(enabled=True)):
            resp = await client.get("/api/plan/config")
        assert resp.status_code == 200
        assert resp.json() == {"enabled": True}

    @pytest.mark.asyncio
    async def test_put_persists(self, client) -> None:
        ws = _workspace(enabled=False)
        saved: list = []

        with _patch_workspace(ws), patch.object(
            plan_router_mod,
            "save_agent_config",
            side_effect=lambda agent_id, cfg: saved.append((agent_id, cfg)),
        ):
            resp = await client.put(
                "/api/plan/config",
                json={"enabled": True},
            )

        assert resp.status_code == 200
        assert resp.json() == {"enabled": True}
        assert ws.config.plan.enabled is True
        assert saved and saved[0][0] == AGENT_ID


class _FakeRequest:
    """Minimal ``Request`` stand-in for the SSE generator.

    ``httpx``'s ASGI transport buffers the whole response body, so an
    endless SSE generator cannot be driven through ``AsyncClient.stream``.
    The generator is therefore consumed directly, which still exercises
    the real endpoint code — framing, heartbeat wiring and the
    register/unregister lifecycle.
    """

    def __init__(self, disconnect_after: int = 99) -> None:
        self._calls = 0
        self._disconnect_after = disconnect_after

    async def is_disconnected(self) -> bool:
        self._calls += 1
        return self._calls > self._disconnect_after


class TestPlanStream:
    @pytest.mark.asyncio
    async def test_stream_emits_connected_then_updates(self) -> None:
        with _patch_workspace(_workspace()):
            response = await plan_router_mod.plan_stream(_FakeRequest())

        assert response.media_type == "text/event-stream"
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"

        gen = response.body_iterator
        first = await asyncio.wait_for(gen.__anext__(), timeout=5)
        assert json.loads(first.split("data: ", 1)[1]) == {
            "type": "connected",
        }

        # The client is registered now, so a broadcast reaches it.
        assert AGENT_ID in broadcast._queues  # noqa: SLF001
        broadcast.broadcast_plan_update(
            AGENT_ID,
            {"type": "plan_update", "plan": None},
            session_id="sess-1",
        )

        second = await asyncio.wait_for(gen.__anext__(), timeout=5)
        payload = json.loads(second.split("data: ", 1)[1])
        assert payload["type"] == "plan_update"
        assert payload["plan"] is None
        assert payload["session_id"] == "sess-1"

        await gen.aclose()

    @pytest.mark.asyncio
    async def test_client_unregistered_on_disconnect(self) -> None:
        with _patch_workspace(_workspace()):
            response = await plan_router_mod.plan_stream(
                _FakeRequest(disconnect_after=0),
            )

        chunks = [c async for c in response.body_iterator]

        assert chunks == ['data: {"type": "connected"}\n\n']
        # pylint: disable-next=protected-access
        assert broadcast._queues.get(AGENT_ID) is None


class TestBroadcastModule:
    def test_register_unregister(self) -> None:
        q = broadcast.register_sse_client(AGENT_ID)
        assert AGENT_ID in broadcast._queues  # noqa: SLF001
        broadcast.unregister_sse_client(AGENT_ID, q)
        assert AGENT_ID not in broadcast._queues  # noqa: SLF001

    def test_get_live_plan_scoping(self) -> None:
        broadcast.broadcast_plan_update(
            AGENT_ID,
            {"type": "plan_update", "plan": {"id": "x"}},
            session_id="s1",
        )
        assert broadcast.get_live_plan(AGENT_ID, "s1") == (True, {"id": "x"})
        assert broadcast.get_live_plan(AGENT_ID, "s2") == (False, None)
        assert broadcast.get_live_plan("other-agent") == (False, None)

    def test_clear_live_plan(self) -> None:
        broadcast.broadcast_plan_update(
            AGENT_ID,
            {"type": "plan_update", "plan": {"id": "x"}},
            session_id="s1",
        )
        broadcast.clear_live_plan(AGENT_ID, "s1")
        assert broadcast.get_live_plan(AGENT_ID, "s1") == (False, None)

    def test_full_queue_does_not_raise(self) -> None:
        q = broadcast.register_sse_client(AGENT_ID)
        for _ in range(q.maxsize):
            q.put_nowait({"filler": True})
        broadcast.broadcast_plan_update(
            AGENT_ID,
            {"type": "plan_update", "plan": None},
        )
        broadcast.unregister_sse_client(AGENT_ID, q)
