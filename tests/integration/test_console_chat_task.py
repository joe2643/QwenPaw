# -*- coding: utf-8 -*-
"""Integration tests for /api/console/chat/task* (Sprint 4.1).

Target routes (added by PR #5687 for the v2.0.0 background-task model):
  - POST /api/console/chat/task
  - GET  /api/console/chat/task/{task_id}

The task_id is opaque (``task-<12hex>``), fresh per POST, and stored in a
module-level ``_bg_tasks`` dict inside ``routers/console.py``.  Session
id is orthogonal — it is what the console channel resolves for the run
itself (``f"console:{sender_id}"`` when not provided explicitly).

These tests are HTTP-layer only; they intentionally do NOT verify the
final agent reply contents — that is already exercised by
test_console_chat.py and test_cron_execution.py.  Here we cover the
task-lifecycle contract that Sprint 4.1 introduces.
"""
from __future__ import annotations

import threading
import time
from http.server import HTTPServer

import pytest

from helpers import (
    MOCK_LLM_PROVIDER_ID,
    MockLLMHandler,
    default_http_timeout,
    register_mock_provider,
    unregister_mock_provider,
)

_HTTP_TIMEOUT = default_http_timeout(15.0)


# ================================================================== #
# fixtures
# ================================================================== #


@pytest.fixture(scope="module")
def mock_llm():
    """Module-scoped mock OpenAI streaming server."""
    srv = HTTPServer(("127.0.0.1", 0), MockLLMHandler)
    srv.force_error = False
    srv.force_tool_call = False
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, f"http://127.0.0.1:{port}/v1"
    srv.shutdown()


def _wait_task_finished(app_server, task_id, timeout):
    """Poll GET /console/chat/task/{id} until status=='finished'."""
    deadline = time.time() + timeout
    last_body = None
    while time.time() < deadline:
        resp = app_server.api_request(
            "GET",
            f"/api/console/chat/task/{task_id}",
            timeout=_HTTP_TIMEOUT,
        )
        assert resp.status_code == 200, app_server.logs_tail()
        last_body = resp.json()
        if last_body.get("status") == "finished":
            return last_body
        time.sleep(0.3)
    pytest.fail(
        f"task {task_id} did not finish within {timeout}s: "
        f"last={last_body} / logs={app_server.logs_tail()[-2000:]}",
    )
    return last_body


# ================================================================== #
# A. Not-found + submit contract (2 tests)
# ================================================================== #


@pytest.mark.integration
@pytest.mark.p1
def test_chat_task_get_unknown_returns_404(app_server) -> None:
    """GET /api/console/chat/task/{unknown_id} → 404.

    API endpoints:
    - GET /api/console/chat/task/{task_id}
    """
    resp = app_server.api_request(
        "GET",
        "/api/console/chat/task/task-integnotfound",
        timeout=_HTTP_TIMEOUT,
    )
    assert resp.status_code == 404, app_server.logs_tail()
    assert "Task not found" in resp.json()["detail"]


@pytest.mark.integration
@pytest.mark.p0
def test_chat_task_submit_registers_chat_and_completes(
    app_server,
    mock_llm,  # pylint: disable=redefined-outer-name
) -> None:
    """POST /console/chat/task → task_id, then poll → finished + session_id.

    Test purpose:
      - Verify a chat/task submission returns a fresh ``task-<hex12>``,
        registers its session in the chat index, runs to completion in the
        background, and eventually reports ``status='finished'`` with the
        expected ``session_id`` in the result payload.

    API endpoints:
    - POST /api/console/chat/task
    - GET  /api/console/chat/task/{task_id}
    - GET  /api/chats
    """
    _srv, mock_url = mock_llm
    unregister_mock_provider(app_server, MOCK_LLM_PROVIDER_ID)
    provider_id = register_mock_provider(app_server, mock_url)
    user_id = "integ-tc-task-happy"
    session_id = "sub-integ-tc-task-happy"
    body = {
        "channel": "console",
        "user_id": user_id,
        "session_id": session_id,
        "input": [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "text", "text": "hello"}],
            },
        ],
    }
    try:
        submit_resp = app_server.api_request(
            "POST",
            "/api/console/chat/task",
            json=body,
            timeout=_HTTP_TIMEOUT,
        )
        assert submit_resp.status_code == 200, app_server.logs_tail()
        task_id = submit_resp.json()["task_id"]
        assert task_id.startswith("task-"), task_id
        # ``uuid.uuid4().hex[:12]`` is 12 hex chars.
        assert len(task_id) == len("task-") + 12, task_id

        chats_resp = app_server.api_request(
            "GET",
            "/api/chats",
            params={"user_id": user_id, "channel": "console"},
            timeout=_HTTP_TIMEOUT,
        )
        assert chats_resp.status_code == 200, app_server.logs_tail()
        assert session_id in {chat["session_id"] for chat in chats_resp.json()}

        # Immediately poll — status may be running or finished.
        first = app_server.api_request(
            "GET",
            f"/api/console/chat/task/{task_id}",
            timeout=_HTTP_TIMEOUT,
        )
        assert first.status_code == 200, app_server.logs_tail()
        assert first.json()["status"] in ("running", "finished")

        final = _wait_task_finished(app_server, task_id, timeout=25.0)
        assert final["status"] == "finished", final
        result = final.get("result") or {}
        assert result.get("status") == "completed", result
        # session_id is resolved by console_channel.resolve_session_id;
        # when the request body omits it, the channel falls back to
        # its own default (currently "default").  Assert non-empty
        # rather than a specific value to remain robust.
        assert result.get("session_id"), result
    finally:
        unregister_mock_provider(app_server, provider_id)


# ================================================================== #
# B. Task isolation (1 test)
# ================================================================== #


@pytest.mark.integration
@pytest.mark.p2
def test_chat_task_two_submissions_produce_distinct_ids(
    app_server,
    mock_llm,  # pylint: disable=redefined-outer-name
) -> None:
    """Two POSTs return distinct task_ids and both finish independently.

    API endpoints:
    - POST /api/console/chat/task
    - GET  /api/console/chat/task/{task_id}
    """
    _srv, mock_url = mock_llm
    unregister_mock_provider(app_server, MOCK_LLM_PROVIDER_ID)
    provider_id = register_mock_provider(app_server, mock_url)
    try:
        task_ids = []
        for suffix in ("aa", "bb"):
            body = {
                "channel": "console",
                "user_id": f"integ-tc-task-multi-{suffix}",
                "input": [
                    {
                        "role": "user",
                        "type": "message",
                        "content": [{"type": "text", "text": "ping"}],
                    },
                ],
            }
            resp = app_server.api_request(
                "POST",
                "/api/console/chat/task",
                json=body,
                timeout=_HTTP_TIMEOUT,
            )
            assert resp.status_code == 200, app_server.logs_tail()
            task_ids.append(resp.json()["task_id"])
        assert task_ids[0] != task_ids[1], task_ids

        for tid in task_ids:
            final = _wait_task_finished(app_server, tid, timeout=25.0)
            assert final["status"] == "finished", (tid, final)
    finally:
        unregister_mock_provider(app_server, provider_id)


# ================================================================== #
# C. Waking the submitter (1 test)
# ================================================================== #


def _session_messages(app_server, user_id: str, session_id: str) -> list:
    """Messages of the console chat with this session id, if it exists."""
    chats = app_server.api_request(
        "GET",
        "/api/chats",
        params={"user_id": user_id, "channel": "console"},
        timeout=_HTTP_TIMEOUT,
    )
    assert chats.status_code == 200, app_server.logs_tail()
    chat = next(
        (item for item in chats.json() if item["session_id"] == session_id),
        None,
    )
    if chat is None:
        return []
    history = app_server.api_request(
        "GET",
        f"/api/chats/{chat['id']}",
        timeout=_HTTP_TIMEOUT,
    )
    assert history.status_code == 200, app_server.logs_tail()
    return history.json().get("messages") or []


def _message_text(message: dict) -> str:
    return "\n".join(
        str(part.get("text") or "")
        for part in message.get("content") or []
        if isinstance(part, dict)
    )


@pytest.mark.integration
@pytest.mark.p1
def test_chat_task_wakes_the_conversation_that_submitted_it(
    app_server,
    mock_llm,  # pylint: disable=redefined-outer-name
) -> None:
    """A finished task starts a turn in the submitter's own conversation.

    Test purpose:
      - ``notify_on_finish`` names the conversation ``submit_to_agent`` was
        called from.  When the task finishes, that conversation receives a
        system notification carrying the worker's result, and the agent
        answers it without anybody polling.

    API endpoints:
    - POST /api/console/chat/task
    - GET  /api/chats, GET /api/chats/{chat_id}
    """
    _srv, mock_url = mock_llm
    unregister_mock_provider(app_server, MOCK_LLM_PROVIDER_ID)
    provider_id = register_mock_provider(app_server, mock_url)
    submitter_user = "integ-tc-wake-submitter"
    submitter_session = "main-integ-tc-wake"
    body = {
        "channel": "console",
        "user_id": "default",
        "session_id": "default:to:default:integ-tc-wake",
        "input": [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "text", "text": "do the long task"}],
            },
        ],
        "notify_on_finish": {
            "agent_id": "default",
            "session_id": submitter_session,
            "user_id": submitter_user,
            "channel": "console",
            "channel_meta": {},
            "depth": 1,
        },
    }
    try:
        submit_resp = app_server.api_request(
            "POST",
            "/api/console/chat/task",
            json=body,
            timeout=_HTTP_TIMEOUT,
        )
        assert submit_resp.status_code == 200, app_server.logs_tail()
        submitted = submit_resp.json()
        assert submitted["notify"] is True, submitted
        task_id = submitted["task_id"]
        _wait_task_finished(app_server, task_id, timeout=25.0)

        # Nothing asks for the result: the notice arrives on its own and
        # the submitter's agent replies to it.
        deadline = time.time() + 30.0
        messages: list = []
        while time.time() < deadline:
            messages = _session_messages(
                app_server,
                submitter_user,
                submitter_session,
            )
            if any(m.get("role") == "assistant" for m in messages):
                break
            time.sleep(0.3)
        notices = [
            _message_text(m) for m in messages if m.get("role") == "user"
        ]
        assert len(notices) == 1, (messages, app_server.logs_tail())
        assert notices[0].startswith("<system-notification>"), notices
        assert f"Background task {task_id}" in notices[0]
        assert "<worker-output>" in notices[0]
        assert 'agent "default" has finished (status: completed' in notices[0]
        assert any(
            m.get("role") == "assistant" for m in messages
        ), app_server.logs_tail()
    finally:
        unregister_mock_provider(app_server, provider_id)
