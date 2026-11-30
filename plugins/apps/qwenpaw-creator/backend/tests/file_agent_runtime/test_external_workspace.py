# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Creator Agent access to a configured external workspace root."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from services.file_agent_runtime import (
    AgentModelTurn,
    AgentRunStatus,
    AgentToolCall,
    CallbackAgentChatClient,
    FileCreatorAgentRuntime,
)
from services.project_files.facade import CreatorFileServices
from services.project_files.models import Project
from services.external_workspace import (
    EXTERNAL_WORKSPACE_TOOL_NAMES,
    ExternalWorkspaceError,
    external_workspace_tool_manifests,
    invoke_external_workspace_tool,
)

pytestmark = pytest.mark.unit

PROJECT_ID = "project-1"
SESSION_ID = "session-1"


def _create_project(
    tmp_path: Path,
    *,
    initial_goal: str,
) -> CreatorFileServices:
    services = CreatorFileServices.create(
        (tmp_path / "creator-data").resolve(),
    )

    def initialize(staged_root: Path) -> None:
        services.sessions.initialize_staged_project(
            staged_root,
            PROJECT_ID,
            session_id=SESSION_ID,
            conversation_id="conversation-1",
            initial_goal=initial_goal,
            goal_id="goal-1",
            initial_message_id="message-initial",
            initial_client_message_id="client-initial",
        )

    snapshot = services.projects.create(
        Project.new(project_id=PROJECT_ID, name="Initial"),
        initialize_staged_project=initialize,
    )
    services.poller.note_commit(snapshot)
    return services


def _png(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color="white").save(path, format="PNG")
    return path.read_bytes()


async def _wait_for(predicate, *, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition was not met in time")
        await asyncio.sleep(0.02)


def test_external_workspace_manifests_only_when_root_is_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("CREATOR_EXTERNAL_WORKSPACE_CONFIG_PATH", raising=False)
    monkeypatch.setenv("CREATOR_DATA_ROOT", str(tmp_path / "creator-data"))
    assert external_workspace_tool_manifests() == []

    root = tmp_path / "short-pipeline"
    root.mkdir()
    monkeypatch.setenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", str(root))

    names = {
        item["function"]["name"]
        for item in external_workspace_tool_manifests()
    }
    assert names == EXTERNAL_WORKSPACE_TOOL_NAMES


def test_external_workspace_lists_and_reads_text_under_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "short-pipeline"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "guide.md").write_text("hello creator", encoding="utf-8")
    _png(root / "assets" / "hero.png")
    monkeypatch.setenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", str(root))
    services = _create_project(tmp_path, initial_goal="inspect external files")

    listing = invoke_external_workspace_tool(
        services,
        project_id=PROJECT_ID,
        name="list_external_workspace",
        arguments={
            "projectId": "ignored-model-project-id",
            "path": "",
            "maxEntries": 10,
        },
    )

    assert listing["ok"] is True
    assert listing["root"] == str(root.resolve())
    assert [item["path"] for item in listing["entries"]] == ["assets", "docs"]

    page = invoke_external_workspace_tool(
        services,
        project_id=PROJECT_ID,
        name="read_external_workspace_file",
        arguments={"path": "docs/guide.md", "offset": 0, "maxBytes": 64},
    )
    assert page["content"] == "hello creator"
    assert page["eof"] is True
    assert page["mediaType"] == "text/markdown"


def test_external_workspace_rejects_traversal_and_symlink_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "short-pipeline"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (root / "escape").symlink_to(outside)
    monkeypatch.setenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", str(root))
    services = _create_project(tmp_path, initial_goal="inspect external files")

    with pytest.raises(ExternalWorkspaceError):
        invoke_external_workspace_tool(
            services,
            project_id=PROJECT_ID,
            name="read_external_workspace_file",
            arguments={"path": "../outside.txt"},
        )
    with pytest.raises(ExternalWorkspaceError):
        invoke_external_workspace_tool(
            services,
            project_id=PROJECT_ID,
            name="read_external_workspace_file",
            arguments={"path": "escape"},
        )


def test_external_workspace_imports_media_as_project_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "short-pipeline"
    content = _png(root / "assets" / "hero.png")
    monkeypatch.setenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", str(root))
    services = _create_project(tmp_path, initial_goal="import external media")

    result = invoke_external_workspace_tool(
        services,
        project_id=PROJECT_ID,
        name="import_external_workspace_file",
        arguments={"path": "assets/hero.png"},
    )

    assert result["ok"] is True
    assert result["replayed"] is False
    item = result["items"][0]
    assert item["name"] == "hero.png"
    assert item["checksum"] == hashlib.sha256(content).hexdigest()
    snapshot = services.projects.read(PROJECT_ID)
    version = snapshot.project.assets.source_versions_by_id[
        item["assetVersionId"]
    ]
    assert version.media_kind == "image"
    assert version.file_id is not None
    assert snapshot.project.sources.sources.order


def test_driver_exposes_and_invokes_external_workspace_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "short-pipeline"
    root.mkdir()
    (root / "PIPELINE-RULES.md").write_text("rules", encoding="utf-8")
    monkeypatch.setenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", str(root))
    turn = 0

    async def callback(messages, tools):
        nonlocal turn
        names = {item["function"]["name"] for item in tools}
        assert "list_external_workspace" in names
        assert "read_external_workspace_file" in names
        assert "import_external_workspace_file" in names
        turn += 1
        if turn == 1:
            return AgentModelTurn(
                tool_calls=(
                    AgentToolCall(
                        call_id="read-1",
                        name="read_external_workspace_file",
                        arguments={
                            "projectId": "ignored-model-project-id",
                            "path": "PIPELINE-RULES.md",
                        },
                    ),
                ),
            )
        return AgentModelTurn(content="已读取 external workspace。")

    async def scenario():
        services = _create_project(
            tmp_path,
            initial_goal="read external files",
        )
        driver = FileCreatorAgentRuntime(
            services,
            model_client=CallbackAgentChatClient(callback),
            poll_interval_seconds=0.01,
        )
        await driver.start()
        driver.notify(PROJECT_ID)
        await _wait_for(
            lambda: (
                services.sessions.get_project_session(
                    PROJECT_ID,
                ).last_consumed_message_seq
                == 1
            ),
        )
        await driver.wait_until_idle(PROJECT_ID)
        messages = services.sessions.list_messages(PROJECT_ID, SESSION_ID)
        runs = driver.runs.list(PROJECT_ID)
        await driver.stop()
        return messages, runs

    messages, runs = asyncio.run(scenario())
    assert runs[0].status is AgentRunStatus.SUCCEEDED
    tool_result = next(item for item in messages if item.role == "tool")
    payload = json.loads(tool_result.content_parts[0].text or "{}")
    assert payload["ok"] is True
    assert payload["content"] == "rules"


def test_driver_executes_multiple_external_workspace_tools_in_one_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "short-pipeline"
    root.mkdir()
    (root / "PIPELINE-RULES.md").write_text("rules", encoding="utf-8")
    monkeypatch.setenv("CREATOR_EXTERNAL_WORKSPACE_ROOT", str(root))
    turn = 0

    async def callback(messages, tools):
        nonlocal turn
        names = {item["function"]["name"] for item in tools}
        assert "list_external_workspace" in names
        assert "read_external_workspace_file" in names
        turn += 1
        if turn == 1:
            return AgentModelTurn(
                tool_calls=(
                    AgentToolCall(
                        call_id="list-1",
                        name="list_external_workspace",
                        arguments={
                            "projectId": "ignored-model-project-id",
                            "path": "",
                            "maxEntries": 10,
                        },
                    ),
                    AgentToolCall(
                        call_id="read-1",
                        name="read_external_workspace_file",
                        arguments={
                            "projectId": "ignored-model-project-id",
                            "path": "PIPELINE-RULES.md",
                        },
                    ),
                ),
            )
        assert messages[-2]["tool_call_id"] == "list-1"
        assert messages[-1]["tool_call_id"] == "read-1"
        return AgentModelTurn(content="已读取 external workspace。")

    async def scenario():
        services = _create_project(
            tmp_path,
            initial_goal="read external files",
        )
        driver = FileCreatorAgentRuntime(
            services,
            model_client=CallbackAgentChatClient(callback),
            poll_interval_seconds=0.01,
        )
        await driver.start()
        driver.notify(PROJECT_ID)
        await _wait_for(
            lambda: (
                services.sessions.get_project_session(
                    PROJECT_ID,
                ).last_consumed_message_seq
                == 1
            ),
        )
        await driver.wait_until_idle(PROJECT_ID)
        messages = services.sessions.list_messages(PROJECT_ID, SESSION_ID)
        events = services.sessions.list_events(PROJECT_ID, SESSION_ID)
        runs = driver.runs.list(PROJECT_ID)
        await driver.stop()
        return messages, events, runs

    messages, events, runs = asyncio.run(scenario())
    assert runs[0].status is AgentRunStatus.SUCCEEDED
    assert runs[0].tool_call_count == 2
    assistant_turn = next(
        item for item in messages if item.role == "assistant"
    )
    assert assistant_turn.metadata["openActionIds"] == ["list-1", "read-1"]
    assert [
        item.metadata["toolCallId"] for item in messages if item.role == "tool"
    ] == ["list-1", "read-1"]
    completed = [
        item for item in events if item.event_type == "agent.tool_completed"
    ]
    assert [item.payload["toolCallId"] for item in completed] == [
        "list-1",
        "read-1",
    ]
