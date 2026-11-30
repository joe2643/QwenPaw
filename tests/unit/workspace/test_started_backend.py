# -*- coding: utf-8 -*-
"""The backend a workspace instance was created for.

``Workspace.config`` follows agent.json: after a save, the instance that is
about to be replaced already reports the new backend.  A reload that has to
know whether the backend changed needs the one the instance started with.
"""

# pylint: disable=redefined-outer-name

import json
import os
from pathlib import Path

import pytest

from qwenpaw.app.workspace.workspace import Workspace
from qwenpaw.config.config import (
    AgentProfileConfig,
    AgentProfileRef,
    AgentsConfig,
    Config,
    load_agent_config,
    save_agent_config,
)
from qwenpaw.config.utils import get_config_path


@pytest.fixture
def workspace_dir(tmp_path, monkeypatch):
    workspace_dir = tmp_path / "workspaces" / "test_agent"
    workspace_dir.mkdir(parents=True)
    monkeypatch.setattr("qwenpaw.config.utils.WORKING_DIR", tmp_path)
    monkeypatch.setattr("qwenpaw.config.config.WORKING_DIR", tmp_path)
    root = Config(
        agents=AgentsConfig(
            active_agent="test_agent",
            profiles={
                "test_agent": AgentProfileRef(
                    id="test_agent",
                    workspace_dir=str(workspace_dir),
                ),
            },
        ),
    )
    config_path = Path(get_config_path())
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(root.model_dump(exclude_none=True)),
        encoding="utf-8",
    )
    save_agent_config(
        "test_agent",
        AgentProfileConfig(id="test_agent", name="Test", backend="agy"),
    )
    return workspace_dir


def test_started_backend_does_not_follow_a_later_save(workspace_dir):
    workspace = Workspace("test_agent", str(workspace_dir))
    assert workspace.config.backend == "agy"
    assert workspace.started_backend == "agy"

    changed = load_agent_config("test_agent")
    changed.backend = "qwenpaw"
    save_agent_config("test_agent", changed)
    agent_json = workspace_dir / "agent.json"
    stat = agent_json.stat()
    os.utime(agent_json, (stat.st_atime, stat.st_mtime + 5))

    # The instance sees the save ...
    assert workspace.config.backend == "qwenpaw"
    # ... but it was created for the other backend.
    assert workspace.started_backend == "agy"


def test_started_backend_is_unknown_before_the_config_is_read(workspace_dir):
    assert Workspace("test_agent", str(workspace_dir)).started_backend is None
