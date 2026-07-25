# -*- coding: utf-8 -*-
"""Signal setup should not require hand-assembling a launcher.

Three things used to be the user's problem and are now the channel's:

* finding an unpacked signal-cli that simply is not on ``$PATH``;
* pinning a JDK for signal-cli alone, which the setup docs solved with a
  hand-written wrapper script that hardcoded both the JDK path and the
  release version;
* noticing that an old signal-cli silently omits the ``mentions`` array,
  which makes ``require_mention`` drop every group message with no
  visible cause.
"""

# pylint: disable=protected-access

import logging

import pytest

from qwenpaw.app.channels.signal.subprocess_client import (
    SignalSubprocessClient,
)


def _client(**overrides):
    kwargs = {"account": "+15551234567"}
    kwargs.update(overrides)
    return SignalSubprocessClient(**kwargs)


def _fake_release(root, version, executable=True):
    """Create an unpacked-release layout: <root>/signal-cli-<v>/bin/signal-cli."""
    path = root / f"signal-cli-{version}" / "bin" / "signal-cli"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755 if executable else 0o644)
    return path


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def test_discovery_prefers_newest_version(tmp_path, monkeypatch):
    """0.14.5 must win over 0.9.x — string sort would pick the wrong one."""
    for version in ("0.9.2", "0.13.24", "0.14.5"):
        _fake_release(tmp_path, version)
    monkeypatch.setattr(
        SignalSubprocessClient,
        "_CLI_SEARCH_GLOBS",
        (str(tmp_path / "signal-cli-*" / "bin" / "signal-cli"),),
    )
    assert SignalSubprocessClient.discover_signal_cli().endswith(
        "signal-cli-0.14.5/bin/signal-cli",
    )


def test_discovery_ignores_non_executable(tmp_path, monkeypatch):
    _fake_release(tmp_path, "0.14.5", executable=False)
    monkeypatch.setattr(
        SignalSubprocessClient,
        "_CLI_SEARCH_GLOBS",
        (str(tmp_path / "signal-cli-*" / "bin" / "signal-cli"),),
    )
    assert SignalSubprocessClient.discover_signal_cli() is None


def test_discovery_returns_none_when_nothing_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        SignalSubprocessClient,
        "_CLI_SEARCH_GLOBS",
        (str(tmp_path / "nothing-here-*" / "bin" / "signal-cli"),),
    )
    assert SignalSubprocessClient.discover_signal_cli() is None


def test_unresolvable_path_falls_back_to_discovery(tmp_path, monkeypatch):
    found = _fake_release(tmp_path, "0.14.5")
    monkeypatch.setattr(
        SignalSubprocessClient,
        "_CLI_SEARCH_GLOBS",
        (str(tmp_path / "signal-cli-*" / "bin" / "signal-cli"),),
    )
    client = _client(signal_cli_path="signal-cli-not-on-path")

    assert client._binary_available() is True
    # The resolved path is adopted, so the spawn command uses it.
    assert client._signal_cli_path == str(found)


def test_explicit_working_path_is_not_overridden(tmp_path, monkeypatch):
    """An explicit, resolvable path must win over anything discovered."""
    explicit = _fake_release(tmp_path, "0.13.24")
    _fake_release(tmp_path, "0.14.5")
    monkeypatch.setattr(
        SignalSubprocessClient,
        "_CLI_SEARCH_GLOBS",
        (str(tmp_path / "signal-cli-*" / "bin" / "signal-cli"),),
    )
    client = _client(signal_cli_path=str(explicit))

    assert client._binary_available() is True
    assert client._signal_cli_path == str(explicit)


# ---------------------------------------------------------------------------
# JAVA_HOME pinning — replaces the wrapper script
# ---------------------------------------------------------------------------


def test_no_java_home_inherits_environment():
    """None means 'inherit ours', not 'empty environment'."""
    assert _client()._spawn_env() is None


def test_java_home_is_injected_without_dropping_the_environment(monkeypatch):
    monkeypatch.setenv("SOME_EXISTING_VAR", "kept")
    env = _client(java_home="/usr/lib/jvm/java-25-openjdk")._spawn_env()

    assert env["JAVA_HOME"] == "/usr/lib/jvm/java-25-openjdk"
    # The release launcher still needs PATH etc. to find the JDK.
    assert env.get("SOME_EXISTING_VAR") == "kept"


# ---------------------------------------------------------------------------
# version preflight
# ---------------------------------------------------------------------------


async def test_preflight_warns_on_version_that_drops_mentions(
    tmp_path,
    caplog,
):
    script = tmp_path / "signal-cli"
    script.write_text("#!/bin/sh\necho 'signal-cli 0.13.24'\n", encoding="utf-8")
    script.chmod(0o755)

    with caplog.at_level(logging.WARNING):
        await _client(signal_cli_path=str(script))._preflight_version()

    assert any("require_mention" in r.message for r in caplog.records)


async def test_preflight_quiet_on_supported_version(tmp_path, caplog):
    script = tmp_path / "signal-cli"
    script.write_text("#!/bin/sh\necho 'signal-cli 0.14.5'\n", encoding="utf-8")
    script.chmod(0o755)

    with caplog.at_level(logging.WARNING):
        await _client(signal_cli_path=str(script))._preflight_version()

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("path", ["/nonexistent/signal-cli", ""])
async def test_preflight_never_raises(path):
    """Startup must survive a probe failure — this is only diagnostics."""
    await _client(signal_cli_path=path)._preflight_version()
