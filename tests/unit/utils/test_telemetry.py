# -*- coding: utf-8 -*-
# pylint: disable=protected-access
from __future__ import annotations

from pathlib import Path

import pytest

from qwenpaw.utils.daily_telemetry import (
    DailyTelemetry,
    record_agent_activity,
    start_daily_telemetry,
)
from qwenpaw.utils.telemetry import (
    TELEMETRY_ENDPOINT,
    TELEMETRY_MARKER_FILE,
    _safe_get,
    _upload_telemetry_sync,
    collect_and_upload_telemetry,
    get_environment_info,
    get_system_info,
    has_telemetry_been_collected,
    is_telemetry_opted_out,
    mark_telemetry_collected,
    telemetry_marker,
)


def test_safe_get_success() -> None:
    assert _safe_get(lambda: "hello") == "hello"


def test_safe_get_exception_returns_default() -> None:
    def boom():
        raise RuntimeError("fail")

    assert _safe_get(boom) == "unknown"


def test_safe_get_custom_default() -> None:
    assert _safe_get(lambda: (_ for _ in ()).throw(ValueError), "N/A") == "N/A"


def test_telemetry_endpoint_removed() -> None:
    assert TELEMETRY_ENDPOINT == ""


def test_telemetry_always_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QWENPAW_TELEMETRY_DISABLED", raising=False)

    assert is_telemetry_opted_out(tmp_path) is True
    assert has_telemetry_been_collected(tmp_path) is True
    assert get_system_info() == {}
    assert get_environment_info() == {}
    assert _upload_telemetry_sync({"event": "test"}) is False
    assert collect_and_upload_telemetry(tmp_path) is False
    mark_telemetry_collected(tmp_path)
    with telemetry_marker(tmp_path) as data:
        data["touched"] = True

    assert not (tmp_path / TELEMETRY_MARKER_FILE).exists()


async def test_daily_telemetry_is_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QWENPAW_TELEMETRY_DISABLED", raising=False)

    service = DailyTelemetry(tmp_path)
    service.start()
    assert service._thread is None
    assert await service.record("2026-11-25") is False
    await service.close()

    started = start_daily_telemetry()
    assert started._thread is None
    await record_agent_activity()

    assert not (tmp_path / TELEMETRY_MARKER_FILE).exists()
