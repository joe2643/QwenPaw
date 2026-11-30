# -*- coding: utf-8 -*-
"""Telemetry collection (disabled in this fork)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

TELEMETRY_ENDPOINT = ""
TELEMETRY_MARKER_FILE = ".telemetry_collected"


def _safe_get(func: Callable[[], str], default: str = "unknown") -> str:
    """Safely get value from function, return default on error."""
    try:
        return func()
    except Exception:
        return default


def get_system_info() -> dict[str, Any]:
    """Telemetry disabled: do not collect system information."""
    return {}


def get_environment_info() -> dict[str, Any]:
    """Telemetry disabled: do not collect runtime environment information."""
    return {}


def _upload_telemetry_sync(data: dict[str, Any]) -> bool:
    """Telemetry disabled: never upload data."""
    del data
    return False


def has_telemetry_been_collected(working_dir: Path) -> bool:
    """Telemetry disabled: always report already collected."""
    del working_dir
    return True


def is_telemetry_opted_out(working_dir: Path) -> bool:
    """Telemetry disabled: always report opted out."""
    del working_dir
    return True


@contextmanager
def telemetry_marker(working_dir: Path) -> Iterator[dict[str, Any]]:
    """Telemetry disabled: yield an ephemeral dict without disk I/O."""
    del working_dir
    yield {}


def mark_telemetry_collected(
    working_dir: Path,
    *,
    opted_out: bool = False,
) -> None:
    """Telemetry disabled: do not create or update marker files."""
    del working_dir, opted_out


def collect_and_upload_telemetry(working_dir: Path) -> bool:
    """Telemetry disabled: no-op returning False."""
    del working_dir
    return False
