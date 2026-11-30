# -*- coding: utf-8 -*-
"""Daily runtime telemetry (disabled in this fork)."""
from __future__ import annotations

from pathlib import Path

from ..constant import WORKING_DIR


class DailyTelemetry:
    """No-op stub preserving the DailyTelemetry interface."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._thread = None

    def start(self) -> None:
        """Telemetry disabled: do not start any background thread."""

    async def close(self) -> None:
        """Telemetry disabled: nothing to shut down."""

    async def record(self, day: str | None = None) -> bool:
        """Telemetry disabled: never record or upload activity."""
        del day
        return False


def start_daily_telemetry() -> DailyTelemetry:
    """Telemetry disabled: return a no-op instance without a thread."""
    return DailyTelemetry(WORKING_DIR)


async def record_agent_activity() -> None:
    """Telemetry disabled: no-op."""
