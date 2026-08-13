# -*- coding: utf-8 -*-
"""Rejecting an invalid running-config must be a 400, not a 500.

``put_agents_running_config`` reads a raw JSON body and validates it by
hand, so — unlike a typed FastAPI body parameter — a pydantic
``ValidationError`` escaped the handler and surfaced as
``500 Internal Server Error``.  Observed 2026-08-13: setting
``loop.iteration.max_iterations`` to 999 (the model caps at 500) made the
whole Agent config page unsaveable, with no indication of which field or
limit was at fault.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError

from qwenpaw.app.routers.workspace import (
    _format_validation_errors,
    put_agents_running_config,
)


class _Model(BaseModel):
    capped: int = Field(default=1, ge=1, le=500)
    name: str = Field(default="", max_length=3)


def _error_from(**kwargs) -> ValidationError:
    try:
        _Model(**kwargs)
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


class TestFormatValidationErrors:
    def test_names_the_field_the_reason_and_the_bad_value(self):
        msg = _format_validation_errors(_error_from(capped=999))

        assert "capped" in msg
        assert "less than or equal to 500" in msg
        assert "999" in msg

    def test_is_a_single_line(self):
        """It lands in a toast — ``str(exc)`` would paste a multi-line
        block plus a docs URL."""
        msg = _format_validation_errors(_error_from(capped=999))

        assert "\n" not in msg
        assert "https://" not in msg

    def test_joins_multiple_errors(self):
        msg = _format_validation_errors(_error_from(capped=0, name="toolong"))

        assert "capped" in msg
        assert "name" in msg
        assert ";" in msg


class TestPutRunningConfigRejection:
    @staticmethod
    def _request(body: dict):
        request = MagicMock()
        request.json = AsyncMock(return_value=body)
        return request

    @staticmethod
    def _patches(agent_config):
        return (
            patch(
                "qwenpaw.app.routers.workspace.get_agent_for_request",
                new=AsyncMock(return_value=MagicMock(agent_id="default")),
            ),
            patch(
                "qwenpaw.app.routers.workspace.load_agent_config",
                return_value=agent_config,
            ),
            patch("qwenpaw.app.routers.workspace.save_agent_config"),
            patch("qwenpaw.app.routers.workspace.schedule_agent_reload"),
        )

    @pytest.mark.asyncio
    async def test_out_of_range_value_is_a_400_naming_the_field(self):
        agent_config = MagicMock()
        agent_config.running = None
        agent_config.approval_level = None
        p1, p2, p3, p4 = self._patches(agent_config)

        with p1, p2, p3, p4:
            with pytest.raises(HTTPException) as excinfo:
                await put_agents_running_config(
                    self._request(
                        {"loop": {"iteration": {"max_iterations": 999}}},
                    ),
                )

        assert excinfo.value.status_code == 400
        detail = str(excinfo.value.detail)
        assert "max_iterations" in detail
        assert "500" in detail
        assert "999" in detail

    @pytest.mark.asyncio
    async def test_invalid_body_never_reaches_save(self):
        """A rejected payload must not be persisted — otherwise the next
        process start would load a config its own model rejects."""
        agent_config = MagicMock()
        agent_config.running = None
        agent_config.approval_level = None
        p1, p2, p3, p4 = self._patches(agent_config)

        with p1, p2, p3 as save_mock, p4:
            with pytest.raises(HTTPException):
                await put_agents_running_config(
                    self._request(
                        {"loop": {"iteration": {"max_iterations": 999}}},
                    ),
                )

        save_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_valid_value_still_saves(self):
        agent_config = MagicMock()
        agent_config.running = None
        agent_config.approval_level = None
        p1, p2, p3, p4 = self._patches(agent_config)

        with p1, p2, p3 as save_mock, p4:
            result = await put_agents_running_config(
                self._request(
                    {"loop": {"iteration": {"max_iterations": 200}}},
                ),
            )

        assert result.loop.iteration.max_iterations == 200
        save_mock.assert_called_once()
