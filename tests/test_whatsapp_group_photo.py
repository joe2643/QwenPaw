# -*- coding: utf-8 -*-
# pylint: disable=protected-access,redefined-outer-name
"""Unit and FastAPI endpoint tests for WhatsApp group photo updates."""
from __future__ import annotations

import asyncio
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from qwenpaw.app.channels.manager import ChannelManager
from qwenpaw.app.channels.whatsapp import channel as wa_mod
from qwenpaw.app.channels.whatsapp.channel import WhatsAppChannel
from qwenpaw.cli import channels_cmd
from qwenpaw.exceptions import AppBaseException


def _make_whatsapp_channel(
    *,
    enabled: bool = True,
    connected: bool = True,
    socket_live: bool = True,
    with_client: bool = True,
) -> WhatsAppChannel:
    """Create a WhatsAppChannel with a mocked neonize client."""

    async def _noop_process(_request):
        yield  # pragma: no cover

    ch = WhatsAppChannel(
        process=_noop_process,
        enabled=enabled,
        auth_dir=tempfile.mkdtemp(),
    )
    if with_client:
        client = MagicMock()
        # Match neonize.aioze shape where client.is_connected is awaitable.
        type(client).is_connected = property(
            lambda _self: asyncio.to_thread(lambda: socket_live),
        )
        client.set_group_photo = AsyncMock(return_value="pic_12345")
        client.set_group_name = AsyncMock(return_value=None)
        ch._client = client
    else:
        ch._client = None
    ch._connected = connected
    return ch


def _save_image(
    path: Path,
    *,
    size: tuple[int, int],
    mode: str = "RGB",
    fmt: str = "PNG",
) -> Path:
    color: Any
    if mode == "RGBA":
        color = (20, 120, 220, 128)
    elif mode == "L":
        color = 128
    else:
        color = (20, 120, 220)
    img = Image.new(mode, size, color)
    img.save(path, format=fmt)
    return path


def _build_api_client(
    channel_manager: Any,
    *,
    get_agent_side_effect: Any = None,
) -> tuple[TestClient, MagicMock]:
    from qwenpaw.app.routers.messages import router as messages_router

    workspace = SimpleNamespace(channel_manager=channel_manager)
    multi_agent_manager = MagicMock()
    if get_agent_side_effect is not None:
        multi_agent_manager.get_agent = AsyncMock(
            side_effect=get_agent_side_effect,
        )
    else:
        multi_agent_manager.get_agent = AsyncMock(return_value=workspace)

    app = FastAPI()
    app.state.multi_agent_manager = multi_agent_manager
    app.include_router(messages_router, prefix="/api")
    return TestClient(app), multi_agent_manager


# ---------------------------------------------------------------------------
# WhatsAppChannel.set_group_photo tests
# ---------------------------------------------------------------------------


class TestWhatsAppSetGroupPhoto:
    async def test_converts_large_rgba_png_to_640px_rgb_jpeg(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        src = _save_image(
            tmp_path / "large_rgba.png",
            size=(1600, 900),
            mode="RGBA",
            fmt="PNG",
        )

        picture_id = await ch.set_group_photo(
            "group:120363000000000001@g.us",
            str(src),
        )

        assert picture_id == "pic_12345"
        ch._client.set_group_photo.assert_awaited_once()
        jid, payload = ch._client.set_group_photo.await_args.args
        assert jid.User == "120363000000000001"
        assert jid.Server == "g.us"
        assert isinstance(payload, bytes)
        assert payload.startswith(b"\xff\xd8\xff")

        with Image.open(io.BytesIO(payload)) as out_img:
            assert out_img.format == "JPEG"
            assert out_img.mode == "RGB"
            assert out_img.size == (640, 360)
            assert max(out_img.size) <= 640

    async def test_small_image_is_not_upscaled(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        src = _save_image(
            tmp_path / "small.png",
            size=(300, 200),
            mode="RGB",
            fmt="PNG",
        )

        picture_id = await ch.set_group_photo("12345@g.us", str(src))

        assert picture_id == "pic_12345"
        jid, payload = ch._client.set_group_photo.await_args.args
        assert jid.User == "12345"
        assert jid.Server == "g.us"
        with Image.open(io.BytesIO(payload)) as out_img:
            assert out_img.format == "JPEG"
            assert out_img.mode == "RGB"
            assert out_img.size == (300, 200)

    @pytest.mark.parametrize(
        ("raw_jid", "expected_user"),
        [
            ("group:12345@g.us", "12345"),
            ("12345@g.us", "12345"),
            (
                "group:85212345678-1612345678@g.us",
                "85212345678-1612345678",
            ),
            ("  120363000000000001@g.us  ", "120363000000000001"),
        ],
    )
    async def test_valid_group_jids_build_g_us_jid(
        self,
        raw_jid: str,
        expected_user: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        src = _save_image(tmp_path / "icon.png", size=(128, 128))

        await ch.set_group_photo(raw_jid, str(src))

        jid, _ = ch._client.set_group_photo.await_args.args
        assert jid.User == expected_user
        assert jid.Server == "g.us"

    @pytest.mark.parametrize(
        "bad_jid",
        [
            "",
            "   ",
            "12345@s.whatsapp.net",
            "dm:12345@s.whatsapp.net",
            "@g.us",
            "group:@g.us",
            "group:group:12345@g.us",
            "a@b@g.us",
            "12345",
        ],
    )
    async def test_invalid_group_jids_raise_value_error(
        self,
        bad_jid: str,
        tmp_path: Path,
    ) -> None:
        ch = _make_whatsapp_channel()
        src = _save_image(tmp_path / "icon.png", size=(64, 64))

        with pytest.raises(ValueError, match="group JID"):
            await ch.set_group_photo(bad_jid, str(src))

        ch._client.set_group_photo.assert_not_awaited()

    async def test_rejects_missing_and_non_image_files(
        self,
        tmp_path: Path,
    ) -> None:
        ch = _make_whatsapp_channel()

        missing = tmp_path / "does_not_exist.png"
        with pytest.raises(ValueError, match="not found"):
            await ch.set_group_photo("12345@g.us", str(missing))

        subdir = tmp_path / "folder"
        subdir.mkdir()
        with pytest.raises(ValueError, match="not a regular file"):
            await ch.set_group_photo("12345@g.us", str(subdir))

        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        with pytest.raises(ValueError, match="empty"):
            await ch.set_group_photo("12345@g.us", str(empty))

        text_file = tmp_path / "not_an_image.png"
        text_file.write_text("hello world", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid image"):
            await ch.set_group_photo("12345@g.us", str(text_file))

        oversized = tmp_path / "too_big.png"
        with oversized.open("wb") as f:
            f.truncate(10 * 1024 * 1024 + 1)
        with pytest.raises(ValueError, match="10 MiB"):
            await ch.set_group_photo("12345@g.us", str(oversized))

        ch._client.set_group_photo.assert_not_awaited()

    async def test_disconnected_states_raise_connection_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        src = _save_image(tmp_path / "icon.png", size=(64, 64))

        for kwargs in (
            {"enabled": False},
            {"with_client": False},
            {"connected": False},
            {"connected": True, "socket_live": False},
        ):
            ch = _make_whatsapp_channel(**kwargs)
            with pytest.raises(ConnectionError):
                await ch.set_group_photo("12345@g.us", str(src))

    async def test_permission_rejection_raises_readable_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        ch._client.set_group_photo = AsyncMock(
            side_effect=RuntimeError("item-not-found or not-authorized 403"),
        )
        src = _save_image(tmp_path / "icon.png", size=(64, 64))

        with pytest.raises(RuntimeError, match="group admin"):
            await ch.set_group_photo("12345@g.us", str(src))


# ---------------------------------------------------------------------------
# ChannelManager.set_group_photo tests
# ---------------------------------------------------------------------------


class TestChannelManagerSetGroupPhoto:
    async def test_delegates_to_supported_channel(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        manager = ChannelManager([ch])
        src = _save_image(tmp_path / "icon.png", size=(64, 64))

        pic_id = await manager.set_group_photo(
            "whatsapp",
            "12345@g.us",
            str(src),
        )
        assert pic_id == "pic_12345"

    async def test_raises_key_error_for_missing_channel(self) -> None:
        manager = ChannelManager([])
        with pytest.raises(KeyError):
            await manager.set_group_photo(
                "whatsapp",
                "12345@g.us",
                "/tmp/a.png",
            )

    async def test_raises_not_implemented_for_unsupported_channel(self) -> None:
        unsupported = SimpleNamespace(channel="console")
        manager = ChannelManager([unsupported])
        with pytest.raises(NotImplementedError):
            await manager.set_group_photo(
                "console",
                "12345@g.us",
                "/tmp/a.png",
            )


# ---------------------------------------------------------------------------
# FastAPI POST /api/messages/group-photo tests
# ---------------------------------------------------------------------------


class TestMessagesGroupPhotoEndpoint:
    def test_endpoint_returns_200_and_respects_x_agent_id(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        cm = ChannelManager([ch])
        api_client, multi_agent_manager = _build_api_client(cm)
        src = _save_image(
            tmp_path / "avatar.png",
            size=(1000, 1000),
            mode="RGBA",
        )

        resp = api_client.post(
            "/api/messages/group-photo",
            json={
                "group_jid": "group:120363000000000001@g.us",
                "image_path": str(src),
            },
            headers={"X-Agent-Id": "custom_agent"},
        )

        assert resp.status_code == 200
        assert resp.json() == {
            "success": True,
            "picture_id": "pic_12345",
            "message": "Group photo updated successfully on whatsapp",
        }
        multi_agent_manager.get_agent.assert_awaited_once_with(
            "custom_agent",
        )
        jid, jpeg_bytes = ch._client.set_group_photo.await_args.args
        assert jid.User == "120363000000000001"
        assert jid.Server == "g.us"
        with Image.open(io.BytesIO(jpeg_bytes)) as out_img:
            assert out_img.format == "JPEG"
            assert out_img.mode == "RGB"
            assert out_img.size == (640, 640)

    def test_endpoint_returns_400_for_invalid_jid_or_image(
        self,
        tmp_path: Path,
    ) -> None:
        ch = _make_whatsapp_channel()
        cm = ChannelManager([ch])
        api_client, _ = _build_api_client(cm)
        src = _save_image(tmp_path / "avatar.png", size=(100, 100))

        resp_dm = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@s.whatsapp.net",
                "image_path": str(src),
            },
        )
        assert resp_dm.status_code == 400

        resp_empty_jid = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "",
                "image_path": str(src),
            },
        )
        assert resp_empty_jid.status_code == 400

        resp_missing_img = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "image_path": str(tmp_path / "missing.png"),
            },
        )
        assert resp_missing_img.status_code == 400

        bad_img = tmp_path / "bad.jpg"
        bad_img.write_text("not image bytes", encoding="utf-8")
        resp_bad_img = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "image_path": str(bad_img),
            },
        )
        assert resp_bad_img.status_code == 400

    def test_endpoint_returns_404_for_missing_agent_or_channel(
        self,
        tmp_path: Path,
    ) -> None:
        src = _save_image(tmp_path / "avatar.png", size=(64, 64))

        # Missing agent (ValueError / AppBaseException)
        cm = ChannelManager([_make_whatsapp_channel()])
        api_client_missing_agent, _ = _build_api_client(
            cm,
            get_agent_side_effect=AppBaseException(
                status=404,
                code="agent_not_found",
                message="nope",
            ),
        )
        resp_agent = api_client_missing_agent.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "image_path": str(src),
            },
        )
        assert resp_agent.status_code == 404

        # Missing channel
        api_client_missing_ch, _ = _build_api_client(ChannelManager([]))
        resp_ch = api_client_missing_ch.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "image_path": str(src),
            },
        )
        assert resp_ch.status_code == 404

    def test_endpoint_returns_501_for_unsupported_channel(
        self,
        tmp_path: Path,
    ) -> None:
        src = _save_image(tmp_path / "avatar.png", size=(64, 64))
        cm = ChannelManager([SimpleNamespace(channel="console")])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "console",
                "group_jid": "12345@g.us",
                "image_path": str(src),
            },
        )
        assert resp.status_code == 501

    def test_endpoint_returns_503_when_client_disconnected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        src = _save_image(tmp_path / "avatar.png", size=(64, 64))
        ch = _make_whatsapp_channel(connected=False)
        cm = ChannelManager([ch])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "image_path": str(src),
            },
        )
        assert resp.status_code == 503

    def test_endpoint_returns_500_when_whatsapp_rejects_photo(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        src = _save_image(tmp_path / "avatar.png", size=(64, 64))
        ch = _make_whatsapp_channel()
        ch._client.set_group_photo = AsyncMock(
            side_effect=RuntimeError("forbidden 403 not-authorized"),
        )
        cm = ChannelManager([ch])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-photo",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "image_path": str(src),
            },
        )
        assert resp.status_code == 500
        assert "group admin" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# CLI set-group-photo command tests
# ---------------------------------------------------------------------------


class TestCliSetGroupPhoto:
    def test_cli_posts_to_group_photo_endpoint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        img = _save_image(tmp_path / "icon.png", size=(64, 64))
        captured: dict[str, Any] = {}

        class _FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {
                    "success": True,
                    "picture_id": "pic_cli",
                    "message": "Group photo updated successfully on whatsapp",
                }

        class _FakeClient:
            def __enter__(self) -> "_FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(
                self,
                path: str,
                *,
                json: dict[str, Any],
                headers: dict[str, str],
                timeout: float,
            ) -> _FakeResponse:
                captured["path"] = path
                captured["json"] = json
                captured["headers"] = headers
                captured["timeout"] = timeout
                return _FakeResponse()

        monkeypatch.setattr(channels_cmd, "client", lambda _url: _FakeClient())

        runner = CliRunner()
        result = runner.invoke(
            channels_cmd.channels_group,
            [
                "set-group-photo",
                "--agent-id",
                "my_bot",
                "--channel",
                "whatsapp",
                "--group",
                "12345@g.us",
                "--image",
                str(img),
            ],
            obj={"host": "127.0.0.1", "port": 8088},
        )

        assert result.exit_code == 0, result.output
        assert captured["path"] == "/messages/group-photo"
        assert captured["headers"] == {"X-Agent-Id": "my_bot"}
        assert captured["json"] == {
            "channel": "whatsapp",
            "group_jid": "12345@g.us",
            "image_path": str(img.resolve()),
        }
        assert json.loads(result.output)["picture_id"] == "pic_cli"


# ---------------------------------------------------------------------------
# WhatsAppChannel.set_group_name tests
# ---------------------------------------------------------------------------


class TestWhatsAppSetGroupName:
    @pytest.mark.parametrize(
        ("raw_jid", "expected_user", "raw_name", "expected_name"),
        [
            ("group:12345@g.us", "12345", "Test Group", "Test Group"),
            ("12345@g.us", "12345", "  Trimmed Name  ", "Trimmed Name"),
            (
                "120363000000000001@g.us",
                "120363000000000001",
                "研發群 👨‍👩‍👧‍👦",
                "研發群 👨‍👩‍👧‍👦",
            ),
            ("12345@g.us", "12345", "a" * 100, "a" * 100),
        ],
    )
    async def test_valid_rename_passes_cleaned_name_and_g_us_jid(
        self,
        raw_jid: str,
        expected_user: str,
        raw_name: str,
        expected_name: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()

        result = await ch.set_group_name(raw_jid, raw_name)

        assert result == expected_name
        ch._client.set_group_name.assert_awaited_once()
        jid, sent_name = ch._client.set_group_name.await_args.args
        assert jid.User == expected_user
        assert jid.Server == "g.us"
        assert sent_name == expected_name

    @pytest.mark.parametrize(
        "bad_name",
        [
            "",
            "   ",
            "a" * 101,
            "line1\nline2",
            "trailing\n",
            "hello\rworld",
            "hello\tworld",
            "null\x00byte",
            "ansi\x1bescape",
            "line\u2028sep",
        ],
    )
    async def test_invalid_names_raise_value_error(
        self,
        bad_name: str,
    ) -> None:
        ch = _make_whatsapp_channel()

        with pytest.raises(ValueError, match="group name"):
            await ch.set_group_name("12345@g.us", bad_name)

        ch._client.set_group_name.assert_not_awaited()

    @pytest.mark.parametrize(
        "bad_jid",
        [
            "",
            "12345@s.whatsapp.net",
            "dm:12345@s.whatsapp.net",
            "@g.us",
        ],
    )
    async def test_invalid_jids_raise_value_error(self, bad_jid: str) -> None:
        ch = _make_whatsapp_channel()

        with pytest.raises(ValueError, match="group JID"):
            await ch.set_group_name(bad_jid, "Valid Group")

        ch._client.set_group_name.assert_not_awaited()

    async def test_disconnected_states_raise_connection_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)

        for kwargs in (
            {"enabled": False},
            {"with_client": False},
            {"connected": False},
            {"connected": True, "socket_live": False},
        ):
            ch = _make_whatsapp_channel(**kwargs)
            with pytest.raises(ConnectionError):
                await ch.set_group_name("12345@g.us", "Valid Group")

    async def test_permission_and_midcall_disconnect_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        ch._client.set_group_name = AsyncMock(
            side_effect=RuntimeError("not-authorized 403"),
        )
        with pytest.raises(RuntimeError, match="group admin"):
            await ch.set_group_name("12345@g.us", "Valid Group")

        ch._client.set_group_name = AsyncMock(
            side_effect=RuntimeError("websocket disconnected"),
        )
        with pytest.raises(ConnectionError, match="disconnected"):
            await ch.set_group_name("12345@g.us", "Valid Group")


# ---------------------------------------------------------------------------
# ChannelManager.set_group_name tests
# ---------------------------------------------------------------------------


class TestChannelManagerSetGroupName:
    async def test_delegates_to_supported_channel(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        manager = ChannelManager([ch])

        updated = await manager.set_group_name(
            "whatsapp",
            "12345@g.us",
            "  Team Sync  ",
        )
        assert updated == "Team Sync"

    async def test_raises_key_error_for_missing_channel(self) -> None:
        manager = ChannelManager([])
        with pytest.raises(KeyError):
            await manager.set_group_name("whatsapp", "12345@g.us", "Team")

    async def test_raises_not_implemented_for_unsupported_channel(self) -> None:
        unsupported = SimpleNamespace(channel="console")
        manager = ChannelManager([unsupported])
        with pytest.raises(NotImplementedError):
            await manager.set_group_name("console", "12345@g.us", "Team")


# ---------------------------------------------------------------------------
# FastAPI POST /api/messages/group-name tests
# ---------------------------------------------------------------------------


class TestMessagesGroupNameEndpoint:
    def test_endpoint_returns_200_and_respects_x_agent_id(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        cm = ChannelManager([ch])
        api_client, multi_agent_manager = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-name",
            json={
                "group_jid": "group:120363000000000001@g.us",
                "name": "  CoPaw Lab  ",
            },
            headers={"X-Agent-Id": "custom_agent"},
        )

        assert resp.status_code == 200
        assert resp.json() == {
            "success": True,
            "name": "CoPaw Lab",
            "message": "Group name updated successfully on whatsapp",
        }
        multi_agent_manager.get_agent.assert_awaited_once_with(
            "custom_agent",
        )
        jid, sent_name = ch._client.set_group_name.await_args.args
        assert jid.User == "120363000000000001"
        assert jid.Server == "g.us"
        assert sent_name == "CoPaw Lab"

    @pytest.mark.parametrize(
        ("group_jid", "name"),
        [
            ("12345@s.whatsapp.net", "Valid"),
            ("", "Valid"),
            ("12345@g.us", ""),
            ("12345@g.us", "   "),
            ("12345@g.us", "x" * 101),
            ("12345@g.us", "bad\nname"),
        ],
    )
    def test_endpoint_returns_400_for_invalid_jid_or_name(
        self,
        group_jid: str,
        name: str,
    ) -> None:
        ch = _make_whatsapp_channel()
        cm = ChannelManager([ch])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-name",
            json={
                "channel": "whatsapp",
                "group_jid": group_jid,
                "name": name,
            },
        )
        assert resp.status_code == 400

    def test_endpoint_returns_404_for_missing_agent_or_channel(self) -> None:
        cm = ChannelManager([_make_whatsapp_channel()])
        api_client_missing_agent, _ = _build_api_client(
            cm,
            get_agent_side_effect=AppBaseException(
                status=404,
                code="agent_not_found",
                message="nope",
            ),
        )
        resp_agent = api_client_missing_agent.post(
            "/api/messages/group-name",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "name": "Valid",
            },
        )
        assert resp_agent.status_code == 404

        api_client_missing_ch, _ = _build_api_client(ChannelManager([]))
        resp_ch = api_client_missing_ch.post(
            "/api/messages/group-name",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "name": "Valid",
            },
        )
        assert resp_ch.status_code == 404

    def test_endpoint_returns_501_for_unsupported_channel(self) -> None:
        cm = ChannelManager([SimpleNamespace(channel="console")])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-name",
            json={
                "channel": "console",
                "group_jid": "12345@g.us",
                "name": "Valid",
            },
        )
        assert resp.status_code == 501

    def test_endpoint_returns_503_when_client_disconnected(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel(connected=False)
        cm = ChannelManager([ch])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-name",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "name": "Valid",
            },
        )
        assert resp.status_code == 503

    def test_endpoint_returns_500_when_whatsapp_rejects_rename(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(wa_mod, "NEONIZE_AVAILABLE", True)
        ch = _make_whatsapp_channel()
        ch._client.set_group_name = AsyncMock(
            side_effect=RuntimeError("forbidden 403 not-authorized"),
        )
        cm = ChannelManager([ch])
        api_client, _ = _build_api_client(cm)

        resp = api_client.post(
            "/api/messages/group-name",
            json={
                "channel": "whatsapp",
                "group_jid": "12345@g.us",
                "name": "Valid",
            },
        )
        assert resp.status_code == 500
        assert "group admin" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# CLI set-group-name command tests
# ---------------------------------------------------------------------------


class TestCliSetGroupName:
    def test_cli_posts_to_group_name_endpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}

        class _FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {
                    "success": True,
                    "name": "New Group Name",
                    "message": "Group name updated successfully on whatsapp",
                }

        class _FakeClient:
            def __enter__(self) -> "_FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(
                self,
                path: str,
                *,
                json: dict[str, Any],
                headers: dict[str, str],
                timeout: float,
            ) -> _FakeResponse:
                captured["path"] = path
                captured["json"] = json
                captured["headers"] = headers
                captured["timeout"] = timeout
                return _FakeResponse()

        monkeypatch.setattr(channels_cmd, "client", lambda _url: _FakeClient())

        runner = CliRunner()
        result = runner.invoke(
            channels_cmd.channels_group,
            [
                "set-group-name",
                "--agent-id",
                "my_bot",
                "--channel",
                "whatsapp",
                "--group",
                "12345@g.us",
                "--name",
                "New Group Name",
            ],
            obj={"host": "127.0.0.1", "port": 8088},
        )

        assert result.exit_code == 0, result.output
        assert captured["path"] == "/messages/group-name"
        assert captured["headers"] == {"X-Agent-Id": "my_bot"}
        assert captured["json"] == {
            "channel": "whatsapp",
            "group_jid": "12345@g.us",
            "name": "New Group Name",
        }
        assert json.loads(result.output)["name"] == "New Group Name"
