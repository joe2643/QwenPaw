# -*- coding: utf-8 -*-
"""MCP server that hands a third-party backend QwenPaw's own tools.

The backend starts this as a stdio MCP server, one per session.  It owns
nothing: the tool list and every call are forwarded to the QwenPaw server
(``qwenpaw.harnesses.host_tools``), which knows the session by the token in
``QWENPAW_HOST_TOOLS_TOKEN``.

Run it by path with ``python -I``: it must not import ``qwenpaw`` (that
costs seconds and a few hundred megabytes per session), and isolated mode
keeps the modules next to this file from shadowing what it does import.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

URL_ENV = "QWENPAW_HOST_TOOLS_URL"
TOKEN_ENV = "QWENPAW_HOST_TOOLS_TOKEN"
SERVER_NAME_ENV = "QWENPAW_HOST_TOOLS_SERVER_NAME"
TOKEN_HEADER = "X-QwenPaw-Host-Tools-Token"
# Talking to another agent can take as long as that agent's turn; the
# QwenPaw side applies each tool's own time limit.
_CALL_TIMEOUT = httpx.Timeout(None, connect=10.0)
_LIST_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


def build_server(
    url: str,
    token: str,
    server_name: str = "qwenpaw",
) -> Server:
    """An MCP server whose tools live at ``url``."""
    server: Server = Server(server_name or "qwenpaw")
    headers = {TOKEN_HEADER: token}

    def client(timeout: httpx.Timeout) -> httpx.AsyncClient:
        # The QwenPaw server is on this machine: no proxy from the
        # environment applies.
        return httpx.AsyncClient(
            headers=headers,
            timeout=timeout,
            trust_env=False,
        )

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        async with client(_LIST_TIMEOUT) as http:
            response = await http.get(url)
            response.raise_for_status()
        return [
            types.Tool(
                name=item["name"],
                description=item.get("description") or "",
                inputSchema=item.get("inputSchema")
                or {"type": "object", "properties": {}},
            )
            for item in response.json().get("tools") or []
        ]

    @server.call_tool()
    async def call_tool(
        name: str,
        arguments: dict[str, Any] | None,
    ) -> list[types.TextContent]:
        async with client(_CALL_TIMEOUT) as http:
            response = await http.post(
                f"{url}/call",
                json={"name": name, "arguments": arguments or {}},
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"QwenPaw refused the call ({response.status_code}): "
                f"{response.text[:500]}",
            )
        result = response.json()
        text = str(result.get("text") or "")
        if result.get("is_error"):
            # Raising marks the result as an error for the model.
            raise RuntimeError(text or "The tool failed.")
        return [types.TextContent(type="text", text=text)]

    return server


async def main() -> None:
    """Serve the tools over stdio until the backend closes the pipe."""
    server = build_server(
        os.environ[URL_ENV],
        os.environ[TOKEN_ENV],
        os.environ.get(SERVER_NAME_ENV) or "qwenpaw",
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
