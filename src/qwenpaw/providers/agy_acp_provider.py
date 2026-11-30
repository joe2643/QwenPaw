# -*- coding: utf-8 -*-
"""Antigravity CLI (``agy acp``) model provider.

Self-contained :class:`OpenAIProvider` subclass exposing Google Antigravity
CLI models over the Agent Client Protocol (ACP) stdio server.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, List

from acp import PROTOCOL_VERSION, RequestError, spawn_agent_process
from acp.schema import ClientCapabilities, Implementation
from agentscope.model import ChatModelBase
from openai import AsyncOpenAI

from ..agents.acp.node_runtime import build_acp_process_env
from ..agents.acp.service import _kill_process_tree
from .agy_acp_model import (
    _DEFAULT_STDIO_LIMIT_BYTES,
    AgyAcpChatModel,
    AgyAcpConnectionError,
    AgyAcpError,
    AgyAcpTimeoutError,
    resolve_agy_binary,
)
from .openai_provider import OpenAIProvider
from .provider import ModelConnectionResult, ModelInfo

if TYPE_CHECKING:
    from .multimodal_prober import ProbeResult

logger = logging.getLogger(__name__)


def _agy_model(
    model_id: str,
    name: str,
    *,
    max_input_length: int = 200_000,
    max_output_length: int = 65_536,
) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        name=name,
        supports_image=True,
        supports_multimodal=True,
        supports_video=False,
        supports_tool_calling=True,
        probe_source="catalog",
        max_input_length=max_input_length,
        max_output_length=max_output_length,
        max_output_length_source="catalog",
    )


AGY_ACP_MODELS: List[ModelInfo] = [
    _agy_model(
        "gemini-4-carbon-medium",
        "Gemini 4 Carbon (Medium)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-carbon-high",
        "Gemini 4 Carbon (High)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-carbon-low",
        "Gemini 4 Carbon (Low)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-argon-medium",
        "Gemini 4 Argon (Medium)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-argon-high",
        "Gemini 4 Argon (High)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-argon-low",
        "Gemini 4 Argon (Low)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-hydrogen-high",
        "Gemini 4 Hydrogen (High)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-hydrogen-xhigh",
        "Gemini 4 Hydrogen (XHigh)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-hydrogen-medium",
        "Gemini 4 Hydrogen (Medium)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-4-hydrogen-low",
        "Gemini 4 Hydrogen (Low)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-pro-orchestrator",
        "Orchestrator (Carbon)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-pro-orchestrator-argon",
        "Orchestrator (Argon)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-3.8-flash-high",
        "Gemini 3.8 Flash (High)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-3.8-flash-medium",
        "Gemini 3.8 Flash (Medium)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "gemini-3.8-flash-low",
        "Gemini 3.8 Flash (Low)",
        max_input_length=1_000_000,
    ),
    _agy_model(
        "claude-opus-5-5-medium",
        "Claude Opus 5.5 (Medium)",
        max_input_length=200_000,
    ),
    _agy_model(
        "claude-opus-5-5-high",
        "Claude Opus 5.5 (High)",
        max_input_length=200_000,
    ),
    _agy_model(
        "claude-opus-5-5-low",
        "Claude Opus 5.5 (Low)",
        max_input_length=200_000,
    ),
    _agy_model(
        "claude-sonnet-5-5-medium",
        "Claude Sonnet 5.5 (Medium)",
        max_input_length=200_000,
    ),
    _agy_model(
        "claude-sonnet-5-5-high",
        "Claude Sonnet 5.5 (High)",
        max_input_length=200_000,
    ),
    _agy_model(
        "claude-sonnet-5-5-low",
        "Claude Sonnet 5.5 (Low)",
        max_input_length=200_000,
    ),
    _agy_model(
        "gpt-oss-120b-medium",
        "GPT-OSS 120B (Medium)",
        max_input_length=128_000,
    ),
]


@dataclass
class AgyAcpProbeStatus:
    """Diagnostic status returned by :func:`probe_agy_acp`."""

    cli_available: bool = False
    binary_path: str | None = None
    version: str | None = None
    ready: bool = False
    tier: str | None = None
    models: list[ModelInfo] = field(default_factory=list)
    error: str | None = None


class _NoopProbeClient:
    def on_connect(self, conn: Any) -> None:
        del conn

    async def session_update(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def ext_notification(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def ext_method(self, method: str, _params: dict[str, Any]) -> Any:
        raise RequestError(
            code=-32601,
            message=f"Unsupported ACP extension method: {method}",
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        async def unsupported(*_args: Any, **_kwargs: Any) -> Any:
            raise RequestError.method_not_found(name)

        return unsupported


async def probe_agy_acp(
    *,
    model_id: str | None = None,
    timeout: float = 10.0,
) -> AgyAcpProbeStatus:
    """Verify ``agy`` CLI presence and run an ACP handshake probe."""
    agy_bin = resolve_agy_binary()
    if not agy_bin:
        return AgyAcpProbeStatus(
            cli_available=False,
            ready=False,
            error="Antigravity CLI ('agy') not found on PATH.",
        )

    status = AgyAcpProbeStatus(cli_available=True, binary_path=agy_bin)
    exit_stack = AsyncExitStack()
    process: Any = None
    cwd = os.getcwd()

    async def _handshake() -> None:
        nonlocal process
        process_env = build_acp_process_env(dict(os.environ))
        conn, process = await exit_stack.enter_async_context(
            spawn_agent_process(
                _NoopProbeClient(),
                agy_bin,
                "acp",
                cwd=cwd,
                env=process_env,
                transport_kwargs={
                    "limit": _DEFAULT_STDIO_LIMIT_BYTES,
                    "stderr": asyncio.subprocess.DEVNULL,
                },
            ),
        )
        init = await conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(
                name="qwenpaw-agy-probe",
                version="0.1.0",
            ),
        )
        agent_info = getattr(init, "agent_info", None)
        if agent_info is not None and getattr(agent_info, "version", None):
            status.version = str(agent_info.version)

        sess = await conn.new_session(cwd=cwd)
        meta = getattr(sess, "field_meta", None) or {}
        if isinstance(meta, dict):
            agy_meta = meta.get("antigravity") or {}
            tier_meta = (
                agy_meta.get("tier") if isinstance(agy_meta, dict) else None
            )
            if isinstance(tier_meta, dict) and tier_meta.get("name"):
                status.tier = str(tier_meta["name"])

        models_state = getattr(sess, "models", None)
        avail = getattr(models_state, "available_models", None) or []
        discovered: list[ModelInfo] = []
        for item in avail:
            mid = str(getattr(item, "model_id", "") or "").strip()
            if not mid:
                continue
            mname = str(getattr(item, "name", "") or mid).strip()
            ctx_len = 1_000_000 if mid.startswith("gemini-") else 200_000
            discovered.append(
                _agy_model(mid, mname, max_input_length=ctx_len),
            )
        status.models = discovered

        if model_id and hasattr(conn, "set_session_model"):
            await conn.set_session_model(
                session_id=sess.session_id,
                model_id=model_id,
            )

        if hasattr(conn, "close_session"):
            try:
                await conn.close_session(session_id=sess.session_id)
                await asyncio.sleep(0.02)
            except Exception:  # noqa: BLE001
                pass
        status.ready = True

    try:
        await asyncio.wait_for(_handshake(), timeout=max(timeout, 3.0))
    except asyncio.TimeoutError:
        status.ready = False
        status.error = f"agy acp handshake timed out after {timeout:.0f}s"
    except Exception as exc:  # noqa: BLE001
        status.ready = False
        status.error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            await exit_stack.aclose()
        except Exception:  # noqa: BLE001
            pass
        if (
            process is not None
            and getattr(process, "returncode", None) is None
            and getattr(process, "pid", None)
        ):
            _kill_process_tree(process.pid)

    return status


class AgyAcpProvider(OpenAIProvider):
    """Built-in provider routing requests through ``agy acp``."""

    def _probe_client(self, model_id: str, timeout: float) -> AsyncOpenAI:
        _ = timeout
        model = AgyAcpChatModel(
            model_name=model_id,
            stream=False,
            stream_tool_parsing=False,
            client_kwargs={},
            generate_kwargs={},
        )
        return model.client

    async def check_connection(self, timeout: float = 10) -> tuple[bool, str]:
        probe = await probe_agy_acp(timeout=timeout)
        if probe.ready:
            return True, ""
        return False, probe.error or "agy acp connection check failed"

    async def fetch_models(self, timeout: float = 10) -> List[ModelInfo]:
        probe = await probe_agy_acp(timeout=timeout)
        if not probe.ready:
            raise AgyAcpError(
                probe.error or "agy acp model discovery handshake failed",
            )
        if probe.models:
            return probe.models
        return [m.model_copy(deep=True) for m in AGY_ACP_MODELS]

    async def check_model_connection(
        self,
        model_id: str,
        timeout: float = 10,
    ) -> ModelConnectionResult:
        target = (model_id or "").strip()
        if not target:
            return ModelConnectionResult(
                success=False,
                message="Empty model ID",
            )
        probe = await probe_agy_acp(model_id=target, timeout=timeout)
        if probe.ready:
            return ModelConnectionResult(
                success=True,
                verification="provider_only",
            )
        return ModelConnectionResult(
            success=False,
            message=probe.error or f"Model {target!r} rejected by agy acp",
        )

    async def probe_model_multimodal(
        self,
        model_id: str,
        timeout: float = 10,
        image_only: bool = False,
    ) -> "ProbeResult":
        _ = (model_id, timeout, image_only)
        from .multimodal_prober import ProbeResult

        return ProbeResult(
            supports_image=True,
            supports_video=False,
            image_message="ACP prompt_capabilities.image=True",
            video_message="Not advertised by ACP",
        )

    def get_chat_model_instance(self, model_id: str) -> ChatModelBase:
        return AgyAcpChatModel(
            model_name=model_id,
            stream=True,
            stream_tool_parsing=False,
            client_kwargs={},
            generate_kwargs=self.get_effective_generate_kwargs(model_id),
        )
