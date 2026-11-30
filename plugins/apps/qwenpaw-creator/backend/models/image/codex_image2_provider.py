# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Local Codex CLI Image 2 provider.

This backend reuses the user's local Codex/ChatGPT OAuth session by invoking
the GPT Image 2 skill script. It is intentionally a local bridge, not an
OpenAI API client.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import shutil

import httpx

from models.image.base import (
    BaseImageModel,
    _configured_int,
    _configured_value,
    _validated_mode,
    persist_image_bytes,
)
from models.concurrency import model_slot
from models.media_transport import read_reference_media
from services.runtime_files.atomic_store import atomic_replace_bytes
from utils.exceptions import ModelError
from utils.logger import setup_logger
from utils.paths import unique_task_work_path


logger = setup_logger("model.image.codex_image2")

CODEX_IMAGE2_PROTOCOL = "Codex Image 2.0 (OAuth)"
DEFAULT_MODEL_NAME = "gpt-image-2"
DEFAULT_SCRIPT_PATH = (
    Path.home() / ".agents" / "skills" / "gpt-image-2" / "scripts" / "gen.sh"
)
DEFAULT_TIMEOUT_SECONDS = 300
CODEX_IMAGE2_CODEX_BIN_ENV = "CODEX_IMAGE2_CODEX_BIN"
_SAFE_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_SAFE_SUFFIX = re.compile(r"^\.[A-Za-z0-9]{1,10}$")


def is_codex_image2_protocol(protocol: str) -> bool:
    folded = str(protocol or "").casefold()
    return "codex" in folded and "image" in folded and "oauth" in folded


def _configured_script_path() -> str:
    return _configured_value(
        ("script_path", "script"),
        "CODEX_IMAGE2_SCRIPT",
        os.environ.get("CODEX_IMAGE2_SCRIPT", str(DEFAULT_SCRIPT_PATH)),
    )


def _candidate_codex_bin_dirs() -> list[Path]:
    candidates: list[Path] = []
    for value in (
        os.environ.get("NPM_CONFIG_PREFIX"),
        os.environ.get("npm_config_prefix"),
    ):
        if value:
            candidates.append(Path(value).expanduser() / "bin")
    home = Path.home()
    candidates.extend(
        [
            home / ".npm-global" / "bin",
            home / ".local" / "bin",
            home / ".npm" / "bin",
        ],
    )
    return candidates


def _resolve_codex_cli_path() -> Path | None:
    configured = os.environ.get(CODEX_IMAGE2_CODEX_BIN_ENV, "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        return candidate if candidate.is_file() else None
    found = shutil.which("codex")
    if found:
        return Path(found)
    for directory in _candidate_codex_bin_dirs():
        candidate = directory / "codex"
        if candidate.is_file():
            return candidate
    return None


def _subprocess_env_with_codex_path() -> dict[str, str]:
    env = os.environ.copy()
    path_parts: list[str] = []
    codex_path = _resolve_codex_cli_path()
    if codex_path is not None:
        path_parts.append(str(codex_path.parent))
    path_parts.extend(
        str(directory)
        for directory in _candidate_codex_bin_dirs()
        if directory.is_dir()
    )
    existing = env.get("PATH", "")
    if existing:
        path_parts.append(existing)
    env["PATH"] = os.pathsep.join(dict.fromkeys(path_parts))
    return env


def probe_codex_image2_environment(
    *,
    script_path: str | None = None,
) -> tuple[bool, str]:
    script = Path(script_path or _configured_script_path()).expanduser()
    missing: list[str] = []
    if not script.is_file():
        missing.append(f"gen.sh not found: {script}")
    codex_path = _resolve_codex_cli_path()
    if codex_path is None:
        missing.append("codex CLI not found")
    if shutil.which("python3") is None:
        missing.append("python3 not found")
    if missing:
        return False, "; ".join(missing)
    return True, f"Codex CLI bridge ready ({script}; codex={codex_path})"


def _aspect_prompt(prompt: str, aspect_ratio: str) -> str:
    text = str(prompt or "").strip()
    ratio = str(aspect_ratio or "").strip()
    if not ratio or ratio.casefold() == "auto":
        return text
    return f"{text}\n\nAspect ratio: {ratio}."


def _suffix_for_reference(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix in _SAFE_IMAGE_SUFFIXES:
        return suffix
    if _SAFE_SUFFIX.fullmatch(suffix):
        return suffix
    return ".png"


def _codex_failure_message(returncode: int, stderr: str) -> str:
    details = (stderr or "").strip()
    tail = "\n".join(details.splitlines()[-12:])
    if returncode == 3:
        prefix = "Codex Image 2 prerequisites are missing"
    elif returncode == 4:
        prefix = "Codex Image 2 reference image was not found"
    elif returncode == 5:
        prefix = "Codex exec failed; check local Codex login and Image 2 entitlement"
    elif returncode == 6:
        prefix = "Codex exec produced no persisted session rollout"
    elif returncode == 7:
        prefix = "Codex imagegen produced no image payload"
    else:
        prefix = f"Codex Image 2 script failed with exit {returncode}"
    return f"{prefix}: {tail}" if tail else prefix


class CodexImage2Model(BaseImageModel):
    """Generate images through local Codex CLI OAuth state."""

    backend_name = "codex-image2"
    supported_modes = frozenset({"generate", "edit"})

    def __init__(
        self,
        model_name: str,
        script_path: str,
        timeout: int,
        concurrency: int = 1,
    ) -> None:
        super().__init__(
            model_name=model_name,
            api_key="codex-oauth",
            timeout=timeout,
            concurrency=concurrency,
        )
        self.base_url = "codex-cli://oauth"
        self.script_path = Path(script_path).expanduser()

    @classmethod
    def from_config(cls) -> "CodexImage2Model":
        timeout = _configured_int(
            "timeout",
            "CODEX_IMAGE2_TIMEOUT",
            int(
                os.environ.get(
                    "CODEX_IMAGE2_TIMEOUT",
                    DEFAULT_TIMEOUT_SECONDS,
                ),
            ),
        )
        return cls(
            model_name=_configured_value(
                "model",
                "CODEX_IMAGE2_MODEL_NAME",
                os.environ.get(
                    "CODEX_IMAGE2_MODEL_NAME",
                    os.environ.get("IMAGE_MODEL_NAME", DEFAULT_MODEL_NAME),
                ),
            ),
            script_path=_configured_script_path(),
            timeout=timeout,
            concurrency=_configured_int(
                "concurrency",
                "CODEX_IMAGE2_CONCURRENCY",
                int(os.environ.get("CODEX_IMAGE2_CONCURRENCY", "1") or 1),
            ),
        )

    @property
    def generation_url(self) -> str:
        return "codex-cli://oauth/image_generation"

    async def generate(
        self,
        prompt: str,
        aspect_ratio: str = "16:9",
        reference_image_urls: list[str] | None = None,
        mode: str = "generate",
        source_lang: str = "",
        target_lang: str = "",
    ) -> str:
        del source_lang, target_lang
        clean_reference_urls = [
            url.strip()
            for url in (reference_image_urls or [])
            if url and url.strip()
        ]
        active_mode = _validated_mode(
            mode,
            reference_count=len(clean_reference_urls),
            supported_modes=self.supported_modes,
            backend_name=self.backend_name,
            model_name=self.model_name,
        )
        logger.info(
            "Generating image through Codex CLI | model=%s mode=%s references=%d",
            self.model_name,
            active_mode,
            len(clean_reference_urls),
        )
        async with model_slot("image"):
            return await self._run_script(
                prompt=_aspect_prompt(prompt, aspect_ratio),
                reference_image_urls=clean_reference_urls,
            )

    async def _run_script(
        self,
        *,
        prompt: str,
        reference_image_urls: list[str],
    ) -> str:
        if not self.script_path.is_file():
            raise ModelError(
                f"Codex Image 2 script not found: {self.script_path}",
                model_name=self.model_name,
            )
        bash = shutil.which("bash") or "bash"
        output_path = unique_task_work_path(
            "images",
            ".png",
            prefix="codex_image2_raw_",
        )
        reference_paths: list[Path] = []
        try:
            reference_paths = await self._materialize_references(
                reference_image_urls,
            )
            args = [
                bash,
                str(self.script_path),
                "--prompt",
                prompt,
                "--out",
                str(output_path),
                "--timeout-sec",
                str(max(1, int(self.timeout))),
            ]
            for reference in reference_paths:
                args.extend(["--ref", str(reference)])
            process = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=_subprocess_env_with_codex_path(),
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=max(1, int(self.timeout)) + 30,
                )
            except asyncio.TimeoutError as exc:
                process.kill()
                await process.communicate()
                raise ModelError(
                    f"Codex Image 2 timed out after {self.timeout}s",
                    model_name=self.model_name,
                ) from exc
            if process.returncode != 0:
                raise ModelError(
                    _codex_failure_message(
                        int(process.returncode or 1),
                        stderr.decode("utf-8", errors="replace"),
                    ),
                    model_name=self.model_name,
                )
            if not output_path.is_file():
                detail = stdout.decode("utf-8", errors="replace").strip()
                raise ModelError(
                    "Codex Image 2 script did not create the expected output"
                    + (f": {detail}" if detail else ""),
                    model_name=self.model_name,
                )
            image_bytes = await asyncio.to_thread(output_path.read_bytes)
            return await asyncio.to_thread(
                persist_image_bytes,
                image_bytes,
                self.model_name,
                "codex-image2",
            )
        finally:
            output_path.unlink(missing_ok=True)
            for reference in reference_paths:
                reference.unlink(missing_ok=True)

    async def _materialize_references(
        self,
        reference_image_urls: list[str],
    ) -> list[Path]:
        paths: list[Path] = []
        for index, url in enumerate(reference_image_urls, start=1):
            content, filename = await read_reference_media(url)
            target = unique_task_work_path(
                "images",
                _suffix_for_reference(filename),
                prefix=f"codex_ref_{index}_",
            )
            await asyncio.to_thread(atomic_replace_bytes, target, content)
            paths.append(target)
        return paths

    async def _request(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        aspect_ratio: str,
        clean_reference_urls: list[str],
        mode: str = "generate",
    ) -> httpx.Response:
        del client, prompt, aspect_ratio, clean_reference_urls, mode
        raise NotImplementedError(
            "CodexImage2Model does not use HTTP requests",
        )

    async def _decode(self, data: dict | list) -> str:
        del data
        raise NotImplementedError("CodexImage2Model decodes files from gen.sh")


__all__ = [
    "CODEX_IMAGE2_PROTOCOL",
    "CodexImage2Model",
    "is_codex_image2_protocol",
    "probe_codex_image2_environment",
]
