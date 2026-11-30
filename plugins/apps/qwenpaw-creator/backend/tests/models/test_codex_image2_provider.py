# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Codex OAuth-backed GPT Image 2 provider.

All generation tests use a fake gen.sh script; no real Codex/OpenAI call is
made here.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from models import config as model_config
from models import image as image_models
from utils.exceptions import ModelError
from utils.paths import media_path_from_url, media_task_scope


pytestmark = pytest.mark.unit


def _fake_gen_script(path: Path, *, require_codex_cli: bool = False) -> Path:
    codex_check = ""
    if require_codex_cli:
        codex_check = """
command -v codex >/dev/null 2>&1 || {
  echo "codex CLI not found" >&2
  exit 3
}
"""
    path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{codex_check}
python3 - "$CODEX_IMAGE2_FAKE_LOG" "$@" <<'PY'
import json
import pathlib
import sys

log_path = pathlib.Path(sys.argv[1])
argv = sys.argv[2:]
out = argv[argv.index("--out") + 1]
prompt = argv[argv.index("--prompt") + 1]
refs = [argv[index + 1] for index, value in enumerate(argv) if value == "--ref"]
pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out).write_bytes(b"\\x89PNG\\r\\n\\x1a\\n" + b"x" * 20000)
log_path.write_text(json.dumps({{
    "argv": argv,
    "prompt": prompt,
    "refs": refs,
    "refsExist": [pathlib.Path(item).is_file() for item in refs],
}}), encoding="utf-8")
print(out)
PY
""",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_codex_image2_env_selects_provider(monkeypatch) -> None:
    monkeypatch.setenv("IMAGE_MODEL", "CODEX_IMAGE2")
    token = model_config.set_request_tool_configs({})
    try:
        assert image_models.get_image_backend() == "CODEX_IMAGE2"
        provider = image_models.get_image_model()
        assert provider.backend_name == "codex-image2"
        assert provider.model_name == "gpt-image-2"
    finally:
        model_config.reset_request_tool_configs(token)


def test_codex_image2_protocol_selects_provider(monkeypatch) -> None:
    monkeypatch.delenv("IMAGE_MODEL", raising=False)
    token = model_config.set_request_tool_configs(
        {
            model_config.CREATOR_IMAGE_CONFIG_TOOL: {
                "protocol": "Codex Image 2.0 (OAuth)",
                "model": "gpt-image-2",
            },
        },
    )
    try:
        assert image_models.get_image_backend() == "CODEX_IMAGE2"
    finally:
        model_config.reset_request_tool_configs(token)


def test_codex_image2_provider_runs_script_and_persists_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.image.codex_image2_provider import CodexImage2Model

    data_root = tmp_path / "creator-data"
    data_root.mkdir()
    monkeypatch.setenv("CREATOR_DATA_ROOT", str(data_root))
    log_path = tmp_path / "fake-gen.json"
    monkeypatch.setenv("CODEX_IMAGE2_FAKE_LOG", str(log_path))
    script_path = _fake_gen_script(tmp_path / "gen.sh")
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"\x89PNG\r\n\x1a\n" + b"r" * 32)

    provider = CodexImage2Model(
        model_name="gpt-image-2",
        script_path=str(script_path),
        timeout=30,
        concurrency=1,
    )

    with media_task_scope("task-codex-image2"):
        result = asyncio.run(
            provider.generate(
                "draw a clean product badge",
                aspect_ratio="9:16",
                reference_image_urls=[reference.as_uri()],
            ),
        )

    generated = media_path_from_url(result)
    assert generated.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert generated.stat().st_size > 10000
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["prompt"].startswith("draw a clean product badge")
    assert "Aspect ratio: 9:16" in payload["prompt"]
    assert payload["refsExist"] == [True]
    assert "--timeout-sec" in payload["argv"]


def test_codex_image2_probe_finds_user_local_codex_when_path_omits_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.image.codex_image2_provider import (
        probe_codex_image2_environment,
    )

    script_path = _fake_gen_script(tmp_path / "gen.sh")
    codex_bin = tmp_path / ".npm-global" / "bin" / "codex"
    codex_bin.parent.mkdir(parents=True)
    codex_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    codex_bin.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    ok, detail = probe_codex_image2_environment(script_path=str(script_path))

    assert ok is True
    assert str(codex_bin) in detail


def test_codex_image2_provider_adds_user_local_codex_to_script_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.image.codex_image2_provider import CodexImage2Model

    data_root = tmp_path / "creator-data"
    data_root.mkdir()
    monkeypatch.setenv("CREATOR_DATA_ROOT", str(data_root))
    log_path = tmp_path / "fake-gen.json"
    monkeypatch.setenv("CODEX_IMAGE2_FAKE_LOG", str(log_path))
    script_path = _fake_gen_script(
        tmp_path / "gen.sh",
        require_codex_cli=True,
    )
    codex_bin = tmp_path / ".npm-global" / "bin" / "codex"
    codex_bin.parent.mkdir(parents=True)
    codex_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    codex_bin.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    provider = CodexImage2Model(
        model_name="gpt-image-2",
        script_path=str(script_path),
        timeout=30,
        concurrency=1,
    )

    with media_task_scope("task-codex-image2-local-cli"):
        result = asyncio.run(provider.generate("draw a clean product badge"))

    generated = media_path_from_url(result)
    assert generated.stat().st_size > 10000
    assert json.loads(log_path.read_text(encoding="utf-8"))[
        "prompt"
    ].startswith(
        "draw a clean product badge",
    )


def test_codex_image2_provider_rejects_translate_mode(tmp_path: Path) -> None:
    from models.image.codex_image2_provider import CodexImage2Model

    provider = CodexImage2Model(
        model_name="gpt-image-2",
        script_path=str(tmp_path / "gen.sh"),
        timeout=30,
        concurrency=1,
    )

    with pytest.raises(ModelError, match="does not support mode 'translate'"):
        asyncio.run(provider.generate("translate poster", mode="translate"))
