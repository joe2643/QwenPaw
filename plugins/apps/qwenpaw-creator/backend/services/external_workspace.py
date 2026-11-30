# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Read and import files from one configured external workspace root.

This is intentionally a narrow Creator Agent bridge: the model receives
directory/file tools scoped to exactly one configured root, and media becomes
useful to Creator by importing it into the Project Asset Index.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import mimetypes
import os
from pathlib import Path
from typing import Any, BinaryIO, Mapping

from pydantic import Field

from schemas.common import StrictModel
from services.project_files.assets import AssetFileStore, StagedAsset
from services.project_files.facade import CreatorFileServices
from services.storage_root import require_creator_data_root


CREATOR_EXTERNAL_WORKSPACE_ROOT_ENV = "CREATOR_EXTERNAL_WORKSPACE_ROOT"
CREATOR_EXTERNAL_WORKSPACE_CONFIG_PATH_ENV = (
    "CREATOR_EXTERNAL_WORKSPACE_CONFIG_PATH"
)
CREATOR_EXTERNAL_WORKSPACE_IMPORT_MAX_BYTES_ENV = (
    "CREATOR_EXTERNAL_WORKSPACE_IMPORT_MAX_BYTES"
)

LIST_EXTERNAL_WORKSPACE_TOOL_NAME = "list_external_workspace"
READ_EXTERNAL_WORKSPACE_FILE_TOOL_NAME = "read_external_workspace_file"
IMPORT_EXTERNAL_WORKSPACE_FILE_TOOL_NAME = "import_external_workspace_file"
EXTERNAL_WORKSPACE_TOOL_NAMES = frozenset(
    {
        LIST_EXTERNAL_WORKSPACE_TOOL_NAME,
        READ_EXTERNAL_WORKSPACE_FILE_TOOL_NAME,
        IMPORT_EXTERNAL_WORKSPACE_FILE_TOOL_NAME,
    },
)

_DEFAULT_TEXT_PAGE_BYTES = 64 * 1024
_MAX_TEXT_PAGE_BYTES = 256 * 1024
_MAX_LIST_ENTRIES = 500
_DEFAULT_IMPORT_MAX_BYTES = 2 * 1024 * 1024 * 1024
_READABLE_TEXT_MIME_TYPES = {
    "application/json",
    "application/ld+json",
    "application/xml",
    "application/yaml",
    "application/x-yaml",
}


class ExternalWorkspaceError(RuntimeError):
    """External workspace configuration or path access was refused."""


class ExternalWorkspaceConfigDocument(StrictModel):
    enabled: bool = True
    root: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalWorkspaceConfig:
    root: Path


class _ToolModel(StrictModel):
    pass


class ListExternalWorkspaceInput(_ToolModel):
    path: str = ""
    recursive: bool = False
    max_entries: int = Field(
        default=100,
        alias="maxEntries",
        ge=1,
        le=_MAX_LIST_ENTRIES,
    )
    project_id: str | None = Field(default=None, alias="projectId")


class ReadExternalWorkspaceFileInput(_ToolModel):
    path: str = Field(min_length=1)
    offset: int = Field(default=0, ge=0)
    max_bytes: int = Field(
        default=_DEFAULT_TEXT_PAGE_BYTES,
        alias="maxBytes",
        ge=4,
        le=_MAX_TEXT_PAGE_BYTES,
    )
    project_id: str | None = Field(default=None, alias="projectId")


class ImportExternalWorkspaceFileInput(_ToolModel):
    path: str = Field(min_length=1)
    name: str | None = Field(default=None, min_length=1)
    attach_source: bool = Field(default=True, alias="attachSource")
    idempotency_key: str | None = Field(
        default=None,
        alias="idempotencyKey",
        min_length=1,
        max_length=192,
    )
    project_id: str | None = Field(default=None, alias="projectId")


class _BoundedFileReader:
    def __init__(self, source: BinaryIO, *, max_bytes: int, name: str) -> None:
        self._source = source
        self._max_bytes = max_bytes
        self._name = name
        self._read_bytes = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._source.read(size)
        if chunk:
            self._read_bytes += len(chunk)
            if self._read_bytes > self._max_bytes:
                raise ExternalWorkspaceError(
                    f"external workspace file exceeds import limit: {self._name}",
                )
        return chunk


def _config_path() -> Path | None:
    configured = os.environ.get(
        CREATOR_EXTERNAL_WORKSPACE_CONFIG_PATH_ENV,
        "",
    ).strip()
    if configured:
        return Path(configured).expanduser().resolve(strict=False)
    try:
        return (
            require_creator_data_root() / "config" / "external_workspace.json"
        )
    except Exception:
        return None


def _root_from_config_document() -> str | None:
    path = _config_path()
    if path is None or not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        config = ExternalWorkspaceConfigDocument.model_validate(document)
    except Exception as exc:
        raise ExternalWorkspaceError(
            f"external workspace config is invalid: {exc}",
        ) from exc
    if not config.enabled:
        return None
    return (config.root or "").strip() or None


def load_external_workspace_config() -> ExternalWorkspaceConfig | None:
    raw_root = (
        os.environ.get(CREATOR_EXTERNAL_WORKSPACE_ROOT_ENV, "").strip()
        or _root_from_config_document()
    )
    if not raw_root:
        return None
    root = Path(raw_root).expanduser()
    if not root.is_absolute():
        raise ExternalWorkspaceError(
            f"{CREATOR_EXTERNAL_WORKSPACE_ROOT_ENV} must be an absolute path",
        )
    try:
        resolved = root.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ExternalWorkspaceError(
            f"external workspace root does not exist: {root}",
        ) from exc
    if not resolved.is_dir():
        raise ExternalWorkspaceError(
            f"external workspace root is not a directory: {resolved}",
        )
    return ExternalWorkspaceConfig(root=resolved)


def _require_config() -> ExternalWorkspaceConfig:
    config = load_external_workspace_config()
    if config is None:
        raise ExternalWorkspaceError(
            "external workspace root is not configured",
        )
    return config


def _resolve_workspace_path(
    config: ExternalWorkspaceConfig,
    value: str,
) -> Path:
    raw = str(value or "").strip()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = config.root / candidate
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(config.root)
    except FileNotFoundError as exc:
        raise ExternalWorkspaceError(
            f"external workspace path does not exist: {value}",
        ) from exc
    except ValueError as exc:
        raise ExternalWorkspaceError(
            f"external workspace path escapes configured root: {value}",
        ) from exc
    return resolved


def _relative_path(config: ExternalWorkspaceConfig, path: Path) -> str:
    return path.relative_to(config.root).as_posix() or "."


def _media_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _media_kind(media_type: str, path: Path) -> str:
    normalized = media_type.casefold()
    if normalized == "image/svg+xml" or path.suffix.casefold() == ".svg":
        return "document"
    for prefix, kind in (
        ("image/", "image"),
        ("video/", "video"),
        ("audio/", "audio"),
        ("text/", "text"),
    ):
        if normalized.startswith(prefix):
            return kind
    if normalized in _READABLE_TEXT_MIME_TYPES:
        return "text"
    return "other"


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entry(config: ExternalWorkspaceConfig, path: Path) -> dict[str, Any]:
    stat = path.stat()
    media_type = _media_type(path) if path.is_file() else None
    return {
        "path": _relative_path(config, path),
        "name": path.name,
        "kind": "directory" if path.is_dir() else "file",
        "sizeBytes": stat.st_size if path.is_file() else None,
        "mediaType": media_type,
        "mediaKind": _media_kind(media_type, path) if media_type else None,
        "modifiedAt": stat.st_mtime,
    }


def list_external_workspace(
    *,
    path: str = "",
    recursive: bool = False,
    max_entries: int = 100,
) -> dict[str, Any]:
    config = _require_config()
    request = ListExternalWorkspaceInput(
        path=path,
        recursive=recursive,
        maxEntries=max_entries,
    )
    directory = _resolve_workspace_path(config, request.path or ".")
    if not directory.is_dir():
        raise ExternalWorkspaceError(
            f"external workspace path is not a directory: {request.path}",
        )
    iterator = (
        directory.rglob("*") if request.recursive else directory.iterdir()
    )
    entries: list[dict[str, Any]] = []
    overflow = False
    for child in sorted(
        iterator,
        key=lambda item: (not item.is_dir(), item.name),
    ):
        try:
            resolved = child.resolve(strict=True)
            resolved.relative_to(config.root)
        except (FileNotFoundError, ValueError):
            continue
        entries.append(_entry(config, resolved))
        if len(entries) >= request.max_entries:
            overflow = True
            break
    return {
        "ok": True,
        "root": str(config.root),
        "path": _relative_path(config, directory),
        "entries": entries,
        "truncated": overflow,
    }


def read_external_workspace_file(
    *,
    path: str,
    offset: int = 0,
    max_bytes: int = _DEFAULT_TEXT_PAGE_BYTES,
) -> dict[str, Any]:
    config = _require_config()
    request = ReadExternalWorkspaceFileInput(
        path=path,
        offset=offset,
        maxBytes=max_bytes,
    )
    target = _resolve_workspace_path(config, request.path)
    if not target.is_file():
        raise ExternalWorkspaceError(
            f"external workspace path is not a file: {request.path}",
        )
    stat = target.stat()
    if request.offset > stat.st_size:
        raise ExternalWorkspaceError(
            "read_external_workspace_file offset exceeds file size",
        )
    media_type = _media_type(target)
    media_kind = _media_kind(media_type, target)
    base: dict[str, Any] = {
        "ok": True,
        "root": str(config.root),
        "path": _relative_path(config, target),
        "name": target.name,
        "mediaType": media_type,
        "mediaKind": media_kind,
        "sizeBytes": stat.st_size,
        "sha256": _file_sha256(target),
        "offset": request.offset,
    }
    if media_kind != "text":
        base.update(
            {
                "readableAsText": False,
                "nextOffset": request.offset,
                "eof": True,
                "content": None,
                "message": (
                    "Binary media is available for import through "
                    "import_external_workspace_file; raw bytes are not placed "
                    "in model text context."
                ),
            },
        )
        return base
    with target.open("rb") as stream:
        stream.seek(request.offset)
        buffered = stream.read(request.max_bytes)
    raw = buffered
    while True:
        try:
            content = raw.decode("utf-8")
            break
        except UnicodeDecodeError as error:
            if (
                error.reason != "unexpected end of data"
                or request.offset + len(buffered) >= stat.st_size
            ):
                raise ExternalWorkspaceError(
                    "external workspace file is not valid UTF-8 text",
                ) from error
            raw = raw[: error.start]
    next_offset = request.offset + len(raw)
    base.update(
        {
            "readableAsText": True,
            "content": content,
            "nextOffset": next_offset,
            "eof": next_offset >= stat.st_size,
        },
    )
    return base


def _import_max_bytes() -> int:
    raw = os.environ.get(CREATOR_EXTERNAL_WORKSPACE_IMPORT_MAX_BYTES_ENV, "")
    if not raw.strip():
        return _DEFAULT_IMPORT_MAX_BYTES
    try:
        value = int(raw)
    except ValueError as exc:
        raise ExternalWorkspaceError(
            f"{CREATOR_EXTERNAL_WORKSPACE_IMPORT_MAX_BYTES_ENV} must be a positive integer",
        ) from exc
    if value <= 0:
        raise ExternalWorkspaceError(
            f"{CREATOR_EXTERNAL_WORKSPACE_IMPORT_MAX_BYTES_ENV} must be a positive integer",
        )
    return value


def _stable_import_key(
    config: ExternalWorkspaceConfig,
    path: Path,
    staged: StagedAsset,
) -> str:
    stat = path.stat()
    digest = sha256()
    for part in (
        str(config.root),
        _relative_path(config, path),
        staged.sha256,
        str(staged.size_bytes),
        str(stat.st_mtime_ns),
    ):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return f"external-workspace-{digest.hexdigest()[:48]}"


def import_external_workspace_file(
    services: CreatorFileServices,
    *,
    project_id: str,
    path: str,
    name: str | None = None,
    attach_source: bool = True,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    config = _require_config()
    request = ImportExternalWorkspaceFileInput(
        path=path,
        name=name,
        attachSource=attach_source,
        idempotencyKey=idempotency_key,
    )
    target = _resolve_workspace_path(config, request.path)
    if not target.is_file():
        raise ExternalWorkspaceError(
            f"external workspace path is not a file: {request.path}",
        )
    display_name = (request.name or target.name).strip()
    if not display_name or "/" in display_name or "\\" in display_name:
        raise ExternalWorkspaceError(
            "import_external_workspace_file name must be a file name",
        )
    media_type = _media_type(Path(display_name))
    max_bytes = _import_max_bytes()
    if target.stat().st_size > max_bytes:
        raise ExternalWorkspaceError(
            f"external workspace file exceeds import limit: {display_name}",
        )
    file_store = AssetFileStore(services.projects.project_root(project_id))
    staged: StagedAsset | None = None
    try:
        with target.open("rb") as stream:
            staged = file_store.stage_stream(
                _BoundedFileReader(
                    stream,
                    max_bytes=max_bytes,
                    name=display_name,
                ),
                staging_id="external-workspace",
            )
        key = request.idempotency_key or _stable_import_key(
            config,
            target,
            staged,
        )
        from api.file_asset_routes import _StagedAssetInput, _ingest_many_sync

        response, replayed = _ingest_many_sync(
            services,
            project_id=project_id,
            key=key,
            inputs=[
                _StagedAssetInput(
                    name=display_name,
                    staged=staged,
                    media_type=media_type,
                ),
            ],
            attach_source=request.attach_source,
            scope="external-workspace",
        )
        staged = None
    finally:
        if staged is not None:
            file_store.abandon(staged)
    return {
        "ok": True,
        "root": str(config.root),
        "path": _relative_path(config, target),
        "replayed": replayed,
        **response,
    }


def invoke_external_workspace_tool(
    services: CreatorFileServices,
    *,
    project_id: str,
    name: str,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    payload = dict(arguments)
    if name == LIST_EXTERNAL_WORKSPACE_TOOL_NAME:
        request = ListExternalWorkspaceInput.model_validate(payload)
        return list_external_workspace(
            path=request.path,
            recursive=request.recursive,
            max_entries=request.max_entries,
        )
    if name == READ_EXTERNAL_WORKSPACE_FILE_TOOL_NAME:
        request = ReadExternalWorkspaceFileInput.model_validate(payload)
        return read_external_workspace_file(
            path=request.path,
            offset=request.offset,
            max_bytes=request.max_bytes,
        )
    if name == IMPORT_EXTERNAL_WORKSPACE_FILE_TOOL_NAME:
        request = ImportExternalWorkspaceFileInput.model_validate(payload)
        return import_external_workspace_file(
            services,
            project_id=project_id,
            path=request.path,
            name=request.name,
            attach_source=request.attach_source,
            idempotency_key=request.idempotency_key,
        )
    raise ExternalWorkspaceError(f"unknown external workspace tool: {name}")


def _flat_schema(
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "projectId": {"type": "string"},
            **properties,
        },
        "required": list(required),
        "additionalProperties": False,
    }


def external_workspace_tool_manifests() -> list[dict[str, Any]]:
    if load_external_workspace_config() is None:
        return []
    return [
        {
            "type": "function",
            "function": {
                "name": LIST_EXTERNAL_WORKSPACE_TOOL_NAME,
                "description": (
                    "列出已配置 external workspace root 下的文件。用于发现 "
                    "short-pipeline 里的 SOP、图片、视频、outputs 等路径；"
                    "返回相对路径，不能访问 root 之外。"
                ),
                "parameters": _flat_schema(
                    {
                        "path": {
                            "type": "string",
                            "description": "root 内相对目录，缺省为 root。",
                        },
                        "recursive": {"type": "boolean", "default": False},
                        "maxEntries": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _MAX_LIST_ENTRIES,
                            "default": 100,
                        },
                    },
                    [],
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": READ_EXTERNAL_WORKSPACE_FILE_TOOL_NAME,
                "description": (
                    "读取 external workspace root 内一个 UTF-8 文本文件，或返回"
                    "图片/视频/音频等二进制文件的元数据。二进制内容不会直接放入"
                    "文本上下文；需要使用素材时调用 import_external_workspace_file。"
                ),
                "parameters": _flat_schema(
                    {
                        "path": {"type": "string", "minLength": 1},
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "default": 0,
                        },
                        "maxBytes": {
                            "type": "integer",
                            "minimum": 4,
                            "maximum": _MAX_TEXT_PAGE_BYTES,
                            "default": _DEFAULT_TEXT_PAGE_BYTES,
                        },
                    },
                    ["path"],
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": IMPORT_EXTERNAL_WORKSPACE_FILE_TOOL_NAME,
                "description": (
                    "把 external workspace root 内一个文件导入当前 Creator Project "
                    "Asset Index，返回 assetVersionId/source refs；图片、视频、"
                    "音频、文档导入后可交给 Creator 原生分析与生成工具使用。"
                ),
                "parameters": _flat_schema(
                    {
                        "path": {"type": "string", "minLength": 1},
                        "name": {
                            "type": "string",
                            "minLength": 1,
                            "description": "可选显示文件名；必须是不含路径分隔符的文件名。",
                        },
                        "attachSource": {
                            "type": "boolean",
                            "default": True,
                            "description": "是否同时创建 ProjectSource 记录。",
                        },
                        "idempotencyKey": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 192,
                        },
                    },
                    ["path"],
                ),
            },
        },
    ]


__all__ = [
    "CREATOR_EXTERNAL_WORKSPACE_CONFIG_PATH_ENV",
    "CREATOR_EXTERNAL_WORKSPACE_IMPORT_MAX_BYTES_ENV",
    "CREATOR_EXTERNAL_WORKSPACE_ROOT_ENV",
    "EXTERNAL_WORKSPACE_TOOL_NAMES",
    "ExternalWorkspaceError",
    "external_workspace_tool_manifests",
    "import_external_workspace_file",
    "invoke_external_workspace_tool",
    "list_external_workspace",
    "load_external_workspace_config",
    "read_external_workspace_file",
]
