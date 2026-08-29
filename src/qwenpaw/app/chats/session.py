# -*- coding: utf-8 -*-
"""Safe JSON session with filename sanitization for cross-platform
compatibility.

Windows filenames cannot contain: \\ / : * ? " < > |
"""

import os
import re
import logging
import shutil

from pathlib import Path, PurePosixPath
from typing import Union, Sequence

from qwenpaw.exceptions import ConfigurationException
from ...exceptions import AgentStateError
from ...utils.io_utils import (
    get_path_lock,
    run_sync_io,
    write_json_atomic_async,
)
from ...utils.json_utils import safe_json_loads as _safe_json_loads

logger = logging.getLogger(__name__)

# Characters forbidden in Windows filenames
_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|]')


def sanitize_filename(name: str) -> str:
    """Replace characters that are illegal in Windows filenames with ``--``.

    >>> sanitize_filename('discord:dm:12345')
    'discord--dm--12345'
    >>> sanitize_filename('normal-name')
    'normal-name'
    """
    return _UNSAFE_FILENAME_RE.sub("--", name)


def session_filename(session_id: str, user_id: str = "") -> str:
    """Return the filename used by ``SafeJSONSession`` for one conversation."""
    if not session_id:
        raise ValueError("session_id must not be None or empty")

    safe_sid = sanitize_filename(session_id)
    safe_uid = sanitize_filename(user_id) if user_id else ""
    if safe_uid and safe_uid == safe_sid:
        safe_uid = ""
    return f"{safe_uid}_{safe_sid}.json" if safe_uid else f"{safe_sid}.json"


def session_relative_paths(
    session_id: str,
    user_id: str = "",
    channel: str = "",
) -> set[str]:
    """Return current and legacy paths relative to a sessions directory.

    The returned paths are pure relative POSIX paths so startup migration can
    compare them directly with ``Path.relative_to(...).as_posix``.
    """
    filename = session_filename(session_id, user_id)
    paths = {filename}
    if channel:
        safe_channel = sanitize_filename(channel)
        if safe_channel in {".", ".."}:
            raise ValueError(f"invalid session channel: {channel!r}")
        relative = PurePosixPath(safe_channel, filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(
                f"session path escapes save directory: {channel!r}",
            )
        paths.add(relative.as_posix())
    return paths


# Marker used by ``sanitize_filename`` for the historical ``weixin:`` and
# canonical ``wechat:`` session_id prefixes.
_LEGACY_WEIXIN_SAFE_PREFIX = "weixin--"
_CANONICAL_WECHAT_SAFE_PREFIX = "wechat--"

# Sub-directory inside ``save_dir`` where the original legacy weixin
# session files are archived after migration. Keeping a copy preserves
# user data for manual recovery; the archive directory is excluded from
# regular session scans because callers list ``*.json`` non-recursively.
_WEIXIN_LEGACY_ARCHIVE_DIR = ".weixin-legacy"


def _read_session_json(path: str) -> dict:
    """Read and parse one session snapshot in a worker thread."""
    content = Path(path).read_text(
        encoding="utf-8",
        errors="surrogatepass",
    )
    return _safe_json_loads(content, path)


def migrate_legacy_weixin_session_files(save_dir: str) -> None:
    """No-op stub kept for upstream call sites added in v1.1.6 #3605.

    Upstream (and 2.0) renamed the ``weixin`` channel key to ``wechat``
    and added this helper to migrate legacy ``weixin--*.json`` session
    files to the canonical ``wechat--*.json`` shape on workspace startup.
    The fork keeps ``weixin`` as a live canonical channel name (see
    ``ChannelConfig`` in ``config/config.py`` and the ``weixin`` channel
    package), so auto-renaming live weixin sessions to wechat would
    orphan them.  This stub satisfies the import in
    ``workspace.start_agent_instance`` without touching session files.

    (Post-2.0 fork-semantics decision — mirrors the prior
    ``post-v1.1.11`` fixup.  Re-enable the real migration only if the
    fork consolidates weixin -> wechat.)
    """
    return None


def _rewrite_weixin_in_session_filename(name: str) -> str | None:
    """Return the canonical filename for a legacy weixin session file.

    File layout from ``_get_save_path`` is ``{safe_uid}_{safe_sid}.json``
    or ``{safe_sid}.json``. Returns ``None`` if the file does not match.

    NOTE: cannot use ``rsplit('_', 1)`` to find the boundary: WeChat
    user_ids contain ``_`` and session_ids end with ``@im.wechat``, so
    the rightmost ``_`` lives inside the session_id. Locate the literal
    ``_weixin--`` delimiter instead.
    """
    stem = name[: -len(".json")]
    delim = "_" + _LEGACY_WEIXIN_SAFE_PREFIX
    idx = stem.find(delim)
    if idx >= 0:
        safe_uid = stem[:idx]
        safe_sid_tail = stem[idx + len(delim) :]
        return (
            f"{safe_uid}_{_CANONICAL_WECHAT_SAFE_PREFIX}{safe_sid_tail}.json"
        )
    if stem.startswith(_LEGACY_WEIXIN_SAFE_PREFIX):
        return (
            _CANONICAL_WECHAT_SAFE_PREFIX
            + stem[len(_LEGACY_WEIXIN_SAFE_PREFIX) :]
            + ".json"
        )
    return None


class SafeJSONSession:
    """Filename-safe JSON session store with async file I/O."""

    def __init__(
        self,
        save_dir: str = "./",
    ) -> None:
        """Initialize the JSON session class.

        Args:
            save_dir (`str`, defaults to `"./"):
                The directory to save the session state.
        """
        self.save_dir = save_dir

    def _get_save_path(
        self,
        session_id: str,
        user_id: str,
        channel: str = "",
    ) -> str:
        """Return a filesystem-safe save path.

        Overrides the parent implementation to ensure the generated
        filename is valid on Windows, macOS and Linux.

        Args:
            session_id: Session identifier
            user_id: User identifier
            channel: Optional channel name for subdirectory separation

        Returns:
            Full path to the session file. If channel is provided,
            uses channels/{channel}/ subdirectory structure.
        """
        if not session_id:
            logger.error(
                "session_id is None or empty, cannot construct save path",
            )
            raise ValueError("session_id must not be None or empty")

        filename = session_filename(session_id, user_id)

        if channel:
            safe_channel = sanitize_filename(channel)
            if safe_channel in {".", ".."}:
                raise ValueError(f"invalid session channel: {channel!r}")
            target_dir = os.path.join(self.save_dir, safe_channel)
            os.makedirs(target_dir, exist_ok=True)
            target_path = os.path.join(target_dir, filename)

            legacy_path = os.path.join(self.save_dir, filename)
            if not os.path.exists(target_path) and os.path.exists(legacy_path):
                try:
                    shutil.copy2(legacy_path, target_path)
                    logger.info(
                        "Migrated session file from %s to %s",
                        legacy_path,
                        target_path,
                    )
                except OSError as exc:
                    logger.warning(
                        "Failed to migrate session file %s to %s: %s",
                        legacy_path,
                        target_path,
                        exc,
                    )

            return target_path

        os.makedirs(self.save_dir, exist_ok=True)
        return os.path.join(self.save_dir, filename)

    async def save_session_state(
        self,
        session_id: str,
        user_id: str = "",
        channel: str = "",
        **state_modules_mapping,
    ) -> None:
        """Save state modules to a JSON file using async I/O."""
        state_dicts = {
            name: state_module.state_dict()
            for name, state_module in state_modules_mapping.items()
        }
        session_save_path = await run_sync_io(
            self._get_save_path,
            session_id,
            user_id,
            channel,
        )
        async with get_path_lock(session_save_path):
            await write_json_atomic_async(
                session_save_path,
                state_dicts,
                indent=None,
            )

        logger.info(
            "Saved session state to %s successfully.",
            session_save_path,
        )

    async def load_session_state(
        self,
        session_id: str,
        user_id: str = "",
        channel: str = "",
        allow_not_exist: bool = True,
        **state_modules_mapping,
    ) -> None:
        """Load state modules from a JSON file using async I/O."""
        session_save_path = await run_sync_io(
            self._get_save_path,
            session_id,
            user_id,
            channel,
        )
        try:
            states = await run_sync_io(
                _read_session_json,
                session_save_path,
            )
        except FileNotFoundError:
            states = None
        if states is not None:
            for name, state_module in state_modules_mapping.items():
                if name in states:
                    state_module.load_state_dict(states[name])
            logger.info(
                "Load session state from %s successfully.",
                session_save_path,
            )

        elif allow_not_exist:
            logger.info(
                "Session file %s does not exist. Skip loading session state.",
                session_save_path,
            )

        else:
            raise AgentStateError(
                session_id=session_id,
                message=(
                    f"Failed to load session state for file "
                    f"{session_save_path} because it does not exist"
                ),
            )

    async def update_session_state(
        self,
        session_id: str,
        key: Union[str, Sequence[str]],
        value,
        user_id: str = "",
        channel: str = "",
        create_if_not_exist: bool = True,
    ) -> None:
        session_save_path = await run_sync_io(
            self._get_save_path,
            session_id,
            user_id,
            channel,
        )

        path = key.split(".") if isinstance(key, str) else list(key)
        if not path:
            raise ConfigurationException(
                config_key="session.key",
                message="key path is empty",
            )

        async with get_path_lock(session_save_path):
            try:
                states = await run_sync_io(
                    _read_session_json,
                    session_save_path,
                )
            except FileNotFoundError as exc:
                if not create_if_not_exist:
                    raise AgentStateError(
                        session_id=session_id,
                        message=(
                            f"Session file {session_save_path}"
                            f" does not exist"
                        ),
                    ) from exc
                states = {}

            cur = states
            for k in path[:-1]:
                if k not in cur or not isinstance(cur[k], dict):
                    cur[k] = {}
                cur = cur[k]

            cur[path[-1]] = value

            await write_json_atomic_async(
                session_save_path,
                states,
                indent=None,
            )

        logger.info(
            "Updated session state key '%s' in %s successfully.",
            key,
            session_save_path,
        )

    async def get_session_state_dict(
        self,
        session_id: str,
        user_id: str = "",
        channel: str = "",
        allow_not_exist: bool = True,
    ) -> dict:
        """Return the session state dict from the JSON file.

        Args:
            session_id (`str`):
                The session id.
            user_id (`str`, default to `""`):
                The user ID for the storage.
            channel (`str`, default to `""`):
                The channel name for subdirectory separation.
            allow_not_exist (`bool`, defaults to `True`):
                Whether to allow the session to not exist. If `False`, raises
                an error if the session does not exist.

        Returns:
            `dict`:
                The session state dict loaded from the JSON file. Returns an
                empty dict if the file does not exist and
                `allow_not_exist=True`.
        """
        session_save_path = await run_sync_io(
            self._get_save_path,
            session_id,
            user_id,
            channel,
        )
        try:
            states = await run_sync_io(
                _read_session_json,
                session_save_path,
            )
        except FileNotFoundError:
            states = None
        if states is not None:
            logger.info(
                "Get session state dict from %s successfully.",
                session_save_path,
            )
            return states

        if allow_not_exist:
            logger.info(
                "Session file %s does not exist. Return empty state dict.",
                session_save_path,
            )
            return {}

        raise AgentStateError(
            session_id=session_id,
            message=(
                f"Failed to get session state for file {session_save_path} "
                f"because it does not exist"
            ),
        )
