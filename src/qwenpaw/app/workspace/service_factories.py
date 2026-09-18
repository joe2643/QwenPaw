# -*- coding: utf-8 -*-
"""Service factory functions for workspace components.

Factory functions are used by Workspace._register_services() to create
and initialize service components. Extracted from local functions to
improve testability and code organization.
"""

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Callable

from ...utils.io_utils import run_sync_io

if TYPE_CHECKING:
    from .workspace import Workspace

logger = logging.getLogger(__name__)


async def create_driver_service(
    ws: "Workspace",
    _service,
    publish: Callable[[Any], None],
):
    """Create and initialize the per-workspace DriverManager.

    DriverManager is the runtime for external capabilities.  MCP is wired as
    the first concrete Driver protocol; legacy MCP config is migrated into
    DriverCard storage and is not exposed through the old MCP runtime path.
    """
    # pylint: disable=protected-access
    from ...drivers.adapters.mcp_legacy_config import (
        migrate_legacy_mcp_if_needed,
    )
    from ...drivers.credentials.store import AsyncCredentialStore
    from ...drivers.handlers import MCPDriverHandler
    from ...drivers.handlers.mcp import validate_mcp_endpoint
    from ...drivers.manager import DriverManager
    from ..approvals.driver_gate import QwenPawDriverApprovalGate
    from ..mail.driver_config import (
        is_managed_qwenpawmail_card,
        sync_qwenpawmail_driver_card,
    )

    # Upgrade legacy qwenpawmail cards before DriverManager can launch them.
    # ``load_agent_config`` has already hydrated the in-memory secrets from the
    # encrypted store at this point.
    mail = getattr(ws._config, "mail", None)
    existing_mail_card = (
        ws.workspace_dir / "drivers" / "mcp" / "qwenpawmail.yaml"
    )
    should_sync_mail_card = mail is not None or await asyncio.to_thread(
        is_managed_qwenpawmail_card,
        existing_mail_card,
    )
    if should_sync_mail_card and not await asyncio.to_thread(
        sync_qwenpawmail_driver_card,
        ws.workspace_dir,
        mail,
        getattr(ws._config, "backend", "qwenpaw"),
    ):
        logger.warning(
            "qwenpawmail DriverCard could not be synchronized for agent %s; "
            "mail capability remains disabled",
            ws.agent_id,
        )

    credential_store = AsyncCredentialStore(
        ws.workspace_dir / "credentials.yaml",
    )
    driver_manager = DriverManager(
        ws.workspace_dir / "drivers",
        credential_store,
        approval_gate=QwenPawDriverApprovalGate(),
    )
    driver_manager.register_handler_type(
        "mcp",
        MCPDriverHandler,
        endpoint_validator=validate_mcp_endpoint,
    )
    # Publish immediately after construction and before migration/start can
    # suspend.  Cancellation can then always find and shut down the manager.
    publish(driver_manager)
    # Future Driver protocols should be registered here together with their
    # endpoint validator and tests.  This PR intentionally keeps the concrete
    # runtime surface to MCP while leaving DriverManager protocol-neutral.
    await migrate_legacy_mcp_if_needed(ws, driver_manager)
    await driver_manager.start()
    logger.debug(
        "DriverManager external capability runtime initialized for agent: %s",
        ws.agent_id,
    )
    return driver_manager
    # pylint: enable=protected-access


async def create_driver_config_watcher(
    ws: "Workspace",
    _service,
    publish: Callable[[Any], None],
):
    """Create watcher for manual DriverCard edits.

    Console/API updates call ``DriverConfigService.reload_driver_best_effort``
    immediately.  This watcher covers the manual-edit path and works for all
    Driver protocols instead of only MCP.
    """
    # pylint: disable=protected-access
    driver_manager = ws._service_manager.services.get("driver_manager")
    if driver_manager is None:
        return None

    from ..driver_config_watcher import DriverConfigWatcher

    watcher = DriverConfigWatcher(
        driver_manager,
        ws.workspace_dir / "drivers",
    )
    publish(watcher)
    return watcher
    # pylint: enable=protected-access


async def create_chat_service(
    ws: "Workspace",
    service,
    publish: Callable[[Any], None],
):
    """Create chat manager, or reuse existing one.

    Args:
        ws: Workspace instance
        service: Existing ChatManager if reused, None if creating new
    """
    # pylint: disable=protected-access
    from ..chats.manager import ChatManager
    from ..chats.repo.json_repo import JsonChatRepository
    from ...browser.runtime.links import link_for
    from ...browser.execution.kernel import get_default_kernel_manager
    from ...browser.tool_entrypoint import derive_workspace_id

    async def close_browser_session(session_id: str) -> None:
        await get_default_kernel_manager().close_session(
            derive_workspace_id(ws.workspace_dir),
            session_id,
        )

    if service is not None:
        cm = service
        logger.info(f"Reusing ChatManager for {ws.agent_id}")
    else:
        chats_path = str(ws.workspace_dir / "chats.json")
        chat_repo = JsonChatRepository(chats_path)
        cm = ChatManager(
            repo=chat_repo,
            on_session_closed=close_browser_session,
        )
        publish(cm)
        logger.info(f"ChatManager created: {chats_path}")
    cm.set_on_session_closed(close_browser_session)

    async def live_session_ids() -> set[str]:
        chats = await cm.list_chats(archived=False)
        return {chat.session_id for chat in chats}

    chrome_link = link_for("chrome")
    register_resolver = getattr(
        chrome_link,
        "register_live_session_resolver",
        None,
    )
    if register_resolver is not None:
        register_resolver(
            derive_workspace_id(ws.workspace_dir),
            live_session_ids,
        )
    # pylint: enable=protected-access


async def create_channel_service(
    ws: "Workspace",
    existing_cm,
    publish: Callable[[Any], None],
):
    """Create channel manager if configured, or reuse existing one.

    Args:
        ws: Workspace instance
        existing_cm: Existing ChannelManager if reused, None if creating new
        publish: Registers the manager with the ServiceManager before the
            first cancellable await, so it is never left unowned.

    Returns:
        ChannelManager instance or None if not configured
    """
    # pylint: disable=protected-access
    if not ws._config.channels:
        return None

    from ...config import Config, load_config, update_last_dispatch
    from ..channels.manager import ChannelManager
    from ..channels.access_control import init_access_control_store

    init_access_control_store(ws.workspace_dir)

    if existing_cm is not None:
        # Reused from previous workspace — channels will be updated by
        # reload_channel_service() after start_all() completes.
        cm = existing_cm
        publish(cm)
    else:
        # Fresh start — create new ChannelManager
        root_config = load_config()
        temp_config = Config(
            channels=ws._config.channels,
            show_tool_details=root_config.show_tool_details,
        )

        async def on_last_dispatch(channel, user_id, session_id):
            await run_sync_io(
                update_last_dispatch,
                channel=channel,
                user_id=user_id,
                session_id=session_id,
                agent_id=ws.agent_id,
            )

        cm = ChannelManager.from_config(
            process=ws.stream_query,
            config=temp_config,
            on_last_dispatch=on_last_dispatch,
            workspace_dir=ws.workspace_dir,
        )
        publish(cm)

    # Inject workspace into ChannelManager and all channels
    cm.set_workspace(ws)
    from ..approvals import get_approval_service

    get_approval_service().set_channel_manager(cm, agent_id=ws.agent_id)

    agent_language = getattr(ws._config, "language", "zh") or "zh"
    for ch in cm.channels:
        ch._language = agent_language

    return cm
    # pylint: enable=protected-access


async def create_mail_monitor_service(
    ws: "Workspace",
    _,
    publish: Callable[[Any], None],
):
    """Create the mail push monitor when enabled for this agent.

    Started only when the agent has a personal mailbox with credentials
    and ``mail.push.mode != "off"``.  Dedicated new mailboxes
    (is_new_account=True, no auth_code yet) never start the monitor.

    Args:
        ws: Workspace instance
        _: Unused service parameter

    Returns:
        MailMonitorService instance or None if not enabled
    """
    # pylint: disable=protected-access
    # Mail push is only supported for the qwenpaw backend: third-party
    # harness runtimes cannot handle the dict wake requests built by the
    # monitor and would fail on every incoming email.
    if getattr(ws._config, "backend", "qwenpaw") != "qwenpaw":
        return None
    mail = getattr(ws._config, "mail", None)
    if mail is None or mail.push is None or mail.push.mode == "off":
        return None
    if mail.is_new_account:
        return None
    credential = mail.credential
    if not credential.name or not credential.auth_code:
        return None

    from ..mail.monitor import MailMonitorService
    from ...agents.utils import ensure_workspace_md_file

    # The mail wake prompt asks the agent to read CONTACTS.md and
    # MAIL_TRIAGE.md first thing, so make sure both seed files exist
    # for workspaces created before these templates were introduced
    # (agent CRUD APIs are the only other distribution path).
    language = getattr(ws._config, "language", None)
    if not language:
        try:
            from ...config import load_config as _load_root_config

            language = _load_root_config().agents.language
        except Exception:  # pragma: no cover - config load best-effort
            language = None
    for seed_name in ("CONTACTS.md", "MAIL_TRIAGE.md"):
        ensure_workspace_md_file(ws.workspace_dir, language or "en", seed_name)

    monitor = MailMonitorService(
        agent_id=ws.agent_id,
        workspace=ws,
        mail_config=mail,
    )
    publish(monitor)
    return monitor
    # pylint: enable=protected-access


async def create_agent_config_watcher(
    ws: "Workspace",
    _,
    publish: Callable[[Any], None],
):
    """Create agent config watcher if channel/cron exists.

    The watcher only triggers reloads via ``MultiAgentManager`` and
    does not need direct references to channel/cron managers anymore.
    Creation is still gated on having at least one of them, since
    workspaces with neither have no externally-visible state that
    benefits from auto-reload.

    Args:
        ws: Workspace instance
        _: Unused service parameter

    Returns:
        AgentConfigWatcher instance or None if not needed
    """
    # pylint: disable=protected-access
    channel_mgr = ws._service_manager.services.get("channel_manager")
    cron_mgr = ws._service_manager.services.get("cron_manager")

    if not (channel_mgr or cron_mgr):
        return None

    from ..agent_config_watcher import AgentConfigWatcher

    watcher = AgentConfigWatcher(
        agent_id=ws.agent_id,
        workspace_dir=ws.workspace_dir,
        workspace=ws,
    )
    publish(watcher)
    return watcher
    # pylint: enable=protected-access


async def reload_channel_service(
    ws,
    cm,
) -> None:
    # pylint: disable=protected-access,redefined-outer-name,reimported
    """Update reused channel_manager to point to the new runner AND
    propagate the new agent config down to each reused channel.

    When channel_manager is reused during hot-reload, the channels still
    reference the old runner (now stopped) AND hold the config snapshot
    they were constructed with. This function:

    1. Swaps the process callback on all channels to the new runner.
    2. Propagates the new per-channel config via ``update_config`` (in-place)
       falling back to ``clone`` + ``replace_channel`` (full restart) for
       fields that cannot be patched without re-init. Without step 2, saving
       a channel config in the Console (which routes through
       ``multi_agent_manager.reload_agent`` → here) would silently drop the
       change — the file on disk gets the new values but the running channel
       keeps its old ones (observed 2026-04-17 on Signal: clearing
       ``allow_from`` didn't take effect until next process restart).
    3. Removes channels that have been disabled (``enabled=false``) since
       the manager was first built, and adds channels that have become
       enabled. Without these two steps, hot-reload could only mutate the
       set of channels that already existed at process start — adding a
       new agent or enabling a previously-off channel required a full
       process restart (observed 2026-05-07: a hot-added ``trader``
       agent's telegram bot never started polling because its
       ``ChannelManager`` was inherited from another agent and had no
       telegram entry).
    """
    from ..channels.manager import ChannelManager
    from ..channels.registry import get_channel_registry
    from ...config import get_available_channels, update_last_dispatch

    _logger = logger  # reuse module-level logger

    new_process = ws.stream_query
    new_channels_config = getattr(ws._config, "channels", None)

    def _get_ch_cfg(name: str):
        if new_channels_config is None:
            return None
        cfg = getattr(new_channels_config, name, None)
        if cfg is None:
            extra = (
                getattr(new_channels_config, "__pydantic_extra__", None) or {}
            )
            cfg = extra.get(name)
        return cfg

    def _is_enabled(cfg) -> bool:
        if cfg is None:
            return False
        if isinstance(cfg, dict):
            return bool(cfg.get("enabled", False))
        return bool(getattr(cfg, "enabled", False))

    # 1+2+3a. Walk existing channels: swap process; remove if disabled;
    # otherwise propagate the new config (in-place or via clone+replace).
    # Snapshot list — `replace_channel`/`remove_channel` mutate
    # `cm.channels` mid-iteration.
    snapshot = list(cm.channels)
    for ch in snapshot:
        old_id = id(getattr(ch, "_process", None))
        ch._process = new_process
        _logger.debug(
            "channel_manager reload: %s _process %s -> %s",
            ch.channel,
            old_id,
            id(new_process),
        )
        new_ch_cfg = _get_ch_cfg(ch.channel)
        if not _is_enabled(new_ch_cfg):
            try:
                removed = await cm.remove_channel(ch.channel)
            except Exception:
                _logger.exception(
                    "channel_manager reload: failed to remove channel %s",
                    ch.channel,
                )
                continue
            if removed:
                _logger.info(
                    "channel_manager reload: %s removed (no longer enabled)",
                    ch.channel,
                )
            continue
        try:
            applied_in_place = await ch.update_config(new_ch_cfg)
        except Exception:
            _logger.exception(
                "channel_manager reload: update_config raised for %s",
                ch.channel,
            )
            continue
        if applied_in_place:
            # Per-channel render-filter flags (filter_tool_messages /
            # filter_thinking) are read at render time via a renderer
            # cached in __init__. An in-place update_config() returns True
            # and skips clone(), so refresh the renderer here — otherwise
            # toggling these in agent.json while running silently no-ops
            # until a full restart (tool-call messages keep leaking).
            try:
                ch._apply_render_flags(new_ch_cfg)
            except Exception:
                _logger.exception(
                    "channel_manager reload: failed to refresh render "
                    "flags for %s",
                    ch.channel,
                )
            _logger.info(
                "channel_manager reload: %s config updated in-place",
                ch.channel,
            )
            continue
        # update_config returned False — requires clone + replace
        try:
            new_ch = ch.clone(new_ch_cfg)
            await cm.replace_channel(new_ch)
            _logger.info(
                "channel_manager reload: %s replaced (full restart) to "
                "pick up config change",
                ch.channel,
            )
        except Exception:
            _logger.exception(
                "channel_manager reload: failed to replace channel %s; "
                "running channel may have stale config",
                ch.channel,
            )

    # 3b. Build any newly-enabled channels not previously in cm.channels
    # (e.g. a hot-added agent enabling its first telegram bot).
    current_names = {ch.channel for ch in cm.channels}
    available = get_available_channels()
    show_tool_details = getattr(ws._config, "show_tool_details", True)

    def _on_last_dispatch(channel, user_id, session_id):
        update_last_dispatch(
            channel=channel,
            user_id=user_id,
            session_id=session_id,
            agent_id=ws.agent_id,
        )

    for key, ch_cls in get_channel_registry().items():
        if key in current_names or key not in available:
            continue
        ch_cfg = _get_ch_cfg(key)
        if not _is_enabled(ch_cfg):
            continue
        new_ch = ChannelManager.build_one_channel(
            key=key,
            ch_cls=ch_cls,
            ch_cfg=ch_cfg,
            process=new_process,
            on_last_dispatch=_on_last_dispatch,
            show_tool_details=show_tool_details,
            workspace_dir=ws.workspace_dir,
        )
        if new_ch is None:
            continue
        try:
            # replace_channel's "no existing" branch appends + starts the
            # new channel, so this also handles the cold-add case.
            await cm.replace_channel(new_ch)
            _logger.info(
                "channel_manager reload: %s built and started (hot-add)",
                key,
            )
        except Exception:
            _logger.exception(
                "channel_manager reload: failed to start newly enabled "
                "channel %s",
                key,
            )

    # set_workspace also injects `_workspace` into channels appended above
    # via replace_channel, so it must run after the hot-add loop.
    cm.set_workspace(ws)
    _logger.info(
        "channel_manager reload: now managing %d channels (id=%s)",
        len(cm.channels),
        id(new_process),
    )
