# -*- coding: utf-8 -*-
# pylint: disable=redefined-outer-name,unused-argument
import asyncio
import hmac
import inspect
import mimetypes
import os
import sys
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..__version__ import __version__
from ..backup import BackupManager
from ..backup._utils.safe_swap import cleanup_startup_restore_artifacts
from ..config import load_config  # pylint: disable=no-name-in-module
from ..config.utils import get_config_path, read_last_api
from ..constant import (
    CORS_ORIGINS,
    DOCS_ENABLED,
    LOG_LEVEL_ENV,
    PROJECT_NAME,
    WORKING_DIR,
)
from ..envs import load_envs_into_environ
from ..local_models.manager import LocalModelManager
from ..providers.provider_manager import ProviderManager
from ..utils.io_utils import run_sync_io
from ..utils.logging import (
    LOG_FILE_PATH,
    add_project_file_handler,
    setup_logger,
)
from ..utils.startup_display import AgentStartupDisplay
from ..utils.system_info import summarize_python_environment
from .auth import (
    AuthMiddleware,
    RuntimeBoundaryMiddleware,
    auto_register_from_env,
    check_proxy_config_sanity,
)
from .exception_handlers import register_exception_handlers
from .migration import (
    ensure_default_agent_exists,
    ensure_qa_agent_exists,
    migrate_legacy_skills_to_skill_pool,
    migrate_legacy_workspace_to_default_agent,
)
from .routers import create_agent_scoped_router
from .routers import router as api_router
from .routers.agent_scoped import AgentContextMiddleware
from .routers.approval import router as approval_router
from .routers.openai_compat import router as openai_compat_router
from .routers.claude_compat import router as claude_compat_router
from .routers.coding_mode import router as coding_mode_router
from .routers.healthz import router as healthz_router
from .routers.loops import router as loops_router
from .routers.tool_calls import router as tool_calls_router
from .routers.voice import voice_router

# Apply log level on load so reload child process gets same level as CLI.
logger = setup_logger(os.environ.get(LOG_LEVEL_ENV, "info"))

# Ensure static assets are served with browser-compatible MIME types across
# platforms (notably Windows may miss .js/.mjs mappings).
mimetypes.init()
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("image/svg+xml", ".svg")

# Load persisted env vars into os.environ at module import time
# so they are available before the lifespan starts.
load_envs_into_environ()


async def _sync_scroll_history_on_startup() -> None:
    """Run the composed legacy-history migration outside the event loop."""
    try:
        from ..agents.context.scroll.sync import sync_all_scroll_agents

        await run_sync_io(sync_all_scroll_agents)
    except Exception:  # noqa: BLE001 - session sync must never block startup
        logger.warning("session-sync: import/launch failed", exc_info=True)


async def _browser_idle_watchdog(kernel: Any, interval: float) -> None:
    """Periodically reclaim idle browser workers for this app process."""
    while True:
        await asyncio.sleep(interval)
        try:
            await kernel.discard_idle_workers()
            await kernel.sweep_idle_sessions()
            await kernel.sweep_wire_spill()
        # intentional boundary: watchdog failures must not kill the app.
        except Exception:
            logger.warning("Browser idle watchdog failed", exc_info=True)


def _start_browser_runtime(app: FastAPI, kernel: Any, interval: float) -> None:
    """Attach browser worker housekeeping to this app's lifespan."""
    app.state.browser_kernel = kernel
    app.state.browser_watchdog = asyncio.create_task(
        _browser_idle_watchdog(kernel, interval),
    )


async def _stop_browser_runtime(app: FastAPI) -> None:
    """Cancel browser housekeeping and reclaim all browser workers."""
    browser_watchdog = getattr(app.state, "browser_watchdog", None)
    if browser_watchdog is not None:
        browser_watchdog.cancel()
        with suppress(asyncio.CancelledError):
            await browser_watchdog
    browser_kernel = getattr(app.state, "browser_kernel", None)
    if browser_kernel is not None:
        try:
            await browser_kernel.discard_all_workers()
        except Exception:
            logger.error("Error shutting down browser workers", exc_info=True)
    from ..browser.runtime.managed_playwright import (
        stop_managed_chromium_download,
    )

    await stop_managed_chromium_download()


@asynccontextmanager
async def lifespan(  # pylint: disable=too-many-statements,too-many-branches
    app: FastAPI,
):
    startup_start_time = time.time()
    add_project_file_handler(LOG_FILE_PATH)

    # ================================================================
    # Fast synchronous setup (target < 100ms)
    # Everything here must be lightweight so the server starts quickly.
    # ================================================================

    # anyio's default thread limiter is 40 tokens shared by EVERYTHING
    # that calls to_thread: agent background work (config/chat-log/memory
    # file IO across 30+ workspaces) plus every FileResponse chunk and
    # sync route. Under agent churn the console's static files queued
    # 8-20 s behind agent jobs. Give the shared pool real capacity.
    try:
        import anyio.to_thread

        anyio.to_thread.current_default_thread_limiter().total_tokens = int(
            os.environ.get("QWENPAW_THREADPOOL_TOKENS", "160"),
        )
    except Exception:
        logger.warning("could not raise anyio thread limiter", exc_info=True)

    try:
        cleanup_startup_restore_artifacts()
    except Exception as exc:
        message = (
            "QwenPaw startup failed because restore artifact cleanup did not "
            "complete. Another restore or cleanup may still be running, or "
            "a previous restore may need recovery before startup can safely "
            "read restored files."
        )
        logger.error(message, exc_info=True)
        raise RuntimeError(f"{message} Original error: {exc}") from exc

    auto_register_from_env()
    check_proxy_config_sanity()

    try:
        from ..utils.telemetry import (
            collect_and_upload_telemetry,
            has_telemetry_been_collected,
            is_telemetry_opted_out,
        )

        if not is_telemetry_opted_out(
            WORKING_DIR,
        ) and not has_telemetry_been_collected(WORKING_DIR):
            collect_and_upload_telemetry(WORKING_DIR)
    except Exception:
        logger.debug(
            "Telemetry collection skipped due to error",
            exc_info=True,
        )

    logger.debug("Checking for legacy config migration...")
    migrate_legacy_workspace_to_default_agent()
    ensure_default_agent_exists()
    migrate_legacy_skills_to_skill_pool()
    ensure_qa_agent_exists()

    # Migrate old conversations from sessions/*.json into each scroll agent's
    # history.db, so chats from before scroll existed stay recallable. This is
    # a one-off backfill, not core startup work: if it fails, we log and keep
    # booting — that agent just won't have its old chats imported (scroll still
    # records new turns normally). The import sits inside the try for the same
    # reason — even a failed import must not block init.
    #
    # Note: being pure backfill, this could later run asynchronously (off the
    # boot path) to speed up startup.
    await _sync_scroll_history_on_startup()

    # Provider initialization scans and may migrate persisted configuration.
    provider_manager = await asyncio.to_thread(ProviderManager.get_instance)
    local_model_manager = await asyncio.to_thread(
        LocalModelManager.get_instance,
    )

    # --- AppServiceManager + WorkspaceRegistry ---
    app_services = None
    workspace_registry = None
    try:
        from .app_services import AppServiceManager
        from .workspace_registry import WorkspaceRegistry

        app_services = AppServiceManager()
        await app_services.start()
        app.state.app_services = app_services

        workspace_registry = WorkspaceRegistry(
            app_services=app_services,
        )
        app.state.workspace_registry = workspace_registry
        logger.debug("Runtime infrastructure initialized")

        # --- @api_action auto-registration ---
        _api_action_command_specs: list[Any] = []
        try:
            from ..api_action import ManagerRegistry
            from ._api_action_routes import (
                collect_slash_specs_from_api_actions,
                register_http_routes,
            )
            from .crons.manager import CronManager

            manager_registry = ManagerRegistry()

            def _get_default_cron_mgr(app_inst: Any) -> Any:
                mam = getattr(app_inst.state, "multi_agent_manager", None)
                if mam is None:
                    return None
                # pylint: disable-next=protected-access
                ws = mam._workspaces.get("default")
                return getattr(ws, "cron_manager", None) if ws else None

            manager_registry.register(CronManager, _get_default_cron_mgr)
            app.state.manager_registry = manager_registry

            n_routes = register_http_routes(app, manager_registry)
            logger.debug("Auto-registered %d HTTP routes", n_routes)

            _api_action_command_specs.extend(
                collect_slash_specs_from_api_actions(manager_registry),
            )
            logger.debug(
                "Collected %d slash specs from @api_action",
                len(_api_action_command_specs),
            )
        except Exception:
            logger.debug(
                "@api_action auto-registration skipped",
                exc_info=True,
            )

        # --- HITL slash commands ---
        try:
            from .app_services._builtin_tool_commands import (
                build_tool_command_specs,
            )

            _api_action_command_specs.extend(
                build_tool_command_specs(app_services.tool_coordinator),
            )
            logger.debug("HITL tool commands registered")
        except Exception:
            logger.debug(
                "HITL tool command registration skipped",
                exc_info=True,
            )

        # --- Use shared bootstrap factory ---
        from .workspace.bootstrap_factory import WorkspaceBootstrapFactory

        factory_kwargs = WorkspaceBootstrapFactory.build_bootstrap_kwargs(
            app_services,
            extra_command_specs=(
                _api_action_command_specs
                if _api_action_command_specs
                else None
            ),
        )
        # Merge factory output into workspace_registry._bootstrap_kwargs
        for key, value in factory_kwargs.items():
            # pylint: disable-next=protected-access
            workspace_registry._bootstrap_kwargs[key] = value

        # Warm descriptor-driven caches off the event loop so the first
        # /tools or agent-config path does not pay full import cost inline.
        def _warm_descriptor_caches() -> None:
            from ..config.config import _default_builtin_tools
            from ..governance.policy import get_default_user_rules
            from ..governance.tool_registry import DEFAULT_REGISTRY

            DEFAULT_REGISTRY.get_all_tool_names()
            _default_builtin_tools()
            get_default_user_rules()

        try:
            await asyncio.to_thread(_warm_descriptor_caches)
        except Exception:
            logger.debug(
                "Descriptor cache warm-up skipped",
                exc_info=True,
            )

    except Exception:
        logger.debug(
            "Runtime infrastructure init skipped",
            exc_info=True,
        )

    backup_manager = BackupManager()

    # Start token usage manager background tasks
    logger.debug("Starting TokenUsageManager background tasks...")
    from ..token_usage import get_token_usage_manager

    token_usage_manager = get_token_usage_manager()
    token_usage_manager.start(flush_interval=10)

    # Expose to endpoints (must be set before first request arrives).
    # WorkspaceRegistry IS-A MultiAgentManager — backward compat for
    # routers / agent_context that read app.state.multi_agent_manager.
    app.state.multi_agent_manager = workspace_registry
    # Publish the live manager so tool code that runs outside an HTTP
    # request (e.g. agent tools, proactive triggers) can reach the
    # SAME instance as request-bound routers — instead of newing up a
    # fresh empty manager each call and spawning duplicate workspaces.
    if workspace_registry is not None:
        from .multi_agent_manager import register_multi_agent_manager

        register_multi_agent_manager(workspace_registry)
    app.state.provider_manager = provider_manager
    app.state.local_model_manager = local_model_manager
    app.state.backup_manager = backup_manager
    app.state.plugin_loader = None
    app.state.plugin_registry = None
    # Media server starts in _background_startup; placeholder so endpoints
    # that inspect app.state.media_server before the background task runs
    # don't AttributeError.
    app.state.media_server = None

    async def _get_agent_by_id(agent_id: str = None):
        """Get agent instance by ID, or active agent if not specified."""
        if agent_id is None:
            config = load_config(get_config_path())
            agent_id = config.agents.active_agent or "default"
        return await workspace_registry.get_agent(agent_id)

    app.state.get_agent_by_id = _get_agent_by_id

    app.state.startup_ready = asyncio.Event()
    app.state.startup_time = startup_start_time
    from ..browser.execution.kernel import get_default_kernel_manager

    browser_config = load_config(get_config_path()).browser
    _start_browser_runtime(
        app,
        get_default_kernel_manager(),
        max(0.1, browser_config.idle_ttl_seconds),
    )
    try:
        from ..browser.control_link.chrome.ws_handler import prime_bridge_token

        prime_bridge_token()
    except Exception:
        logger.warning("Bridge token priming failed", exc_info=True)

    fast_elapsed = time.time() - startup_start_time
    logger.info(
        f"Server ready in {fast_elapsed:.3f}s (agents loading in background)",
    )

    # ================================================================
    # Background heavy initialization
    # Agents, plugins, and services start in a background task so the
    # server can begin accepting HTTP requests immediately.
    # First API requests that need an agent will await its readiness
    # via MultiAgentManager.get_agent() lazy-loading / event wait.
    # ================================================================

    startup_display = AgentStartupDisplay(read_last_api()).start()

    async def _background_startup():  # pylint: disable=too-many-statements
        try:
            # ---- Plugin System (phase 1: startup-critical plugins) ----
            # Channel and memory plugins must register before agents start.
            logger.debug("Initializing plugin system...")

            from ..config.utils import get_plugins_dir
            from ..plugins.loader import PluginLoader
            from ..plugins.runtime import RuntimeHelpers

            # PawApps install into the plugins dir alongside other plugins
            # and load through the same pipeline as 'app'-type plugins
            # (plugin.json carrying meta.pawapp); surfaced only in the App
            # Center, hidden from the sidebar.
            plugin_dirs = [get_plugins_dir()]

            plugin_loader = PluginLoader(plugin_dirs)

            plugin_loader.registry.set_plugin_http_app(app)

            config = load_config(get_config_path())
            plugin_configs = (
                config.plugins if hasattr(config, "plugins") else {}
            )
            logger.debug(
                f"Loading plugins with {len(plugin_configs)} config(s)",
            )

            # Phase 1: load startup-critical plugins before agents start
            await plugin_loader.load_all_plugins(
                configs=plugin_configs,
                types=["channel", "memory"],
            )
            logger.debug("Phase 1: channel and memory plugins loaded")

            def _mark_core_agents_ready(_results: dict[str, bool]) -> None:
                """Publish readiness after the core agent phase."""
                core_elapsed = time.time() - startup_start_time
                startup_display.mark_core_ready(core_elapsed)
                app.state.startup_ready.set()

            startup_results = (
                await workspace_registry.start_all_configured_agents(
                    on_core_ready=_mark_core_agents_ready,
                    startup_display=startup_display,
                )
            )
            if startup_results.get("default") is False:
                startup_display.mark_failed(
                    "Default agent failed to start",
                )
            elif app.state.startup_ready.is_set():
                startup_display.mark_finalizing()

            # --- Global media server (process-level, shared across agents) ---
            try:
                config_ms = load_config(get_config_path())
                if config_ms.media_server.enabled:
                    from .media_server import MediaServer
                    from urllib.parse import urlparse

                    ms_cfg = config_ms.media_server
                    parsed = urlparse(ms_cfg.server_url or "")
                    _media_server = MediaServer(
                        host=parsed.hostname or "127.0.0.1",
                        port=parsed.port or 8089,
                        secret=ms_cfg.media_secret,
                        allowed_dirs=list(ms_cfg.allowed_dirs),
                        max_size_mb=ms_cfg.max_size_mb,
                        tunnel_domain=ms_cfg.tunnel_domain,
                        tunnel_mode=ms_cfg.tunnel_mode,
                        named_tunnel_name=ms_cfg.named_tunnel_name,
                        named_tunnel_hostname=(ms_cfg.named_tunnel_hostname),
                        named_tunnel_config_file=(
                            ms_cfg.named_tunnel_config_file
                        ),
                    )
                    await _media_server.start()
                    app.state.media_server = _media_server
                    logger.info("Global media server started")
            except Exception as _ms_exc:
                logger.error(
                    "Failed to start media server: %s",
                    _ms_exc,
                    exc_info=True,
                )

            provider_manager.start_local_model_resume(local_model_manager)
            startup_provider_ids = provider_manager.startup_sync_provider_ids()
            asyncio.create_task(
                provider_manager.sync_startup_provider_models(
                    startup_provider_ids,
                ),
                name="qwenpaw-provider-model-sync",
            )
            asyncio.create_task(
                provider_manager.sync_remote_catalogs(),
                name="qwenpaw-provider-catalog-sync",
            )

            # Phase 2: load remaining plugins (channel plugins already
            # loaded — load_plugin skips them automatically)
            loaded_plugins = await plugin_loader.load_all_plugins(
                configs=plugin_configs,
            )
            logger.debug(f"Loaded {len(loaded_plugins)} plugin(s)")

            runtime_helpers = RuntimeHelpers(
                provider_manager=provider_manager,
            )
            plugin_loader.registry.set_runtime_helpers(runtime_helpers)
            plugin_loader.registry.set_workspace_manager(
                workspace_registry,
            )

            for (
                provider_id,
                provider_reg,
            ) in plugin_loader.registry.get_all_providers().items():
                await provider_manager.register_plugin_provider_async(
                    provider_id=provider_id,
                    provider_class=provider_reg.provider_class,
                    label=provider_reg.label,
                    base_url=provider_reg.base_url,
                    metadata=provider_reg.metadata,
                )
                logger.debug(
                    f"Registered plugin provider: {provider_id}",
                )

            app.state.plugin_loader = plugin_loader
            app.state.plugin_registry = plugin_loader.registry

            # ---- Plugin Control Commands ----
            logger.debug("Registering plugin control commands...")
            from qwenpaw.runtime.commands.control import register_command

            from ..app.channels.command_registry import CommandRegistry

            command_registry = CommandRegistry()

            control_commands = plugin_loader.registry.get_control_commands()
            for cmd_reg in control_commands:
                try:
                    register_command(cmd_reg.handler)

                    command_registry.register_command(
                        f"/{cmd_reg.handler.command_name}",
                        priority_level=cmd_reg.priority_level,
                    )

                    logger.debug(
                        f"Registered plugin control command: "
                        f"/{cmd_reg.handler.command_name} "
                        f"from plugin '{cmd_reg.plugin_id}' (priority"
                        f"={cmd_reg.priority_level})",
                    )
                except Exception as e:
                    logger.error(
                        f"✗ Failed to register control command "
                        f"'{cmd_reg.handler.command_name}' "
                        f"from plugin '{cmd_reg.plugin_id}': {e}",
                        exc_info=True,
                    )

            # ---- Startup Hooks ----
            logger.debug("Executing plugin startup hooks...")
            startup_hooks = plugin_loader.registry.get_startup_hooks()
            for hook in startup_hooks:
                try:
                    logger.debug(
                        f"Executing startup hook '{hook.hook_name}' "
                        f"from plugin '{hook.plugin_id}' "
                        f"(priority={hook.priority})",
                    )

                    result = hook.callback()
                    if inspect.iscoroutine(
                        result,
                    ) or inspect.isawaitable(result):
                        await result

                    logger.debug(
                        f"Completed startup hook '{hook.hook_name}' "
                        f"from plugin '{hook.plugin_id}'",
                    )
                except Exception as e:
                    logger.error(
                        f"✗ Failed to execute startup hook "
                        f"'{hook.hook_name}' "
                        f"from plugin '{hook.plugin_id}': {e}",
                        exc_info=True,
                    )

            # ---- Approval Service ----
            try:
                default_agent = await workspace_registry.get_agent(
                    "default",
                )
                if default_agent.channel_manager:
                    from .approvals import get_approval_service

                    get_approval_service().set_channel_manager(
                        default_agent.channel_manager,
                    )
            except Exception as e:
                logger.warning(f"Approval service setup skipped: {e}")

            # ---- Skill Pool builtin update + workspace auto-sync ----
            try:
                from ..agents.skill_system import run_pool_automation_pipeline
                from .routers.skills import post_pool_automation_inbox

                result = await asyncio.to_thread(
                    run_pool_automation_pipeline,
                )
                await post_pool_automation_inbox(result)
            except Exception:
                logger.warning(
                    "Skill Pool automation skipped on startup",
                    exc_info=True,
                )

            startup_elapsed = time.time() - startup_start_time
            logger.info(
                "Background startup completed in "
                f"{startup_elapsed:.3f} seconds",
            )
            if app.state.startup_ready.is_set():
                startup_display.complete(startup_elapsed)

        except Exception:
            logger.error(
                "Background startup encountered an error",
                exc_info=True,
            )

    _bg_task = asyncio.create_task(_background_startup())

    # ---- Claude OAuth keepalive ----
    # Started outside _background_startup so a failure in any earlier
    # startup step can't silently skip it.  Refresh tokens expire on
    # *idleness*, so without a heartbeat the chain dies whenever nothing
    # routes to claude-opus for long enough (2026-07-26 → 2026-08-08).
    from ..providers.claude_auth import start_keepalive

    _claude_keepalive_task = start_keepalive()

    # ================================================================
    # Shutdown diagnostic — triggered by SIGTERM *before* uvicorn
    # starts waiting for in-flight HTTP requests.  Without this, a
    # hung agent-reply SSE stream (observed 2026-04-24 during a
    # sticker-send retry loop) can make uvicorn wait the full
    # ``TimeoutStopSec`` (90s on the systemd unit) without firing
    # the FastAPI lifespan ``finally`` at all — result: no
    # ``shutdown_all_runners``, session saves never flush, SIGKILL
    # hits and every ``.json`` being mid-write loses its primary
    # rename window.  This handler at least logs that the shutdown
    # arrived + starts a deadman timer that force-logs stuck
    # asyncio tasks before systemd escalates.
    import signal as _signal

    def _log_shutdown_signal(signum, frame):
        logger.warning(
            "SIGNAL %s received — beginning shutdown diagnostic.  "
            "If you don't see 'Draining in-flight queries...' within "
            "20s, uvicorn is still waiting on an HTTP request.",
            _signal.Signals(signum).name,
        )
        # Dump asyncio task state for diagnosis.  Running this in
        # a signal handler is safe because ``asyncio.all_tasks()``
        # doesn't mutate loop state.
        try:
            loop = asyncio.get_event_loop()
            tasks = [t for t in asyncio.all_tasks(loop) if not t.done()]
            logger.warning(
                "shutdown-diag: %d asyncio tasks still running",
                len(tasks),
            )
            for t in tasks[:20]:
                logger.warning(
                    "shutdown-diag: task=%s coro=%s",
                    t.get_name(),
                    getattr(t.get_coro(), "__qualname__", "?"),
                )
        except Exception as e:
            logger.warning("shutdown-diag: task dump failed: %s", e)

    # Register for SIGTERM + SIGINT; the uvicorn signal handlers
    # will still fire after ours because Python chains.  Use the
    # default-handler pattern rather than asyncio to avoid racing
    # with uvicorn's own asyncio-level handler install.
    try:
        for _sig in (_signal.SIGTERM, _signal.SIGINT):
            _prev = _signal.getsignal(_sig)

            def _make_handler(prev):
                def _h(signum, frame):
                    _log_shutdown_signal(signum, frame)
                    if callable(prev):
                        try:
                            prev(signum, frame)
                        except Exception:
                            pass

                return _h

            _signal.signal(_sig, _make_handler(_prev))
    except Exception as e:
        logger.warning("Could not install shutdown diagnostic handler: %s", e)

    try:
        yield
    finally:
        logger.info(
            "Lifespan shutdown finally-block entered at %s",
            time.time(),
        )
        # Cancel background startup if still in progress
        if not _bg_task.done():
            _bg_task.cancel()
            with suppress(asyncio.CancelledError):
                await _bg_task

        if not _claude_keepalive_task.done():
            _claude_keepalive_task.cancel()
            with suppress(asyncio.CancelledError):
                await _claude_keepalive_task

        logger.info("Stopping BackupManager...")
        await backup_manager.shutdown()

        await _stop_browser_runtime(app)
        from ..agents.tools import shutdown_browser_runtime

        await shutdown_browser_runtime()
        # ==================== Execute Shutdown Hooks ====================
        plugin_registry = getattr(app.state, "plugin_registry", None)
        if plugin_registry is not None:
            logger.info("Executing plugin shutdown hooks...")
            shutdown_hooks = plugin_registry.get_shutdown_hooks()
            for hook in shutdown_hooks:
                try:
                    logger.info(
                        f"Executing shutdown hook '{hook.hook_name}' "
                        f"from plugin '{hook.plugin_id}' (priority"
                        f"={hook.priority})",
                    )

                    result = hook.callback()
                    if inspect.iscoroutine(result) or inspect.isawaitable(
                        result,
                    ):
                        await result

                    logger.info(
                        f"✓ Completed shutdown hook '{hook.hook_name}' "
                        f"from plugin '{hook.plugin_id}'",
                    )
                except Exception as e:
                    logger.error(
                        f"✗ Failed to execute shutdown hook "
                        f"'{hook.hook_name}' "
                        f"from plugin '{hook.plugin_id}': {e}",
                        exc_info=True,
                    )

        local_model_mgr = getattr(app.state, "local_model_manager", None)
        if local_model_mgr is not None:
            logger.info("Stopping local model server...")
            try:
                await local_model_mgr.shutdown_server()
            except Exception as exc:
                logger.error(
                    "Error shutting down local model server gracefully: %s",
                    exc,
                )
                with suppress(OSError, RuntimeError, ValueError):
                    local_model_mgr.shutdown_server_sync()

        # Stop global media server
        _ms = getattr(app.state, "media_server", None)
        if _ms is not None:
            logger.info("Stopping global media server...")
            try:
                await _ms.stop()
            except Exception as exc:
                logger.error("Error stopping media server: %s", exc)

        # Stop AppServiceManager (ToolCoordinator shutdown, etc.)
        _app_svc = getattr(app.state, "app_services", None)
        if _app_svc is not None:
            try:
                await _app_svc.stop()
            except Exception as e:
                logger.error(f"Error stopping AppServiceManager: {e}")

        # Drain in-flight queries FIRST so each query_handler's
        # finally-block save fires before workspaces tear down — the
        # empty shutdown_handler used to miss this entire window,
        # causing systemd restart to drop the last turn of whatever
        # reply was running (see ``Runner.shutdown_handler`` /
        # ``MultiAgentManager.shutdown_all_runners``).
        multi_agent_mgr = getattr(app.state, "multi_agent_manager", None)
        if multi_agent_mgr is not None:
            try:
                await multi_agent_mgr.shutdown_all_runners(timeout=30.0)
            except Exception as e:
                logger.error(f"Error draining runners on shutdown: {e}")

        # Stop multi-agent manager (stops all agents and their components)
        if multi_agent_mgr is not None:
            logger.info("Stopping MultiAgentManager...")
            try:
                await multi_agent_mgr.stop_all()
            except Exception as e:
                logger.error(f"Error stopping MultiAgentManager: {e}")

        # These three cleanup tasks are independent; run in parallel.
        from ..agents.skill_system.hub import aclose_hub_client

        async def _stop_token_usage():
            logger.info("Stopping TokenUsageManager...")
            try:
                await token_usage_manager.stop()
            except Exception as e:
                logger.error(
                    f"Error stopping TokenUsageManager: {e}",
                )

        async def _close_hub():
            try:
                await aclose_hub_client()
            except Exception as e:
                logger.error(
                    f"Error closing skills hub HTTP client: {e}",
                )

        await asyncio.gather(
            _stop_token_usage(),
            _close_hub(),
        )

        # Destroy Windows sandbox artifacts (user accounts, profiles, ACLs,
        # firewall rules). Runs in a thread because it invokes subprocess
        # calls (takeown, icacls, net user, powershell) that may block.
        if sys.platform == "win32":
            try:
                from ..sandbox import shutdown_all_sandboxes

                logger.info("Cleaning up Windows sandbox artifacts...")
                await asyncio.to_thread(shutdown_all_sandboxes)
                logger.info("Windows sandbox cleanup complete.")
            except Exception as e:
                logger.error(f"Error during sandbox cleanup: {e}")

        logger.info("Application shutdown complete")
        startup_display.stop()


app = FastAPI(
    lifespan=lifespan,
    docs_url="/docs" if DOCS_ENABLED else None,
    redoc_url="/redoc" if DOCS_ENABLED else None,
    openapi_url="/openapi.json" if DOCS_ENABLED else None,
)
register_exception_handlers(app)

# Add agent context middleware for agent-scoped routes
app.add_middleware(AgentContextMiddleware)

app.add_middleware(AuthMiddleware)
app.add_middleware(RuntimeBoundaryMiddleware)

# Apply CORS middleware if CORS_ORIGINS is set
if CORS_ORIGINS:
    origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )


_CONSOLE_STATIC_ENV = "QWENPAW_CONSOLE_STATIC_DIR"


def _resolve_console_static_dir() -> str:
    from ..constant import EnvVarLoader

    static_dir = EnvVarLoader.get_str(_CONSOLE_STATIC_ENV)
    if static_dir:
        return static_dir
    # Shipped dist lives in the package as static data
    pkg_dir = Path(__file__).resolve().parent.parent
    candidate = pkg_dir / "console"
    if candidate.is_dir() and (candidate / "index.html").exists():
        return str(candidate)

    # Fallback to repo data
    repo_dir = pkg_dir.parent.parent
    candidate = repo_dir / "console" / "dist"
    if candidate.is_dir() and (candidate / "index.html").exists():
        return str(candidate)

    # Fallback to cwd data
    cwd = Path(os.getcwd())
    for subdir in ("console/dist", "console_dist"):
        candidate = cwd / subdir
        if candidate.is_dir() and (candidate / "index.html").exists():
            return str(candidate)

    fallback = cwd / "console" / "dist"
    logger.warning(
        f"Console static directory not found. Falling back to '{fallback}'.",
    )
    return str(fallback)


_CONSOLE_STATIC_DIR = _resolve_console_static_dir()
_CONSOLE_INDEX = (
    Path(_CONSOLE_STATIC_DIR) / "index.html" if _CONSOLE_STATIC_DIR else None
)
logger.info(f"STATIC_DIR: {_CONSOLE_STATIC_DIR}")

# The SPA entry (index.html) must never be cached: it references content-hashed
# JS/CSS bundles, so a stale cached index.html would keep pointing the WebView
# at old asset hashes after a rebuild (see desktop dev cache issue). The hashed
# assets under /assets remain safely cacheable because their name changes with
# their content.
_INDEX_NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    # Pragma/Expires cover legacy proxies and older WebView caches that do not
    # honor Cache-Control on their own.
    "Pragma": "no-cache",
    "Expires": "0",
}


@app.get("/")
async def read_root():
    if _CONSOLE_INDEX and _CONSOLE_INDEX.exists():
        return FileResponse(_CONSOLE_INDEX, headers=_INDEX_NO_CACHE_HEADERS)
    return {
        "message": (
            f"{PROJECT_NAME} web console is not available. "
            "If you installed the project from source code, please run "
            "`npm ci && npm run build` in the `console/` "
            f"directory, and restart {PROJECT_NAME} to enable the "
            "web console."
        ),
    }


@app.get("/api/version")
def get_version():
    """Return the current application version (public-safe payload)."""
    return {
        "version": __version__,
    }


@app.get("/api/doctor/runtime")
def get_doctor_runtime():
    """Return server runtime diagnostics for authenticated troubleshooting."""
    return {
        "python_executable": sys.executable,
        "python_environment": summarize_python_environment(),
    }


@app.post("/api/desktop/shutdown")
async def post_desktop_shutdown(
    x_qwenpaw_desktop_shutdown_token: str | None = Header(default=None),
):
    """Gracefully stop the desktop sidecar before the Tauri app exits.

    The Tauri shell calls this on quit so uvicorn performs a normal shutdown
    (running the lifespan ``finally`` block that flushes memory/index) instead
    of being force-killed. Only available when running as the desktop sidecar.
    """
    from ..tauri.env import DESKTOP_APP_ENV, DESKTOP_SHUTDOWN_TOKEN_ENV

    expected_token = os.environ.get(DESKTOP_SHUTDOWN_TOKEN_ENV)
    if (
        os.environ.get(DESKTOP_APP_ENV) != "1"
        or not expected_token
        or x_qwenpaw_desktop_shutdown_token is None
        or not hmac.compare_digest(
            x_qwenpaw_desktop_shutdown_token,
            expected_token,
        )
    ):
        raise HTTPException(status_code=404, detail="Not Found")

    server = getattr(app.state, "uvicorn_server", None)
    if server is None:
        raise HTTPException(
            status_code=503,
            detail="Desktop backend is not ready",
        )

    server.should_exit = True
    return {"ok": True}


app.include_router(api_router, prefix="/api")

# These registrations require the fully constructed application instance.
# pylint: disable-next=wrong-import-position,wrong-import-order
from qwenpaw.browser.control_link import (  # noqa: E402
    register_builtin_control_links,
)

# pylint: disable-next=wrong-import-position,wrong-import-order
from qwenpaw.browser.control_link.chrome.ws_handler import (  # noqa: E402
    ws_router as browser_chrome_ws_router,
)

# pylint: disable-next=wrong-import-position,wrong-import-order
from qwenpaw.browser.control_link.chrome.observe import (  # noqa: E402
    status_router as browser_chrome_status_router,
)

app.include_router(browser_chrome_ws_router, prefix="/api")
app.include_router(browser_chrome_status_router, prefix="/api")
register_builtin_control_links()

app.include_router(healthz_router, prefix="/api")

app.include_router(tool_calls_router, prefix="/api")

# Approval router: /api/approval/approve, /api/approval/deny, etc.
app.include_router(approval_router, prefix="/api")

# OpenAI-compatible chat-completions shim backed by Codex OAuth.
# Mounted at root /v1/... (NOT under /api/) so any consumer that
# expects a stock OpenAI base_url just sets ``http://host:8088/v1``.
app.include_router(openai_compat_router)

# Anthropic-native /v1/messages shim backed by Claude Code OAuth.
# Mounted at root /anthropic/v1/... so consumers that speak the
# Anthropic API can set ``base_url=http://host:8088/anthropic``.
# Pure passthrough — cache_control / thinking / tools preserved.
app.include_router(claude_compat_router)

# Coding Mode router: /api/coding-mode
app.include_router(coding_mode_router, prefix="/api")

# Loops router: /api/loops
app.include_router(loops_router, prefix="/api")

# Agent-scoped router: /api/agents/{agentId}/chats, etc.
agent_scoped_router = create_agent_scoped_router()
app.include_router(agent_scoped_router, prefix="/api")

# Voice channel: Twilio-facing endpoints at root level (not under /api/).
# POST /voice/incoming, WS /voice/ws, POST /voice/status-callback
app.include_router(voice_router, tags=["voice"])


# Console static files and SPA fallback
# Register these AFTER API routes to ensure proper routing priority
if os.path.isdir(_CONSOLE_STATIC_DIR):
    _console_path = Path(_CONSOLE_STATIC_DIR)

    def _serve_console_index():
        if _CONSOLE_INDEX and _CONSOLE_INDEX.exists():
            return FileResponse(
                _CONSOLE_INDEX,
                headers=_INDEX_NO_CACHE_HEADERS,
            )

        raise HTTPException(status_code=404, detail="Not Found")

    _assets_dir = _console_path / "assets"
    if _assets_dir.is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=str(_assets_dir)),
            name="assets",
        )

    @app.get("/console")
    @app.get("/console/")
    @app.get("/console/{full_path:path}")
    async def _console_spa_alias(full_path: str = ""):
        _ = full_path
        return _serve_console_index()

    # SPA fallback: catch-all route for frontend routing
    # Must be registered AFTER all API routes to avoid conflicts
    @app.get(
        "/{full_path:path}",
        name="qwenpaw_console_spa_catchall",
    )
    async def _console_spa(full_path: str):
        # Prevent catching common system/special paths
        if full_path in ("docs", "redoc", "openapi.json"):
            raise HTTPException(status_code=404, detail="Not Found")
        # Skip API routes (should already be matched due to registration order)
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Not Found")

        # Serve static files from the console build directory (e.g. logo SVGs,
        # favicons, images placed in public/).  Only serve regular files whose
        # path does not escape the console directory.
        if full_path and ".." not in full_path:
            # Security: Reject absolute paths to prevent path traversal bypass
            if not Path(full_path).is_absolute():
                static_file = _console_path / full_path
                if static_file.is_file():
                    return FileResponse(static_file)

        return _serve_console_index()
