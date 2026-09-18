# -*- coding: utf-8 -*-
"""MultiAgentManager: Manages multiple agent workspaces with lazy loading.

Provides centralized management for multiple Workspace objects,
including lazy loading, lifecycle management, and hot reloading.
"""

import asyncio
import enum
import logging
import os
import time
from typing import Any, Callable, Dict, Set

from qwenpaw.exceptions import (
    ConfigurationException,
)

from .agent_startup import (
    AgentStartupStatus,
)
from .workspace import Workspace
from ..constant import (
    BUILTIN_QA_AGENT_ID,
    CUSTOM_AGENT_STARTUP_CONCURRENCY,
)
from ..config.utils import load_config
from ..utils.io_utils import run_async_to_completion
from ..utils.logging import sanitize_log_value
from ..utils.startup_display import AgentStartupDisplay

logger = logging.getLogger(__name__)

_OLD_WORKSPACE_TASK_WAIT_SECONDS = 60.0
_OLD_WORKSPACE_TASK_MAX_WAIT_ROUNDS = 24 * 60


class ReloadResult(str, enum.Enum):
    """Outcome of :meth:`MultiAgentManager.reload_agent`.

    Subclasses ``str`` so legacy truthiness checks keep working:
    ``RELOADED`` → truthy, ``NOT_RUNNING`` / ``SKIPPED_COOLDOWN`` → falsy.
    """

    RELOADED = "reloaded"
    NOT_RUNNING = "not_running"
    SKIPPED_COOLDOWN = "skipped_cooldown"

    def __bool__(self) -> bool:
        return self is ReloadResult.RELOADED


# Process-scoped reference to the live MultiAgentManager.  Set once
# at app startup (see ``_app.py``) so tool code that runs outside an
# HTTP request — and therefore can't pull the manager from
# ``app.state.multi_agent_manager`` — can still reach the canonical
# instance via :func:`get_registered_multi_agent_manager`.
#
# Without this, callers like ``signal_sticker._get_signal_channel``
# and the proactive trigger were instantiating fresh ``MultiAgentManager``
# objects each invocation; each fresh instance had an empty ``self.agents``
# dict, so ``get_agent(agent_id)`` always took the "create new workspace"
# path — spawning a duplicate ``signal-cli`` daemon every tool call and
# producing the lock-contention storm we kept hitting.
_REGISTERED_MANAGER: "MultiAgentManager | None" = None


def register_multi_agent_manager(manager: "MultiAgentManager") -> None:
    """Publish ``manager`` as the canonical process-wide instance."""
    global _REGISTERED_MANAGER
    _REGISTERED_MANAGER = manager


def get_registered_multi_agent_manager() -> "MultiAgentManager | None":
    """Return the registered live MultiAgentManager, or ``None`` if
    no app has registered yet (e.g. during unit tests)."""
    return _REGISTERED_MANAGER


def _cooldown_seconds_from_env(default: float = 30.0) -> float:
    """Read reload cooldown from ``COPAW_RELOAD_COOLDOWN_SECONDS`` env var."""
    raw = os.environ.get("COPAW_RELOAD_COOLDOWN_SECONDS", "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid COPAW_RELOAD_COOLDOWN_SECONDS=%r; using default %.1fs",
            raw,
            default,
        )
        return default
    return max(0.0, value)


class MultiAgentManager:
    """Manages multiple agent workspaces.

    Features:
    - Lazy loading: Workspaces are created only when first requested
    - Lifecycle management: Start, stop, reload workspaces
    - Thread-safe: Uses async lock for concurrent access
    - Hot reload: Reload individual workspaces without affecting others
    - Parallel startup: Multiple agents start concurrently via
      fine-grained locking (lock released during slow workspace init)

    Reload cooldown
    ---------------
    ``reload_agent`` skips a reload when another one completed within the
    last ``RELOAD_COOLDOWN_SECONDS`` seconds for the same agent. This is a
    back-stop against silent ``agent.json`` writer storms (e.g. from MCP
    tools, skills, or misbehaving routes). The skipped write is NOT lost —
    it will be picked up by the next eligible reload or by the per-agent
    ``AgentConfigWatcher`` which reloads channels/heartbeat/memory jobs
    independently on a 2 s poll.

    Override via env var ``COPAW_RELOAD_COOLDOWN_SECONDS`` (e.g. ``0`` to
    disable the guard during local development).
    """

    #: Minimum seconds between successive zero-downtime reloads of the same
    #: agent. Overridable via the ``COPAW_RELOAD_COOLDOWN_SECONDS`` env var.
    RELOAD_COOLDOWN_SECONDS: float = _cooldown_seconds_from_env()

    def __init__(self):
        """Initialize multi-agent manager."""
        self.agents: Dict[str, Workspace] = {}
        self._lock = asyncio.Lock()
        self._pending_starts: Dict[str, asyncio.Event] = {}
        self._agent_startup_statuses: Dict[str, AgentStartupStatus] = {}
        self._agent_startup_tasks: Dict[str, asyncio.Task[bool]] = {}
        self._custom_startup_semaphore = asyncio.Semaphore(
            CUSTOM_AGENT_STARTUP_CONCURRENCY,
        )
        self._cleanup_tasks: Set[asyncio.Task] = set()
        #: Old workspace instances still draining after a reload, per
        #: agent_id. A reloaded agent keeps its in-flight run on the OLD
        #: instance's tracker; ``/stop`` resolves the NEW instance, so
        #: without this the run is unreachable until its delayed cleanup
        #: (or a full restart). Retained here so
        #: :meth:`request_stop_session` can reach it. A list, not a set —
        #: Workspace identity is all we need and it avoids depending on
        #: the type being hashable.
        self._draining: Dict[str, list[Workspace]] = {}
        #: Wall-clock time of the last successful reload per agent_id.
        self._last_reload_at: Dict[str, float] = {}
        #: Counter: how many times the cooldown guard skipped a reload.
        #: Useful for detecting ongoing storms even when individual log
        #: lines get lost in the noise.
        self._reload_skip_count: Dict[str, int] = {}
        self._config_generations: Dict[str, int] = {}
        logger.debug("MultiAgentManager initialized")

    def note_agent_config_changed(self, agent_id: str) -> int:
        """Record that the agent's persisted configuration just changed.

        ``reload_agent`` captures this counter when it starts and aborts
        its swap when the counter moved while the replacement workspace
        was being built.  Without the guard, a zero-downtime rebuild
        that began before a config write could finish after it and
        re-install the pre-write snapshot -- readers would see a fresh
        PUT revert until the next reload landed.  Every config-writer
        path must bump: API writers via ``schedule_agent_reload``, disk
        writers via ``AgentConfigWatcher``.
        """
        value = self._config_generations.get(agent_id, 0) + 1
        self._config_generations[agent_id] = value
        return value

    def _create_workspace(
        self,
        agent_id: str,
        workspace_dir: str,
    ) -> Workspace:
        """Factory method for workspace creation.

        Overridden by WorkspaceRegistry.
        """
        return Workspace(agent_id=agent_id, workspace_dir=workspace_dir)

    @staticmethod
    async def _cleanup_failed_reload_candidate(
        candidate: Workspace,
        agent_id: str,
        original_error: BaseException,
    ) -> None:
        """Stop an uncommitted candidate before propagating its failure."""
        try:
            await run_async_to_completion(
                candidate.stop(final=True, preserve_reused=True),
            )
        except asyncio.CancelledError:
            # A later cancellation was delayed until stop() completed. Keep
            # the cancellation that originally aborted candidate startup.
            if not isinstance(original_error, asyncio.CancelledError):
                raise
        except BaseException:
            logger.warning(
                "Failed to clean up uncommitted workspace candidate "
                f"for {agent_id}",
                exc_info=True,
            )

    async def _prepare_reload_candidate(
        self,
        candidate: Workspace,
        agent_id: str,
        workspace_dir: str,
    ) -> dict:
        """Attach reusable state and fully start a reload candidate."""
        async with self._lock:
            old_instance = self.agents.get(agent_id)

        reusable = {}
        if old_instance:
            # TaskTracker is agent-scoped rather than workspace-scoped.
            candidate.set_task_tracker(old_instance.task_tracker)

            # pylint: disable=protected-access
            reusable = old_instance._service_manager.get_reusable_services()
            # pylint: enable=protected-access
            if reusable:
                await candidate.set_reusable_components(reusable)
                logger.info(
                    f"Set reusable components for {agent_id}: "
                    f"{list(reusable.keys())}",
                )

        await candidate.start()
        candidate.set_manager(self)
        await self._setup_workspace_plugins(candidate, str(workspace_dir))
        logger.info(f"New workspace instance started: {agent_id}")
        return reusable

    @staticmethod
    async def _discard_reload_candidate(
        candidate: Workspace,
        agent_id: str,
        reason: str,
    ) -> None:
        """Log and stop a candidate rejected before the atomic swap."""
        if reason == "removed":
            logger.warning(
                f"Agent {agent_id} was removed during reload, "
                "stopping new instance",
            )
        else:
            logger.info(
                f"Discarding stale reload for {agent_id}: "
                "configuration changed during rebuild",
            )
        await run_async_to_completion(
            candidate.stop(final=True, preserve_reused=True),
        )

    def get_loaded_agent(self, agent_id: str) -> Workspace | None:
        """Return an already loaded workspace without starting it."""
        return self.agents.get(agent_id)

    async def get_agent(self, agent_id: str) -> Workspace:
        """Get agent workspace by ID (lazy loading with dedup).

        If workspace doesn't exist in memory, it will be created and started.
        Multiple concurrent callers for the same agent_id are coordinated:
        the first caller creates the workspace while others wait.

        The lock is only held briefly for dict checks/mutations, not during
        the slow workspace startup, allowing parallel agent initialization.

        Args:
            agent_id: Agent ID to retrieve

        Returns:
            Workspace: The requested workspace instance

        Raises:
            ConfigurationException: If agent ID not found in configuration
        """
        await self._wait_for_scheduled_startup(agent_id)

        # Fast path: already loaded (no lock)
        if agent_id in self.agents:
            self._agent_startup_statuses[agent_id] = AgentStartupStatus.RUNNING
            logger.debug(
                f"Returning cached agent: {sanitize_log_value(agent_id)}",
            )
            return self.agents[agent_id]

        should_start = False
        event = None
        agent_ref = None

        async with self._lock:
            # Re-check under lock
            if agent_id in self.agents:
                logger.debug(
                    f"Returning cached agent: {sanitize_log_value(agent_id)}",
                )
                return self.agents[agent_id]

            if agent_id in self._pending_starts:
                # Another task is already starting this agent; wait for it
                event = self._pending_starts[agent_id]
            else:
                # We are the first caller — validate config and claim startup
                config = load_config()
                if agent_id not in config.agents.profiles:
                    raise ConfigurationException(
                        config_key="agent",
                        message=(
                            f"Agent '{agent_id}' not found in configuration. "
                            f"Available agents: "
                            f"{list(config.agents.profiles.keys())}"
                        ),
                    )
                agent_ref = config.agents.profiles[agent_id]
                event = asyncio.Event()
                self._pending_starts[agent_id] = event
                self._agent_startup_statuses[agent_id] = (
                    AgentStartupStatus.STARTING
                )
                should_start = True

        if not should_start:
            # Wait for the in-progress startup to finish
            await event.wait()
            if agent_id in self.agents:
                logger.debug(
                    f"Returning cached agent: {sanitize_log_value(agent_id)}",
                )
                return self.agents[agent_id]
            raise ConfigurationException(
                config_key="agent",
                message=f"Agent '{agent_id}' failed to initialize",
            )

        # We are the starter — create outside the lock for parallelism
        t0 = time.perf_counter()
        try:
            logger.debug(f"Creating new workspace: {agent_id}")
            instance = self._create_workspace(
                agent_id=agent_id,
                workspace_dir=agent_ref.workspace_dir,
            )
            await instance.start()
            instance.set_manager(self)

            async with self._lock:
                self.agents[agent_id] = instance

            elapsed = time.perf_counter() - t0
            logger.debug(
                "Workspace created and started: "
                f"{sanitize_log_value(agent_id)} "
                f"({elapsed:.3f}s)",
            )

            # Fire workspace_created hooks so plugins can provision
            # skills / config into the newly created workspace.
            await self._fire_workspace_created_hooks(
                {
                    "agent_id": agent_id,
                    "workspace_dir": str(agent_ref.workspace_dir),
                },
            )

            return instance
        except Exception as e:
            logger.error(
                f"Failed to start workspace {sanitize_log_value(agent_id)}: "
                f"{sanitize_log_value(e)}",
            )
            raise
        finally:
            # Always clean up pending state and signal waiters
            # This handles cancellation (CancelledError) and all other cases
            async with self._lock:
                self._pending_starts.pop(agent_id, None)
                if agent_id in self.agents:
                    self._agent_startup_statuses[agent_id] = (
                        AgentStartupStatus.RUNNING
                    )
                elif self._agent_startup_statuses.get(agent_id) == (
                    AgentStartupStatus.STARTING
                ):
                    self._agent_startup_statuses[agent_id] = (
                        AgentStartupStatus.FAILED
                    )
            event.set()

    @staticmethod
    async def _run_workspace_hooks(
        hooks: list,
        workspace_info: dict,
        hook_type: str,
    ) -> None:
        """Run sync or async workspace hooks with error isolation."""
        for hook in hooks:
            try:
                callback = hook.callback
                if asyncio.iscoroutinefunction(callback):
                    await callback(workspace_info)
                else:
                    result = await asyncio.to_thread(callback, workspace_info)
                    if asyncio.iscoroutine(result) or hasattr(
                        result,
                        "__await__",
                    ):
                        await result
            except Exception as exc:
                logger.error(
                    f"Error in {hook_type} hook "
                    f"'{hook.hook_name}' for plugin "
                    f"'{hook.plugin_id}': {exc}",
                    exc_info=True,
                )

    @classmethod
    async def _fire_workspace_created_hooks(cls, workspace_info: dict) -> None:
        """Invoke hooks registered for newly created workspaces."""
        try:
            from ..plugins.registry import PluginRegistry

            hooks = PluginRegistry().get_workspace_created_hooks()
        except Exception:
            # Plugin system not initialised yet — nothing to do.
            return

        await cls._run_workspace_hooks(
            hooks,
            workspace_info,
            "workspace_created",
        )

    @classmethod
    async def _setup_workspace_plugins(
        cls,
        workspace: Workspace,
        workspace_dir: str,
    ) -> None:
        """Install plugin-contributed in-memory state into a workspace."""
        try:
            from ..plugins.registry import PluginRegistry

            hooks = PluginRegistry().get_workspace_setup_hooks()
        except Exception:
            return

        workspace_info = {
            "agent_id": workspace.agent_id,
            "workspace_dir": workspace_dir,
            "workspace": workspace,
        }
        await cls._run_workspace_hooks(
            hooks,
            workspace_info,
            "workspace setup",
        )

    async def _graceful_stop_old_instance(
        self,
        old_instance: Workspace,
        agent_id: str,
        active_tasks: dict[str, asyncio.Future] | None = None,
    ) -> None:
        """Gracefully stop old instance after checking for active tasks.

        If active tasks exist, schedule delayed cleanup in background.
        Otherwise, stop immediately.

        Args:
            old_instance: The old workspace instance to stop
            agent_id: Agent ID for logging
            active_tasks: Fixed snapshot of tasks owned by the old workspace.
                When omitted, the method captures the snapshot itself.
        """
        if active_tasks is None:
            active_tasks = (
                await old_instance.task_tracker.snapshot_active_tasks(
                    owner=old_instance,
                )
            )

        if active_tasks:
            # Active tasks - schedule delayed cleanup in background
            logger.info(
                f"Old workspace instance has {len(active_tasks)} active "
                f"task(s): {list(active_tasks)}. "
                f"Scheduling delayed cleanup for "
                f"{agent_id}.",
            )

            # Retain the draining instance so /stop can reach a run that
            # is still executing on its (now-detached) tracker.
            _dr = self._draining.setdefault(agent_id, [])
            if old_instance not in _dr:
                _dr.append(old_instance)

            async def delayed_cleanup():
                """Wait for tasks to complete, then stop old instance."""
                try:
                    completed = False
                    for _ in range(_OLD_WORKSPACE_TASK_MAX_WAIT_ROUNDS):
                        completed = (
                            await old_instance.task_tracker.wait_tasks_done(
                                list(active_tasks.values()),
                                timeout=_OLD_WORKSPACE_TASK_WAIT_SECONDS,
                            )
                        )
                        if completed:
                            break
                        logger.warning(
                            f"Tasks are still active for old instance "
                            f"{agent_id}. Keeping it alive until they finish.",
                        )

                    if completed:
                        logger.info(
                            f"All tasks completed for old instance "
                            f"{agent_id}. Stopping now.",
                        )
                    else:
                        logger.error(
                            f"Tasks did not finish within 24 hours for old "
                            f"instance {agent_id}. Forcing cleanup to prevent "
                            f"a resource leak.",
                        )
                    await old_instance.stop(final=False)
                    logger.info(
                        f"Old workspace instance stopped: {agent_id}. "
                        f"Delayed cleanup completed.",
                    )
                except Exception as e:
                    logger.warning(
                        f"Error during delayed cleanup for {agent_id}: {e}. "
                        f"New instance is serving requests.",
                    )
                finally:
                    draining = self._draining.get(agent_id)
                    if draining is not None:
                        if old_instance in draining:
                            draining.remove(old_instance)
                        if not draining:
                            self._draining.pop(agent_id, None)

            # Create background task for delayed cleanup and track it
            cleanup_task = asyncio.create_task(delayed_cleanup())
            self._cleanup_tasks.add(cleanup_task)

            def _on_cleanup_done(task: asyncio.Task) -> None:
                """Remove task from tracking set and log errors."""
                self._cleanup_tasks.discard(task)
                if task.cancelled():
                    logger.info(
                        f"Delayed cleanup task for {agent_id} was cancelled.",
                    )
                    return
                exc = task.exception()
                if exc is not None:
                    logger.warning(
                        f"Error in delayed cleanup task for {agent_id}: "
                        f"{exc}.",
                    )

            cleanup_task.add_done_callback(_on_cleanup_done)
            logger.info(
                f"Zero-downtime reload completed: {agent_id}. "
                f"Old instance cleanup scheduled in background.",
            )
        else:
            # No active tasks - stop immediately
            logger.debug(
                f"No active tasks in old instance {agent_id}. "
                f"Stopping immediately.",
            )
            try:
                await old_instance.stop(final=False)
                logger.info(
                    f"Old workspace instance stopped: {agent_id}. "
                    f"Zero-downtime reload completed.",
                )
            except Exception as e:
                logger.warning(
                    f"Failed to stop old workspace instance for "
                    f"{agent_id}: {e}. "
                    f"New instance is active and serving requests.",
                )

    async def stop_agent(self, agent_id: str) -> bool:
        """Stop a specific agent instance.

        Args:
            agent_id: Agent ID to stop

        Returns:
            bool: True if agent was stopped, False if not running
        """
        async with self._lock:
            if agent_id not in self.agents:
                logger.warning(f"Agent not running: {agent_id}")
                return False

            instance = self.agents[agent_id]
            await instance.stop()
            del self.agents[agent_id]
            self._agent_startup_statuses[agent_id] = (
                AgentStartupStatus.DISABLED
            )
            logger.info(f"Agent stopped and removed: {agent_id}")
            return True

    @staticmethod
    def _mark_rejected_reusable_services_for_cleanup(
        old_instance: Workspace,
        new_instance: Workspace,
        reusable: dict,
    ) -> None:
        """Ensure services rejected by the new workspace are later closed."""
        if not reusable:
            return

        # pylint: disable=protected-access
        accepted_reusable = new_instance._service_manager.reused_services
        rejected_reusable = set(reusable) - accepted_reusable
        for service_name in rejected_reusable:
            descriptor = old_instance._service_manager.descriptors.get(
                service_name,
            )
            if descriptor is not None:
                descriptor.reusable = False
            old_instance._service_manager.reused_services.discard(
                service_name,
            )
        # pylint: enable=protected-access

    async def _stop_old_config_watcher(
        self,
        old_instance: Workspace,
        agent_id: str,
    ) -> None:
        """Stop the outgoing instance's config watcher, best effort."""
        try:
            # pylint: disable=protected-access
            old_watcher = old_instance._service_manager.services.get(
                "agent_config_watcher",
            )
            # pylint: enable=protected-access
            if old_watcher is not None:
                await old_watcher.stop()
        except Exception as stop_err:
            logger.warning(
                f"Failed to stop old AgentConfigWatcher for "
                f"{agent_id}: {stop_err}.",
            )

    async def reload_agent(
        self,
        agent_id: str,
        *,
        _retry_stale: bool = True,
    ) -> ReloadResult:
        """Reload a specific agent instance with zero-downtime.

        This method performs a seamless reload by:
        1. Creating and fully starting a new workspace instance (no lock)
        2. Atomically replacing the old instance with the new one (with lock)
        3. Gracefully stopping the old instance (no lock):
           - If active tasks exist: schedule delayed cleanup in background
           - If no active tasks: stop immediately

        The lock is only held during the atomic swap to minimize blocking
        time for other agent operations.

        This ensures that:
        - New requests are immediately handled by the new instance
        - Ongoing SSE/streaming tasks continue uninterrupted
        - Other agents remain accessible during reload
        - The manager returns quickly without waiting for old tasks
        - Old instance is automatically cleaned up after tasks complete

        Args:
            agent_id: Agent ID to reload

        Returns:
            :class:`ReloadResult`. The enum subclasses ``str`` and its
            ``__bool__`` is ``True`` only for ``RELOADED``, so existing
            truthiness checks keep working. Possible values:

            * ``RELOADED`` — the swap completed successfully.
            * ``NOT_RUNNING`` — agent is not registered or the new
              workspace failed to start; the caller should prompt the
              user to trigger a lazy-load via a normal request.
            * ``SKIPPED_COOLDOWN`` — another reload completed within the
              last :attr:`RELOAD_COOLDOWN_SECONDS`; the change will be
              picked up on the next eligible reload.
        """
        # Step 1: Check if agent exists (quick check with lock)
        # Capture the config generation first: any write bumping it
        # after this point invalidates the snapshot this rebuild will
        # be based on, and the swap below aborts in favour of the
        # newer writer's own scheduled reload.
        generation = self._config_generations.get(agent_id, 0)
        async with self._lock:
            if agent_id not in self.agents:
                logger.debug(
                    f"Agent not running, will be loaded on next "
                    f"request: {agent_id}",
                )
                return ReloadResult.NOT_RUNNING
            old_instance = self.agents[agent_id]

            # Cooldown guard: skip reload if another one started very
            # recently for this agent. A silent writer storm (MCP tool,
            # skill script, runaway loop) can otherwise trigger a reload
            # every few seconds, which in turn re-fires the agent's last
            # session message and produces duplicate channel sends.
            #
            # We claim the cooldown slot *optimistically* — the timestamp
            # is bumped the moment we decide to proceed, NOT after the
            # swap completes. This closes a race where many concurrent
            # callers all read a stale timestamp and slip past the guard
            # in parallel. A failed reload still holds the slot for the
            # full cooldown window, which is the desired behaviour: rapid
            # retries of a failing reload don't help either.
            last_at = self._last_reload_at.get(agent_id, 0.0)
            elapsed = time.monotonic() - last_at
            if (
                self.RELOAD_COOLDOWN_SECONDS > 0
                and elapsed < self.RELOAD_COOLDOWN_SECONDS
            ):
                skip_count = self._reload_skip_count.get(agent_id, 0) + 1
                self._reload_skip_count[agent_id] = skip_count
                log_fn = logger.error if skip_count >= 10 else logger.warning
                log_fn(
                    "reload_agent skipped for %s: only %.1fs since last "
                    "reload (cooldown=%.0fs, skip_count=%d). Likely a "
                    "silent agent.json writer triggering a storm — check "
                    "save_agent_config callers.",
                    agent_id,
                    elapsed,
                    self.RELOAD_COOLDOWN_SECONDS,
                    skip_count,
                )
                return ReloadResult.SKIPPED_COOLDOWN

            # Cooldown passed — claim the slot and reset the skip counter.
            self._last_reload_at[agent_id] = time.monotonic()
            self._reload_skip_count.pop(agent_id, None)

        logger.info(f"Reloading agent (zero-downtime): {agent_id}")

        # Step 1.5: Stop old config watcher (no-op if it triggered
        # this reload, since it already disabled itself).
        await self._stop_old_config_watcher(old_instance, agent_id)

        # Step 2: Load configuration (outside lock)
        config = load_config()
        if agent_id not in config.agents.profiles:
            logger.error(
                f"Agent '{agent_id}' not found in configuration "
                f"during reload",
            )
            return ReloadResult.NOT_RUNNING

        agent_ref = config.agents.profiles[agent_id]

        # Step 3: Create and start new workspace instance (outside lock)
        # This is the slow part, but doesn't block other agents
        logger.info(f"Creating new workspace instance: {agent_id}")
        new_instance = self._create_workspace(
            agent_id=agent_id,
            workspace_dir=agent_ref.workspace_dir,
        )

        # Until the atomic swap commits, this manager exclusively owns the
        # candidate and must stop it on every exit path.
        candidate_committed = False
        try:
            reusable = await self._prepare_reload_candidate(
                new_instance,
                agent_id,
                agent_ref.workspace_dir,
            )

            # Step 4: Atomic swap (minimal lock time). Do not await candidate
            # cleanup while holding this lock.
            discard_reason = None
            async with self._lock:
                if agent_id not in self.agents:
                    discard_reason = "removed"
                elif self._config_generations.get(agent_id, 0) != generation:
                    discard_reason = "stale"
                else:
                    old_instance = self.agents[agent_id]
                    self.agents[agent_id] = new_instance
                    candidate_committed = True
        except BaseException as error:
            if candidate_committed:
                raise

            if isinstance(error, Exception):
                logger.exception(
                    "Failed to start new workspace instance for "
                    f"{agent_id}: {error}",
                )

            await self._cleanup_failed_reload_candidate(
                new_instance,
                agent_id,
                error,
            )

            if isinstance(error, asyncio.CancelledError):
                raise
            if isinstance(error, Exception):
                # Old instance is still running and serving requests.
                return ReloadResult.NOT_RUNNING
            raise

        if not candidate_committed:
            assert discard_reason is not None
            await self._discard_reload_candidate(
                new_instance,
                agent_id,
                discard_reason,
            )
            if discard_reason == "stale":
                # The write that made this rebuild stale scheduled its
                # own reload, but that one almost certainly ran into the
                # cooldown slot claimed in Step 1 and was skipped. Left
                # alone, neither write would ever reach the running
                # agent. Release the slot and rebuild once from the
                # current config; a second stale result just leaves the
                # slot free for the next scheduled reload.
                self._last_reload_at.pop(agent_id, None)
                if _retry_stale:
                    return await self.reload_agent(
                        agent_id,
                        _retry_stale=False,
                    )
            return ReloadResult.NOT_RUNNING

        logger.info(f"Workspace instance replaced: {agent_id}")

        # A reusable service can be rejected during startup when its class no
        # longer matches the newly loaded configuration (for example, after a
        # memory backend switch).  The old workspace must retain it for any
        # in-flight requests, but it must not treat it as transferred forever
        # or its eventual non-final shutdown would leak the old service.
        self._mark_rejected_reusable_services_for_cleanup(
            old_instance,
            new_instance,
            reusable,
        )

        # Snapshot only runs owned by the old workspace. Runs started through
        # the new workspace after the swap must not delay old resource cleanup.
        old_active_tasks = (
            await old_instance.task_tracker.snapshot_active_tasks(
                owner=old_instance,
            )
        )

        # Step 5: Gracefully stop old instance (outside lock)
        # Delegates to helper method to avoid too-many-statements
        await self._graceful_stop_old_instance(
            old_instance,
            agent_id,
            active_tasks=old_active_tasks,
        )

        return ReloadResult.RELOADED

    async def cancel_all_cleanup_tasks(self) -> None:
        """Cancel and await all pending delayed cleanup tasks.

        This ensures that any in-progress background cleanups are either
        completed or cleanly cancelled before the manager is torn down.
        Called by stop_all() during shutdown.
        """
        if not self._cleanup_tasks:
            return

        logger.info(
            f"Cancelling {len(self._cleanup_tasks)} pending cleanup "
            f"task(s)...",
        )
        tasks = list(self._cleanup_tasks)
        self._cleanup_tasks.clear()

        for task in tasks:
            if not task.done():
                task.cancel()

        # Await completion of all tasks, collecting exceptions
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("All cleanup tasks cancelled/completed")

    async def shutdown_all_runners(self, timeout: float = 30.0) -> None:
        """Drain in-flight ``query_handler`` tasks across every
        workspace's runner so their ``finally`` blocks run and the
        latest session state lands on disk.

        Must be called BEFORE :meth:`stop_all` — workspaces tearing
        down yank the ``SafeJSONSession`` out from under any query
        still trying to save.  Each runner is drained in parallel
        (bounded by ``timeout`` total, not ``N*timeout``) so a slow
        workspace doesn't starve others.

        Args:
            timeout: Per-runner deadline.  Matches uvicorn's default
                ``graceful_timeout`` (30s) so the systemd stop
                sequence doesn't escalate to SIGKILL mid-flush.
        """
        if not self.agents:
            logger.debug("shutdown_all_runners: no agents loaded")
            return

        runners: list[tuple[str, Any]] = []
        for agent_id, workspace in self.agents.items():
            runner = getattr(workspace, "runner", None)
            if runner is None:
                continue
            handler = getattr(runner, "shutdown_handler", None)
            if handler is None:
                continue
            runners.append((agent_id, runner))

        if not runners:
            logger.debug(
                "shutdown_all_runners: no runners with shutdown handler",
            )
            return

        logger.info(
            "Draining in-flight queries across %d runner(s) "
            "(per-runner timeout=%.1fs)...",
            len(runners),
            timeout,
        )

        async def _drain(agent_id: str, runner: Any) -> tuple[str, bool]:
            try:
                ok = await runner.shutdown_handler(timeout=timeout)
                return agent_id, bool(ok)
            except Exception as e:
                logger.error(
                    "Error draining runner for %s: %s",
                    agent_id,
                    e,
                    exc_info=True,
                )
                return agent_id, False

        results = await asyncio.gather(
            *(_drain(aid, r) for aid, r in runners),
            return_exceptions=False,
        )
        incomplete = [aid for aid, ok in results if not ok]
        if incomplete:
            logger.warning(
                "shutdown_all_runners: %d runner(s) did not fully drain "
                "within timeout — some session state may be lost: %s",
                len(incomplete),
                incomplete,
            )
        else:
            logger.info("shutdown_all_runners: all runners drained")

    async def request_stop_session(
        self,
        agent_id: str,
        chat_ids: list[str],
    ) -> int:
        """Cancel runs for *chat_ids* across the current AND any draining
        instances of *agent_id*.

        A reload swaps in a new workspace (new tracker) while the old one
        keeps draining an in-flight run; the caller's ``workspace`` is the
        new one, so its tracker alone misses the run. Scanning both closes
        that gap. Returns the number of runs actually cancelled.
        """
        instances: list[Workspace] = []
        current = self.agents.get(agent_id)
        if current is not None:
            instances.append(current)
        for inst in self._draining.get(agent_id, []):
            if inst is not current:
                instances.append(inst)

        stopped = 0
        for inst in instances:
            tracker = getattr(inst, "task_tracker", None)
            if tracker is None:
                continue
            for chat_id in chat_ids:
                try:
                    if await tracker.request_stop(chat_id):
                        stopped += 1
                except Exception:  # pragma: no cover - defensive
                    logger.debug(
                        "request_stop_session: stop failed on an instance "
                        "for %s/%s",
                        agent_id,
                        chat_id,
                        exc_info=True,
                    )
        return stopped

    async def stop_all(self):
        """Stop all agent instances concurrently.

        Called during application shutdown to clean up resources.
        Cancels any pending delayed cleanup tasks and stops all
        agents in parallel via asyncio.gather.
        """
        logger.info(
            f"Stopping all agents ({len(self.agents)} running)...",
        )

        await self.cancel_all_startup_tasks()
        await self.cancel_all_cleanup_tasks()

        async def _stop_one(agent_id: str, instance: Workspace):
            try:
                await instance.stop()
                logger.debug(f"Agent stopped: {agent_id}")
            except Exception as e:
                logger.error(
                    f"Error stopping agent {agent_id}: {e}",
                )

        await asyncio.gather(
            *(_stop_one(aid, inst) for aid, inst in self.agents.items()),
        )

        self.agents.clear()
        logger.info("All agents stopped")

    def list_loaded_agents(self) -> list[str]:
        """List currently loaded agent IDs.

        Returns:
            list[str]: List of loaded agent IDs
        """
        return list(self.agents.keys())

    def is_agent_loaded(self, agent_id: str) -> bool:
        """Check if agent is currently loaded.

        Args:
            agent_id: Agent ID to check

        Returns:
            bool: True if agent is loaded and running
        """
        return agent_id in self.agents

    def get_agent_startup_status(
        self,
        agent_id: str,
        *,
        enabled: bool = True,
    ) -> AgentStartupStatus:
        """Return the current process-local startup status for an agent."""
        if not enabled:
            return AgentStartupStatus.DISABLED
        status = self._agent_startup_statuses.get(agent_id)
        if status is not None:
            return status
        if agent_id in self.agents:
            return AgentStartupStatus.RUNNING
        return AgentStartupStatus.PENDING

    def is_agent_startup_in_progress(self, agent_id: str) -> bool:
        """Return whether an agent is queued or actively starting."""
        return self._agent_startup_statuses.get(agent_id) in {
            AgentStartupStatus.PENDING,
            AgentStartupStatus.STARTING,
        }

    async def preload_agent(self, agent_id: str) -> bool:
        """Preload an agent instance during startup.

        Args:
            agent_id: Agent ID to preload

        Returns:
            bool: True if successfully preloaded, False if failed
        """
        try:
            await self.get_agent(agent_id)
            logger.info(
                "Successfully preloaded agent: "
                f"{sanitize_log_value(agent_id)}",
            )
            return True
        except Exception as e:
            logger.error(
                f"Failed to preload agent {sanitize_log_value(agent_id)}: "
                f"{sanitize_log_value(e)}",
            )
            return False

    async def _wait_for_scheduled_startup(self, agent_id: str) -> None:
        """Join an existing queued startup instead of bypassing its limit."""
        startup_task = self._agent_startup_tasks.get(agent_id)
        if (
            startup_task is None
            or startup_task is asyncio.current_task()
            or startup_task.done()
        ):
            return
        if not await startup_task:
            raise ConfigurationException(
                config_key="agent",
                message=f"Agent '{agent_id}' failed to initialize",
            )

    def schedule_agent_startup(self, agent_id: str) -> asyncio.Task[bool]:
        """Queue one custom agent through the shared startup limit."""
        existing_task = self._agent_startup_tasks.get(agent_id)
        if existing_task is not None and not existing_task.done():
            return existing_task

        if agent_id in self.agents:
            self._agent_startup_statuses[agent_id] = AgentStartupStatus.RUNNING
        else:
            self._agent_startup_statuses[agent_id] = AgentStartupStatus.PENDING

        task = asyncio.create_task(
            self._start_agent_with_limit(agent_id),
            name=f"agent-startup:{agent_id}",
        )
        self._agent_startup_tasks[agent_id] = task

        def discard(completed_task: asyncio.Task[bool]) -> None:
            if self._agent_startup_tasks.get(agent_id) is completed_task:
                self._agent_startup_tasks.pop(agent_id, None)

        task.add_done_callback(discard)
        return task

    async def _start_agent_with_limit(self, agent_id: str) -> bool:
        """Start one custom agent inside the process-wide startup bound."""
        if agent_id in self.agents:
            return True
        async with self._custom_startup_semaphore:
            return await self.preload_agent(agent_id)

    async def cancel_all_startup_tasks(self) -> None:
        """Cancel and await queued custom-agent startup tasks."""
        tasks = list(self._agent_startup_tasks.values())
        self._agent_startup_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def start_all_configured_agents(
        self,
        on_core_ready: Callable[[dict[str, bool]], None] | None = None,
        startup_display: AgentStartupDisplay | None = None,
    ) -> dict[str, bool]:
        """Start core agents, then custom agents with bounded concurrency.

        Only agents with enabled=True will be started.
        Disabled agents are skipped to save resources.

        The default and built-in QA agents form the concurrent core phase.
        Remaining custom agents start only after that phase and are bounded
        by ``QWENPAW_CUSTOM_AGENT_STARTUP_CONCURRENCY``.

        Returns:
            dict[str, bool]: Mapping of agent_id to success status
        """
        config = load_config()
        # Filter only enabled agents
        enabled_agents = {
            agent_id: ref
            for agent_id, ref in config.agents.profiles.items()
            if getattr(ref, "enabled", True)
        }
        agent_ids = list(enabled_agents.keys())

        async with self._lock:
            for agent_id, ref in config.agents.profiles.items():
                enabled = getattr(ref, "enabled", True)
                if not enabled:
                    status = AgentStartupStatus.DISABLED
                elif agent_id in self.agents:
                    status = AgentStartupStatus.RUNNING
                elif agent_id in self._pending_starts:
                    status = AgentStartupStatus.STARTING
                else:
                    status = AgentStartupStatus.PENDING
                self._agent_startup_statuses[agent_id] = status

        if not agent_ids:
            logger.warning("No enabled agents configured in config")
            return {}

        total_agents = len(config.agents.profiles)
        disabled_count = total_agents - len(agent_ids)
        logger.debug(
            f"Starting {len(agent_ids)} enabled agent(s) "
            f"({disabled_count} disabled)",
        )

        async def start_single_agent(agent_id: str) -> tuple[str, bool]:
            """Start a single agent with error handling."""
            try:
                logger.debug(f"Starting agent: {agent_id}")
                await self.get_agent(agent_id)
                logger.debug(f"Agent started successfully: {agent_id}")
                return (agent_id, True)
            except Exception as e:
                logger.error(
                    f"Failed to start agent {agent_id}: {e}. "
                    f"Continuing with other agents...",
                )
                return (agent_id, False)

        core_agent_ids = [
            agent_id
            for agent_id in ("default", BUILTIN_QA_AGENT_ID)
            if agent_id in enabled_agents
        ]
        custom_agent_ids = [
            agent_id
            for agent_id in agent_ids
            if agent_id not in core_agent_ids
        ]

        core_results = await asyncio.gather(
            *(start_single_agent(agent_id) for agent_id in core_agent_ids),
            return_exceptions=False,
        )
        core_result_map = dict(core_results)

        if core_result_map.get("default") and on_core_ready is not None:
            try:
                on_core_ready(core_result_map)
            except Exception:
                logger.warning(
                    "Core-agent ready callback failed",
                    exc_info=True,
                )

        if core_result_map.get("default") is False:
            custom_result_map = {
                agent_id: agent_id in self.agents
                for agent_id in custom_agent_ids
            }
            logger.error(
                "Default agent failed to start; skipping %d custom agent(s)",
                len(custom_agent_ids),
            )
            return {**core_result_map, **custom_result_map}

        if startup_display is not None and custom_agent_ids:
            startup_display.start_custom_agents(len(custom_agent_ids))

        async def start_custom_agent(
            agent_id: str,
        ) -> tuple[str, bool]:
            """Start one custom agent inside the concurrency bound."""
            try:
                success = await self.schedule_agent_startup(agent_id)
                return (agent_id, success)
            finally:
                if startup_display is not None:
                    startup_display.advance(agent_id)

        custom_results = await asyncio.gather(
            *(start_custom_agent(agent_id) for agent_id in custom_agent_ids),
            return_exceptions=False,
        )

        results = [*core_results, *custom_results]

        # Build result mapping
        result_map = dict(results)
        success_count = sum(1 for success in result_map.values() if success)
        logger.info(
            f"Agent startup complete: {success_count}/{len(agent_ids)} "
            f"agents started successfully, {disabled_count} disabled",
        )

        return result_map

    def __repr__(self) -> str:
        """String representation of manager."""
        loaded = list(self.agents.keys())
        return f"MultiAgentManager(loaded_agents={loaded})"
