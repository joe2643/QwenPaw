# -*- coding: utf-8 -*-
"""ACP client and server exports.

``.core`` holds pure-Python config/exception types that the rest of
QwenPaw imports (via config.py).  Those must never fail, so they are
imported eagerly below.

``.server`` and ``.service`` are heavy modules: they pull in the full
qwenpaw envelope schema and the ACP transport stack, and they depend on
the external ``acp`` package, which isn't a hard pyproject dependency.
Eagerly importing them here would slow down every consumer of
``qwenpaw.agents.acp`` (including ``delegate_external_agent``, which only
needs ``tool_adapter``) and would crash on hosts without ``acp``
installed.  So we expose ``QwenPawACPAgent`` / ``run_qwenpaw_agent`` /
``ACPService`` / ``*_acp_service`` via ``__getattr__`` and load them
lazily on first access — merely ``from qwenpaw.agents.acp import
ACPConfig`` keeps working, and only callers that actually touch the ACP
agent hit the (friendly) ImportError when ``acp`` is missing.
"""
from importlib import import_module
from typing import Any

from .core import (
    ACPConfigurationError,
    ACPProtocolError,
    ACPSessionError,
    ACPTransportError,
    ACPErrors,
    SuspendedPermission,
)

_LAZY_EXPORTS = {
    "QwenPawACPAgent": ".server",
    "run_qwenpaw_agent": ".server",
    "ACPService": ".service",
    "close_acp_service": ".service",
    "get_acp_service": ".service",
    "init_acp_service": ".service",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = import_module(module_name, __name__)
    except ImportError as exc:  # pragma: no cover - optional dep
        # ``.server`` / ``.service`` depend on the external ``acp`` package,
        # which is not a hard pyproject dependency.  Merely importing
        # ``qwenpaw.agents.acp`` stays cheap and safe; only callers that
        # actually touch the ACP agent reach this friendly error.
        raise ImportError(
            "ACP server support requires the 'acp' package. "
            "Install with: pip install acp",
        ) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


# pylint: disable=undefined-all-variable
# Names below from "ACPService" onward are resolved by ``__getattr__`` above
# (lazy-loaded from ``.server`` / ``.service``).  pylint's static analysis
# can't follow ``__getattr__`` so it flags them as undefined; runtime is
# fine — verified by ``from qwenpaw.agents.acp import ACPService`` working.
__all__ = [
    "ACPErrors",
    "ACPConfigurationError",
    "ACPProtocolError",
    "ACPSessionError",
    "ACPTransportError",
    "ACPService",
    "QwenPawACPAgent",
    "close_acp_service",
    "get_acp_service",
    "init_acp_service",
    "run_qwenpaw_agent",
    "SuspendedPermission",
]
