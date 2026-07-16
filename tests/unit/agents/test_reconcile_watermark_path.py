# -*- coding: utf-8 -*-
"""Obsolete: reply-time chat-log→memory reconciliation was removed in the
agentscope-2.0 port.

1.x had ``QwenPawAgent._reconcile_chat_log_into_memory`` (and its helper
``QwenPawAgent._resolve_watermark_path``), which re-injected chat-log
entries written after ``session.json``'s mtime as "unpersisted". The
watermark had to read the *freshest* session.json — flat vs
channel-namespaced (``sessions/{channel}/{fname}``) — and this test pinned
that path-selection.

2.0 dropped the whole feature:
  * ``react_agent.QwenPawAgent`` no longer defines ``_resolve_watermark_path``
    or ``_reconcile_chat_log_into_memory`` (grep is clean).
  * ``qwenpaw.agents.chat_log.collect_unpersisted`` survives but has no
    remaining callers.
  * ``sanitize_filename`` moved ``qwenpaw.app.runner.session`` →
    ``qwenpaw.app.chats.session``; session paths are now built write-side by
    ``Session._get_save_path`` (no mtime-watermark reader, no flat fallback),
    so there is nothing left to which this test could be faithfully retargeted.

The file is kept (rather than deleted) so the test runner that references it
by path still collects cleanly; the module is skipped.
"""
import pytest

pytest.skip(
    "reply-time chat-log reconciliation (_resolve_watermark_path) removed "
    "in the agentscope-2.0 port",
    allow_module_level=True,
)
