# -*- coding: utf-8 -*-
"""``consult_advisor`` for an agent on a third-party backend.

Advisor Mode proper lives in ``qwenpaw.modes.advisor`` and wraps QwenPaw's
own runtime: plan first, step in on repeated failures, answer on demand.
A third-party backend runs none of that; what it can have is the on-demand
part, as a tool.

Who answers:

* the advisor model, when Advisor Mode is switched on for the agent and
  names one (``advisor_mode.advisor_model``);
* otherwise the agent called ``advisor``, when there is one: a QwenPaw
  agent kept for exactly this, with its own instructions and model;
* otherwise, with Advisor Mode on, the agent's own primary model, as in
  Advisor Mode proper.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

# The agent other agents take their hard questions to.
ADVISOR_AGENT_ID = "advisor"
# A strong model thinking a question through takes a while.
_ADVISOR_AGENT_TIMEOUT_SECONDS = 900
_MAX_TASK_CHARS = 4000
_DEFAULT_MAX_CONSULTS = 32
_BUDGET_EXHAUSTED = (
    "The advisor has been consulted as often as this conversation allows. "
    "Decide with your own best judgment and keep going."
)
_UNREACHABLE = (
    "The advisor could not be reached right now. Decide with your own best "
    "judgment and keep going."
)


def advisor_route(
    agent_config: Any,
    agent_ids: frozenset[str] | set[str],
) -> tuple[str, Any] | None:
    """Who answers this agent's consultations: ``("model", slot)``,
    ``("agent", id)``, or None when there is nobody to ask."""
    mode = getattr(agent_config, "advisor_mode", None)
    on = bool(
        getattr(mode, "enabled", False)
        and getattr(mode, "on_demand_enabled", False),
    )
    slot = getattr(mode, "advisor_model", None)
    if on and slot is not None:
        return ("model", slot)
    agent_id = str(getattr(agent_config, "id", "") or "")
    if ADVISOR_AGENT_ID in agent_ids and agent_id != ADVISOR_AGENT_ID:
        # Asking the advisor agent is a conversation with another agent,
        # so it needs that to be allowed, or Advisor Mode to be on.
        if on or _may_chat(agent_config):
            return ("agent", ADVISOR_AGENT_ID)
    if on:
        return ("model", None)
    return None


def _may_chat(agent_config: Any) -> bool:
    builtin = (
        getattr(getattr(agent_config, "tools", None), "builtin_tools", None)
        or {}
    )
    return bool(getattr(builtin.get("chat_with_agent"), "enabled", False))


async def consult_advisor(
    manager: Any,
    context: Any,
    agent_config: Any,
    agent_ids: frozenset[str] | set[str],
    question: str,
    *,
    used: dict[tuple[str, str], int],
) -> str:
    """Answer one consultation for the conversation in ``context``."""
    question = (question or "").strip()
    if not question:
        return "Ask the advisor a concrete question about your approach."
    route = advisor_route(agent_config, agent_ids)
    if route is None:
        return "No advisor is available to this agent."
    mode = getattr(agent_config, "advisor_mode", None)
    limit = int(getattr(mode, "max_consults", _DEFAULT_MAX_CONSULTS))
    key = (context.agent_id, context.session_id)
    if used.get(key, 0) >= limit:
        return _BUDGET_EXHAUSTED
    used[key] = used.get(key, 0) + 1
    try:
        if route[0] == "agent":
            reply = await _ask_agent(context, route[1], question)
        else:
            reply = await _ask_model(
                manager,
                context,
                agent_config,
                route[1],
                question,
                index=used[key],
                limit=limit,
            )
    except Exception:  # pylint: disable=broad-except
        logger.warning(
            "harness advisor: consultation failed for agent %s",
            context.agent_id,
            exc_info=True,
        )
        return _UNREACHABLE
    left = max(limit - used[key], 0)
    noun = "consultation" if left == 1 else "consultations"
    text = reply.strip() or "(the advisor had nothing to add)"
    return f"{text}\n\n({left} {noun} left)"


async def _ask_agent(context: Any, advisor_id: str, question: str) -> str:
    """Put the question to the advisor agent, in one conversation with it
    per conversation of the asking agent, so a follow-up has the earlier
    answers behind it."""
    from ..agents.tools import agent_management
    from .host_tools import act_as, chunk_text

    act_as(context)
    digest = hashlib.sha256(context.session_id.encode("utf-8")).hexdigest()
    session_id = f"{context.agent_id}:to:{advisor_id}:{digest[:12]}"
    parts = [f"[Agent {context.agent_id} requesting] {question}"]
    task = (context.task or "").strip()
    if task:
        if len(task) > _MAX_TASK_CHARS:
            task = task[:_MAX_TASK_CHARS] + "\n… (cut short)"
        parts.append(
            "For context, this is what I was asked to do in the turn I am "
            f"working on:\n{task}",
        )
    chunk = await agent_management.chat_with_agent(
        to_agent=advisor_id,
        text="\n\n".join(parts),
        session_id=session_id,
        timeout=_ADVISOR_AGENT_TIMEOUT_SECONDS,
    )
    text = chunk_text(chunk)
    # The reply starts with the session header chat_with_agent adds for
    # its caller; the model has no use for it here.
    header = f"[SESSION: {session_id}]"
    if text.startswith(header):
        text = text[len(header) :]
    return text.strip()


async def _ask_model(
    manager: Any,
    context: Any,
    agent_config: Any,
    slot: Any,
    question: str,
    *,
    index: int,
    limit: int,
) -> str:
    """Put the question to the advisor model, the way Advisor Mode's own
    ``consult_advisor`` does, with what QwenPaw has stored of the
    conversation so far."""
    from ..modes.advisor.models import AdvisorClient
    from ..modes.advisor.prompts import (
        ADVISOR_SYSTEM_PROMPT,
        CONSULT_REQUEST_TEMPLATE,
        NO_PLAN_NOTE,
    )

    mode = getattr(agent_config, "advisor_mode", None)
    request = CONSULT_REQUEST_TEMPLATE.format(
        task=(context.task or "").strip() or "(not available)",
        index=index,
        max_consults=limit,
        question=question,
        plan=NO_PLAN_NOTE,
        recent_messages=await _recent_messages(
            manager,
            context,
            int(getattr(mode, "recent_messages", 20)),
        ),
    )
    client = AdvisorClient(
        agent_id=context.agent_id,
        agent_config=agent_config,
        model_slot=slot,
        thinking=str(getattr(mode, "advisor_thinking", "inherit")),
    )
    return await client.ask(
        [
            {"role": "system", "content": ADVISOR_SYSTEM_PROMPT},
            {"role": "user", "content": request},
        ],
    )


async def _recent_messages(manager: Any, context: Any, limit: int) -> str:
    """The stored end of the conversation, as the advisor reads it.

    The turn that is running is not stored until it ends, so this is what
    came before it; the question itself has to carry the present.
    """
    from agentscope.message import Msg

    from ..modes.advisor.middleware import _format_messages
    from ..modes.advisor.trigger import FailureDetector

    try:
        workspace = await manager.get_agent(context.agent_id)
        persisted = await workspace.session.get_session_state_dict(
            context.session_id,
            context.user_id or context.session_id,
            context.channel,
        )
        state = (persisted.get("agent") or {}).get("state") or {}
        messages = [
            Msg.model_validate(item) for item in state.get("context") or []
        ]
    except Exception:  # pylint: disable=broad-except
        logger.debug("harness advisor: no stored messages", exc_info=True)
        return "(not available)"
    text = _format_messages(messages, limit, FailureDetector())
    return text or "(none yet)"


__all__ = ["ADVISOR_AGENT_ID", "advisor_route", "consult_advisor"]
