# -*- coding: utf-8 -*-
"""A tool_call with unparseable arguments must not vanish silently.

Dropping it made the assistant's turn read as "I said I would write the
file, then called nothing". With no result and no error to react to, the
model re-announced the same sentence and re-issued the same call, which
was dropped again — an unbounded repeat loop seen across three unrelated
providers, and why two audit sub-agents never finished writing their
reports.
"""
from agentscope.message import Msg, TextBlock, ToolCallBlock

from qwenpaw.agents.utils.tool_message_utils import _sanitize_tool_messages

# The exact shape observed: write_file whose content string is truncated
TRUNCATED = '{"file_path": "/tmp/report.md", "content": "# Report\nunterm'


def _turn(input_value):
    return [
        Msg(name="user", role="user", content=[
            TextBlock(type="text", text="write the report"),
        ]),
        Msg(name="a", role="assistant", content=[
            TextBlock(type="text", text="Writing the report now."),
            ToolCallBlock(id="call_1", name="write_file", input=input_value),
        ]),
    ]


def _types(msg):
    return [getattr(b, "type", None) for b in msg.content]


def test_invalid_args_call_is_kept_not_dropped():
    out = _sanitize_tool_messages(_turn(TRUNCATED))
    assert "tool_call" in _types(out[-1])


def test_invalid_args_get_a_failure_result():
    out = _sanitize_tool_messages(_turn(TRUNCATED))
    results = [b for b in out[-1].content
               if getattr(b, "type", None) == "tool_result"]
    assert len(results) == 1
    assert results[0].id == "call_1"
    # Assert the behaviour (the model is told the call did not run and
    # why), not the exact sentence — the wording lives upstream.
    text = results[0].output[0].text.lower()
    assert "not executed" in text or "did not run" in text
    assert "json" in text


def test_invalid_args_are_neutralised():
    # The stored call must carry valid JSON so the provider accepts the
    # request; it is history and is never re-executed.
    out = _sanitize_tool_messages(_turn(TRUNCATED))
    call = next(b for b in out[-1].content
                if getattr(b, "type", None) == "tool_call")
    assert call.input == "{}"


def _turn_with_result(input_value, result_text="real result"):
    """A completed call — the normal shape once the tool has run.

    A tool_call with no result at all is stripped by the pairing pass
    regardless of its arguments, so a realistic 'healthy call' fixture
    has to carry its result.
    """
    from agentscope.message import ToolResultBlock

    msgs = _turn(input_value)
    msgs[-1].content.append(
        ToolResultBlock(
            id="call_1",
            name="write_file",
            output=[TextBlock(type="text", text=result_text)],
        ),
    )
    return msgs


def test_valid_args_are_untouched():
    good = '{"file_path": "/tmp/x.md", "content": "ok"}'
    out = _sanitize_tool_messages(_turn_with_result(good))
    call = next(b for b in out[-1].content
                if getattr(b, "type", None) == "tool_call")
    assert call.input == good
    # the real result is kept, and no synthetic failure is added
    results = [b for b in out[-1].content
               if getattr(b, "type", None) == "tool_result"]
    assert len(results) == 1
    assert results[0].output[0].text == "real result"


def test_empty_args_still_become_empty_object():
    out = _sanitize_tool_messages(_turn_with_result(""))
    call = next(b for b in out[-1].content
                if getattr(b, "type", None) == "tool_call")
    assert call.input == "{}"
    # "" is a no-args call, not a failure — the real result stands
    results = [b for b in out[-1].content
               if getattr(b, "type", None) == "tool_result"]
    assert len(results) == 1
    assert results[0].output[0].text == "real result"


def test_existing_result_for_malformed_call_is_replaced_not_duplicated():
    """A stale result on a malformed call is replaced, never duplicated.

    The call's arguments are unparseable, so the sanitiser neutralises the
    stored input to "{}". Keeping a result that was produced from the
    *original* arguments would then contradict the call it is paired with,
    so the malformed id is tracked and its old result dropped before the
    synthetic failure is appended. Either way the invariant that matters
    holds: exactly one result per call, so the pair stays well-formed.
    """
    from agentscope.message import ToolResultBlock

    msgs = _turn(TRUNCATED)
    msgs[-1].content.append(
        ToolResultBlock(
            id="call_1",
            name="write_file",
            output=[TextBlock(type="text", text="real result")],
        ),
    )
    out = _sanitize_tool_messages(msgs)
    results = [b for b in out[-1].content
               if getattr(b, "type", None) == "tool_result"]
    assert len(results) == 1
    assert results[0].id == "call_1"
    text = results[0].output[0].text.lower()
    assert "not executed" in text or "did not run" in text
