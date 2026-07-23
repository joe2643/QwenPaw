# -*- coding: utf-8 -*-
"""Channel-side dedup of the model's mid-turn self-repeat.

When the model loops the same preamble sentence before every tool call,
each copy is delivered as a separate message. _drop_duplicate_text_parts
suppresses the repeats — but only within one turn, only for
substantial text, and only on an exact match, so legitimate repeats are
never dropped.
"""
from types import SimpleNamespace

from qwenpaw.app.channels.base import BaseChannel


class _Chan(BaseChannel):
    channel = "test"


def _chan():
    return _Chan.__new__(_Chan)


def _part(text):
    return SimpleNamespace(type="text", text=text)


LONG = "再核實 web reply preview 有冇 spoiler masking 同 formattedPreview 欄位"


def test_second_identical_long_text_dropped_same_turn():
    ch = _chan()
    meta = {}
    first = ch._drop_duplicate_text_parts([_part(LONG)], meta)
    second = ch._drop_duplicate_text_parts([_part(LONG)], meta)
    assert len(first) == 1
    assert second == []


def test_same_text_new_turn_is_sent():
    ch = _chan()
    # different meta dict == different turn (send_meta is per-run)
    assert len(ch._drop_duplicate_text_parts([_part(LONG)], {})) == 1
    assert len(ch._drop_duplicate_text_parts([_part(LONG)], {})) == 1


def test_short_text_never_deduped():
    ch = _chan()
    meta = {}
    a = ch._drop_duplicate_text_parts([_part("OK ✅")], meta)
    b = ch._drop_duplicate_text_parts([_part("OK ✅")], meta)
    assert len(a) == 1
    assert len(b) == 1  # short repeats pass through


def test_near_but_not_identical_kept():
    ch = _chan()
    meta = {}
    ch._drop_duplicate_text_parts([_part(LONG)], meta)
    kept = ch._drop_duplicate_text_parts([_part(LONG + "!")], meta)
    assert len(kept) == 1  # one char different -> not a duplicate


def test_non_text_parts_pass_through():
    ch = _chan()
    meta = {}
    img = SimpleNamespace(type="image", url="x")
    out = ch._drop_duplicate_text_parts([img, img], meta)
    assert len(out) == 2


def test_mixed_batch_drops_only_the_repeat():
    ch = _chan()
    meta = {}
    ch._drop_duplicate_text_parts([_part(LONG)], meta)
    out = ch._drop_duplicate_text_parts(
        [_part(LONG), _part(LONG + " tail more text here")],
        meta,
    )
    # first is a repeat -> dropped; second is new -> kept
    assert len(out) == 1
    assert out[0].text.endswith("tail more text here")


def test_no_meta_is_safe():
    ch = _chan()
    out = ch._drop_duplicate_text_parts([_part(LONG)], None)
    assert len(out) == 1
