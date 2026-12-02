"""A lone UTF-16 surrogate in a carrier's text never fails a compaction over its span ledger (#162479).

Scraped tool output and broken model replies can hold one; the store writes it as U+FFFD, so a ledger over
the unscrubbed text could never verify. The compressor writes no ledger for such a carrier and compacts as before.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import agent.context_compressor as cc
from session_rules.compaction_provenance import COMPACTION_SPANS
from tests.agent.test_split_turn_compaction import _make_compressor, _oversized_active_turn


def _summary_llm(text):
    def call(**kwargs):
        reply = text if kwargs.get("task") == "compression" else "Title"
        message = SimpleNamespace(content=reply, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="aux", usage=None)
    return call


def _unavailable(**_kwargs):
    raise RuntimeError("auxiliary model down")


def _ledgered(messages):
    return [m for m in messages if isinstance(m.get("display_metadata"), dict) and COMPACTION_SPANS in m["display_metadata"]]


def _has_surrogate(message):
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in str(message.get("content")))


def test_a_summary_with_a_lone_surrogate_compacts_with_no_ledger_on_that_carrier():
    with patch.object(cc, "call_llm", _summary_llm("## Goal\ncaf\ud83d steps")):
        compacted = _make_compressor().compress(_oversized_active_turn(), current_tokens=90_000, force=True)

    assert any(_has_surrogate(m) for m in compacted)
    assert not [m for m in _ledgered(compacted) if _has_surrogate(m)]


def test_the_fallback_summary_over_scraped_surrogates_compacts():
    turn = _oversized_active_turn()
    for message in turn:
        if message.get("role") == "tool":
            message["content"] = "scraped caf\udce9 page " + str(message.get("content"))
    with patch.object(cc, "call_llm", _unavailable):
        compacted = _make_compressor().compress(turn, current_tokens=90_000, force=True)

    assert any(_has_surrogate(m) for m in compacted)
    assert not [m for m in _ledgered(compacted) if _has_surrogate(m)]
