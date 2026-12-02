"""The compressor's restatement of an unfinished request never reads as a person's message (#162479).

Compaction restates a still-running request as a new row after the handoff (#100818). The compressor stamps
it with its span ledger when it can; when it can't (a trailing newline the store would strip, a multimodal
request), the row must still read ``absent``, never as an ordinary row a reader would take for a fresh ask.
"""
from __future__ import annotations

import pytest

from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER
from tests.agent.test_split_turn_compaction import _make_compressor

_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


def _restated_rows(request_content):
    """A real restatement after a handoff whose tail ends on the assistant: the standalone replay row."""
    from tui_gateway import server

    carrier = {"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nship\n\n{_SUMMARY_END_MARKER}",
               "_compressed_summary": True}
    compressed = [{"role": "system", "content": "system"}, carrier, {"role": "assistant", "content": "working on it"}]
    inflight = {"role": "user", "content": request_content, "message_uid": "uid-ask", "_row_id": 3}

    compacted = _make_compressor()._reappend_inflight_user_task(compressed, inflight)

    assert len(compacted) == 4 and compacted[-1]["role"] == "user"  # the standalone replay row
    return [row for row in server._history_to_messages(compacted) if row["role"] == "user"]


def test_a_stamped_restatement_names_the_request_row():
    (row,) = _restated_rows("continue the deploy")

    assert row["text"] == "continue the deploy"
    assert row["compaction_provenance"]["status"] == "complete"
    assert row["compaction_provenance"]["spans"][-1]["origin"] == {
        "message_uid": "uid-ask", "row_id": 3, "role": "user", "display_kind": None}


@pytest.mark.parametrize("request_content", [
    pytest.param("continue the deploy\n", id="trailing-newline"),
    pytest.param([{"type": "text", "text": "continue the deploy"}, _IMAGE], id="multimodal"),
])
def test_an_unstampable_restatement_reads_absent_not_as_a_new_ask(request_content):
    (row,) = _restated_rows(request_content)

    assert "continue the deploy" in row["text"]
    assert row["compaction_provenance"] == {"status": "absent"}


# -- The commit pipeline after compress(): the todo fold, then the real-user anchor (_compress_context's order).

def _todo_agent():
    from types import SimpleNamespace

    from tools.todo_tool import TodoStore
    store = TodoStore()
    store.write([{"id": "1", "content": "roll out the release", "status": "in_progress"}])
    return SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda rows: None)


def _stamped_carrier():
    from session_rules.compaction_provenance import stamp_standalone
    summary = f"{SUMMARY_PREFIX}\n## Goal\nship"
    carrier = {"role": "user", "content": f"{summary}\n\n{_SUMMARY_END_MARKER}", "_compressed_summary": True}
    stamp_standalone(carrier, summary)
    return carrier


def _after_pipeline(compressed, original):
    from agent.conversation_compression import _ensure_compressed_has_user_turn, _fold_todo_snapshot
    from tui_gateway import server

    _fold_todo_snapshot(_todo_agent(), compressed)
    outcome = _ensure_compressed_has_user_turn(original, compressed)
    return outcome, [row for row in server._history_to_messages(compressed) if row["role"] == "user"]


@pytest.mark.parametrize("ask", [
    pytest.param("deploy to prod", id="stamped"),
    pytest.param([{"type": "text", "text": "deploy to prod"}, _IMAGE], id="multimodal"),
])
def test_an_anchor_folded_into_the_todo_snapshot_never_reads_as_a_fresh_ask(ask):
    """No real user row survived: the person's last ask is copied in front of the snapshot row."""
    person = {"role": "user", "content": ask, "message_uid": "uid-person", "_row_id": 5, "timestamp": 1000}
    original = [{"role": "system", "content": "system"}, person, {"role": "assistant", "content": "deploying"}]
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(),
                  {"role": "assistant", "content": "done, deployed to staging"}]

    outcome, rows = _after_pipeline(compressed, original)

    assert outcome == "merged"
    (row,) = [row for row in rows if "deploy to prod" in row["text"]]
    provenance = row["compaction_provenance"]
    if isinstance(ask, str):
        assert provenance["status"] == "complete"
        assert [span["kind"] for span in provenance["spans"]] == ["restated_request", "frame", "todo_snapshot"]
        assert provenance["spans"][0]["origin"] == {
            "message_uid": "uid-person", "row_id": 5, "role": "user", "display_kind": None}
    else:
        assert provenance == {"status": "absent"}


def test_the_todo_fold_keeps_a_stamped_restatement_complete():
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(),
                  {"role": "assistant", "content": "working on it"}]
    inflight = {"role": "user", "content": "continue the deploy", "message_uid": "uid-ask", "_row_id": 3}
    compressed = _make_compressor()._reappend_inflight_user_task(compressed, inflight)

    outcome, rows = _after_pipeline(compressed, [inflight])

    assert outcome == "already_present"
    (row,) = rows
    provenance = row["compaction_provenance"]
    assert provenance["status"] == "complete"
    assert [span["kind"] for span in provenance["spans"]] == [
        "restatement_header", "restated_request", "frame", "todo_snapshot"]
    assert provenance["spans"][1]["origin"]["row_id"] == 3
