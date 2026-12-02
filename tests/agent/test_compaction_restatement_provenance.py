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


def _after_pipeline(compressed, original, *, todos=True):
    """``_compress_context``'s order after compress(), through the commit site's own guard, which seals the list."""
    from types import SimpleNamespace

    from agent.conversation_compression import (
        _ensure_compressed_has_user_turn, _fold_todo_snapshot, _salvage_or_refuse_grown_transcript,
    )
    from tui_gateway import server

    if todos:
        _fold_todo_snapshot(_todo_agent(), compressed)
    outcome = _ensure_compressed_has_user_turn(original, compressed)
    # A transcript the compaction shrank, so the guard takes its plain path (no salvage, no refusal).
    larger = [*original, {"role": "assistant", "content": "earlier work " * 4000}]
    committed, refused = _salvage_or_refuse_grown_transcript(
        SimpleNamespace(session_id="sid"), larger, compressed, system_message="system", attempt=None)
    assert refused is None and committed is compressed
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


def test_a_person_row_the_todo_fold_extends_keeps_its_author():
    person = {"role": "user", "content": "ship the release", "message_uid": "uid-person", "_row_id": 7}
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(),
                  {"role": "assistant", "content": "working"}, dict(person)]

    outcome, rows = _after_pipeline(compressed, [person])

    assert outcome == "already_present"
    (row,) = rows
    provenance = row["compaction_provenance"]
    assert provenance["status"] == "complete"
    assert [span["kind"] for span in provenance["spans"]] == ["prior_tail", "frame", "todo_snapshot"]
    assert provenance["spans"][0]["origin"]["row_id"] == 7


def test_the_next_compaction_keeps_a_restatement_complete_across_its_stale_snapshot():
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(),
                  {"role": "assistant", "content": "working on it"}]
    inflight = {"role": "user", "content": "continue the deploy", "message_uid": "uid-ask", "_row_id": 3}
    compressed = _make_compressor()._reappend_inflight_user_task(compressed, inflight)
    _after_pipeline(compressed, [inflight])

    _, rows = _after_pipeline(compressed, [inflight])  # the next boundary strips and refreshes the snapshot

    (row,) = rows
    assert row["compaction_provenance"]["status"] == "complete"
    assert [span["kind"] for span in row["compaction_provenance"]["spans"]][-2:] == ["frame", "todo_snapshot"]


def test_a_steer_copied_in_as_its_own_row_reads_absent():
    """An old-style steer riding in a tool row is the person's last intent and there are no todos."""
    from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN
    tool = {"role": "tool", "tool_call_id": "c1", "content": f"ok\n{STEER_MARKER_OPEN}stop the deploy{STEER_MARKER_CLOSE}"}
    original = [{"role": "system", "content": "system"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                                     "function": {"name": "x", "arguments": "{}"}}]},
                tool]
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(), {"role": "assistant", "content": "done"}]

    outcome, rows = _after_pipeline(compressed, original, todos=False)

    assert outcome == "inserted"
    (row,) = [row for row in rows if "stop the deploy" in row["text"]]
    assert row["compaction_provenance"] == {"status": "absent"}


def test_the_continuation_placeholder_reads_absent():
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(), {"role": "assistant", "content": "done"}]

    outcome, rows = _after_pipeline(compressed, [{"role": "system", "content": "system"}], todos=False)

    assert outcome == "placeholder_appended"
    assert rows and all(row["compaction_provenance"] == {"status": "absent"} for row in rows)


def test_a_folded_person_row_merged_with_the_next_message_reads_absent_not_ordinary():
    """The next turn's pre-call repair merges the person's next message in and drops the ledger."""
    from session_rules.turns import _merge_consecutive_users
    person = {"role": "user", "content": "check the logs", "message_uid": "uid-person", "_row_id": 7}
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(),
                  {"role": "assistant", "content": "working"}, dict(person)]
    _after_pipeline(compressed, [person])

    merged, repairs = _merge_consecutive_users([*compressed, {"role": "user", "content": "ok go ahead"}])

    from tui_gateway import server
    assert repairs == 1
    (row,) = [row for row in server._history_to_messages(merged) if "ok go ahead" in row["text"]]
    assert row["compaction_provenance"] == {"status": "absent"}


def test_the_compress_here_seam_never_leaves_an_ordinary_row():
    """``/compress here N`` folds the verbatim tail's first user turn onto the head's unanswered user row."""
    from hermes_cli.partial_compress import rejoin_compressed_head_and_tail
    from tui_gateway import server
    head = [{"role": "system", "content": "system"}, _stamped_carrier(), {"role": "assistant", "content": "working"},
            {"role": "user", "content": "check the logs", "message_uid": "uid-person"}]

    joined = rejoin_compressed_head_and_tail(head, [{"role": "user", "content": "stop the deploy", "message_uid": "uid-kept"}])

    assert "uid-kept" in joined[-1]["_absorbed_message_uids"]  # no later fold credits the kept turn to the head row
    (row,) = [row for row in server._history_to_messages(joined) if "stop the deploy" in (row.get("text") or "")]
    assert row["compaction_provenance"] == {"status": "absent"}


def test_a_placeholder_the_next_compaction_folds_its_summary_into_is_never_a_persons():
    """The commit marks the placeholder; a later carrier merged into it must not credit it to a person."""
    from tui_gateway import server
    compressed = [{"role": "system", "content": "system"}, _stamped_carrier(), {"role": "assistant", "content": "done"}]
    _after_pipeline(compressed, [{"role": "system", "content": "system"}], todos=False)
    placeholder = compressed[-1]
    placeholder["message_uid"], placeholder["_row_id"] = "uid-placeholder", 9

    _make_compressor()._merge_summary_into_tail_row(placeholder, f"{SUMMARY_PREFIX}\n## Goal\nnext", "user", False)

    (row,) = [row for row in server._history_to_messages([placeholder]) if row["role"] == "user"]
    assert row["compaction_provenance"]["status"] == "incomplete"
    assert [span["kind"] for span in row["compaction_provenance"]["spans"] if span["kind"] not in ("frame", "summary")] == [
        "unattributed"]
