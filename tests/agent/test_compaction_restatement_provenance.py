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
