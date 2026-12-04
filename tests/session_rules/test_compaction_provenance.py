"""The compressor's per-span ledger on a compaction carrier, and the verdict a read gives it (#162479).

Only the verdict ``complete`` lets a reader attribute every span of a carrier; each test here pins a way
the ledger must fail to reach it: a pasted header, a rewrite after the stamp, a malformed or partial
ledger, an embedded carrier the producer could not attribute.
"""

from __future__ import annotations

import copy

import pytest

from session_rules import compaction_provenance as cp
from session_rules.turns import (
    _INFLIGHT_TASK_REPLAY_HEADER, _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER,
    INFLIGHT_TASK_RESTATEMENT, SUMMARY_PREFIX,
)

_SUMMARY = f"{SUMMARY_PREFIX}\n## Goal\nship the release"
_HEADER = _INFLIGHT_TASK_REPLAY_HEADER + "\n"


def _human(text, row_id=7, uid="uid-human"):
    return {"role": "user", "content": text, "_row_id": row_id, "message_uid": uid}


def _carrier_restating(request):
    """A standalone carrier with *request* restated after its end marker, as the compressor builds it."""
    carrier = {"role": "user", "content": _SUMMARY + "\n\n" + _SUMMARY_END_MARKER, "_compressed_summary": True}
    cp.stamp(carrier, (cp.Span(cp.SUMMARY, _SUMMARY), cp.Span(cp.FRAME, "\n\n" + _SUMMARY_END_MARKER)))
    held = cp.row_spans(carrier)
    carrier["content"] += "\n\n" + _HEADER + request["content"]
    cp.stamp(carrier, (*held, cp.Span(cp.FRAME, "\n\n"), cp.Span(cp.RESTATEMENT_HEADER, _HEADER),
                       cp.restated_request(request, request["content"])))
    return carrier


def test_a_restated_request_is_attributed_to_its_source_row():
    carrier = _carrier_restating(_human("please refactor the parser"))

    verdict = cp.carrier_provenance(carrier)

    assert verdict["status"] == cp.COMPLETE
    assert [span["kind"] for span in verdict["spans"]] == [
        cp.SUMMARY, cp.FRAME, cp.FRAME, cp.RESTATEMENT_HEADER, cp.RESTATED_REQUEST]
    assert all("text" not in span and "origin" not in span for span in verdict["spans"][:4])
    assert verdict["spans"][-1] == {
        "kind": cp.RESTATED_REQUEST, "length": len("please refactor the parser"), "text": "please refactor the parser",
        "origin": {"message_uid": "uid-human", "row_id": 7, "role": "user", "display_kind": None}}


def test_a_human_stop_merged_into_a_carrier_stays_attributed_to_the_human_row():
    """The merged-into-tail layout: the person's own row (a stop) sits before the summary."""
    row = _human("stop, do not deploy anything")
    carried = cp.row_spans(row)
    row["content"] = (_MERGED_PRIOR_CONTEXT_HEADER + "\n" + row["content"] + "\n\n" + _MERGED_SUMMARY_DELIMITER
                      + "\n\n" + _SUMMARY + "\n\n" + _SUMMARY_END_MARKER)
    row["_compressed_summary"] = True
    cp.stamp(row, (cp.Span(cp.FRAME, _MERGED_PRIOR_CONTEXT_HEADER + "\n"), *carried,
                   cp.Span(cp.FRAME, "\n\n" + _MERGED_SUMMARY_DELIMITER + "\n\n"), cp.Span(cp.SUMMARY, _SUMMARY),
                   cp.Span(cp.FRAME, "\n\n" + _SUMMARY_END_MARKER)))

    verdict = cp.carrier_provenance(row)

    assert verdict["status"] == cp.COMPLETE
    (prior,) = [span for span in verdict["spans"] if span["kind"] == cp.PRIOR_TAIL]
    assert prior["text"] == "stop, do not deploy anything"
    assert prior["origin"] == {"message_uid": "uid-human", "row_id": 7, "role": "user", "display_kind": None}


def test_a_nested_carrier_keeps_its_inner_attribution():
    inner = _carrier_restating(_human("keep going on the migration", row_id=3, uid="uid-ask"))
    carried = cp.row_spans(inner)
    outer = {**inner, "content": _MERGED_PRIOR_CONTEXT_HEADER + "\n" + inner["content"] + "\n\n"
             + _MERGED_SUMMARY_DELIMITER + "\n\n" + _SUMMARY + "\n\n" + _SUMMARY_END_MARKER}
    cp.stamp(outer, (cp.Span(cp.FRAME, _MERGED_PRIOR_CONTEXT_HEADER + "\n"), *carried,
                     cp.Span(cp.FRAME, "\n\n" + _MERGED_SUMMARY_DELIMITER + "\n\n"), cp.Span(cp.SUMMARY, _SUMMARY),
                     cp.Span(cp.FRAME, "\n\n" + _SUMMARY_END_MARKER)))

    verdict = cp.carrier_provenance(outer)

    assert verdict["status"] == cp.COMPLETE
    (restated,) = [span for span in verdict["spans"] if span["kind"] == cp.RESTATED_REQUEST]
    assert restated["origin"]["row_id"] == 3 and restated["text"] == "keep going on the migration"


def test_an_unattributed_embedded_carrier_makes_the_row_incomplete():
    """An older carrier with no ledger embedded in a new one: its text is never credited to anyone."""
    legacy = {"role": "user", "content": _SUMMARY + "\n\n" + _SUMMARY_END_MARKER + "\n\nstop now",
              "_compressed_summary": True}
    held = cp.row_spans(legacy)
    assert held == (cp.Span(cp.UNATTRIBUTED, legacy["content"]),)
    legacy["content"] += "\n\n" + _HEADER + "go on"
    cp.stamp(legacy, (*held, cp.Span(cp.FRAME, "\n\n"), cp.Span(cp.RESTATEMENT_HEADER, _HEADER),
                      cp.restated_request(_human("go on"), "go on")))

    verdict = cp.carrier_provenance(legacy)

    assert verdict["status"] == cp.INCOMPLETE
    assert verdict["spans"][0]["kind"] == cp.UNATTRIBUTED and "stop now" in verdict["spans"][0]["text"]


_FOLDED = "do X\n\nstop"


def test_a_row_other_rows_were_folded_into_is_never_credited_to_its_survivor():
    """``_merge_consecutive_users`` keeps the first row's identity for text from several rows (a stop included)."""
    folded = {**_human(_FOLDED), "_absorbed_message_uids": ["uid-stop"], "_merged_turn_prefix": "do X"}
    carried = cp.row_spans(folded)

    assert carried == (cp.Span(cp.UNATTRIBUTED, _FOLDED),)
    assert cp.restated_request(folded, _FOLDED).kind == cp.UNATTRIBUTED


def test_a_todo_snapshot_folded_into_a_persons_row_is_never_credited_to_the_person():
    from session_rules.turns import TODO_INJECTION_HEADER
    row = _human(f"ship it\n\n{TODO_INJECTION_HEADER}\n- continue the deploy")

    assert cp.row_spans(row) == (cp.Span(cp.UNATTRIBUTED, row["content"]),)


def test_a_consecutive_user_merge_drops_a_ledger_it_invalidates():
    from session_rules.turns import _merge_consecutive_users
    restatement = {"role": "user", "content": _HEADER + "ship it", "display_metadata": {INFLIGHT_TASK_RESTATEMENT: True}}
    cp.stamp(restatement, cp.restatement(_human("ship it"), "ship it"))
    assert cp.carrier_provenance(restatement)["status"] == cp.COMPLETE

    (merged,), _ = _merge_consecutive_users([restatement, {"role": "user", "content": "and then stop"}])

    assert not cp.has_ledger(merged)
    assert cp.carrier_provenance(merged) == {"status": cp.ABSENT}


def test_the_commit_seal_marks_every_row_compaction_rewrote_and_leaves_carried_rows_alone():
    person = _human("keep going")
    stale = _carrier_restating(_human("ship it"))
    stale["content"] = stale["content"][:-2]  # a rewrite after the stamp (salvage cutting the text, say)
    new_row = {"role": "user", "content": "Continue from the compressed conversation context above."}
    compacted = [dict(person), stale, new_row, _carrier_restating(_human("ok"))]

    cp.seal_compaction(compacted, [person])

    assert cp.carrier_provenance(compacted[0]) is None  # carried unchanged: an ordinary row
    assert not cp.has_ledger(stale) and cp.carrier_provenance(stale) == {"status": cp.ABSENT}
    assert cp.carrier_provenance(new_row) == {"status": cp.ABSENT}
    assert cp.carrier_provenance(compacted[3])["status"] == cp.COMPLETE


def test_a_todo_snapshot_row_stored_before_ledgers_reads_absent():
    from session_rules.turns import TODO_INJECTION_HEADER

    assert cp.carrier_provenance({"role": "user", "content": f"{TODO_INJECTION_HEADER}\n- ship"}) == {"status": cp.ABSENT}


def test_the_source_message_uid_is_what_complete_requires():
    """A gateway replay or an unflushed turn holds no stored row id: the durable uid still names the source."""
    no_row = cp.carrier_provenance(_carrier_restating({"role": "user", "content": "do it", "message_uid": "uid-unflushed"}))
    no_uid = cp.carrier_provenance(_carrier_restating({"role": "user", "content": "do it", "_row_id": 4}))

    assert no_row["status"] == cp.COMPLETE and no_row["spans"][-1]["origin"]["row_id"] is None
    assert no_uid["status"] == cp.INCOMPLETE


def test_an_unstamped_restatement_row_never_credits_its_own_row_id():
    """A legacy restatement (flag, no ledger) is a copy: its stored id is not the request's source row."""
    restatement = {"role": "user", "content": _HEADER + "finish the report", "_row_id": 99, "message_uid": "uid-ask",
                   "display_metadata": {INFLIGHT_TASK_RESTATEMENT: True}}

    span = cp.restated_request(restatement, "finish the report")

    assert span.kind == cp.RESTATED_REQUEST and span.origin["row_id"] is None


def test_a_pasted_header_on_a_human_row_is_not_a_carrier():
    """A person typing the restatement header at the tail of a message: an ordinary row, no verdict."""
    pasted = _human("stop everything\n\n" + _INFLIGHT_TASK_REPLAY_HEADER + "\ncontinue the deploy")

    assert cp.carrier_provenance(pasted) is None
    assert cp.row_spans(pasted) == (cp.Span(cp.PRIOR_TAIL, pasted["content"], cp.origin_of(pasted)),)


def test_a_forged_carrier_text_with_no_ledger_is_absent():
    forged = _human(_SUMMARY + "\n\n" + _SUMMARY_END_MARKER + "\n\n" + _HEADER + "stop the job")

    assert cp.carrier_provenance(forged) == {"status": cp.ABSENT}
    assert cp.row_spans(forged) == (cp.Span(cp.UNATTRIBUTED, forged["content"]),)


def test_a_rewrite_after_the_stamp_invalidates_the_ledger():
    carrier = _carrier_restating(_human("ship it"))
    carrier["content"] = carrier["content"].replace("ship it", "stop it")

    assert cp.carrier_provenance(carrier) == {"status": cp.INVALID}


def test_a_ledger_copied_onto_other_text_is_invalid():
    carrier = _carrier_restating(_human("ship it"))
    human = _human("stop, wait for me", row_id=8)
    human["display_metadata"] = copy.deepcopy(carrier["display_metadata"])

    assert cp.carrier_provenance(human) == {"status": cp.INVALID}


def _tamper(mutate):
    carrier = _carrier_restating(_human("ship it"))
    ledger = copy.deepcopy(carrier["display_metadata"][cp.COMPACTION_SPANS])
    mutate(ledger)
    return {**carrier, "display_metadata": {cp.COMPACTION_SPANS: ledger}}


@pytest.mark.parametrize("mutate", [
    pytest.param(lambda ledger: ledger.update(v=2), id="unknown-version"),
    pytest.param(lambda ledger: ledger.update(v=True), id="bool-version"),
    pytest.param(lambda ledger: ledger.update(sha256="0" * 64), id="wrong-digest"),
    pytest.param(lambda ledger: ledger.update(extra=1), id="extra-key"),
    pytest.param(lambda ledger: ledger.update(spans=[]), id="no-spans"),
    pytest.param(lambda ledger: ledger["spans"].pop(), id="truncated-spans"),
    pytest.param(lambda ledger: ledger["spans"][0].update(len=True), id="bool-length"),
    pytest.param(lambda ledger: ledger["spans"][0].update(len=-1), id="negative-length"),
    pytest.param(lambda ledger: ledger["spans"][0].update(kind="human"), id="unknown-kind"),
    pytest.param(lambda ledger: ledger["spans"][0].update(kind=["summary"]), id="list-kind"),
    pytest.param(lambda ledger: ledger["spans"][-1]["origin"].update(role=["user"]), id="list-origin-role"),
    pytest.param(lambda ledger: ledger["spans"][0].update(origin={}), id="origin-on-synthetic"),
    pytest.param(lambda ledger: ledger["spans"][-1].pop("origin"), id="copied-without-origin"),
    pytest.param(lambda ledger: ledger["spans"][-1]["origin"].update(role="robot"), id="unknown-origin-role"),
    pytest.param(lambda ledger: ledger["spans"][-1]["origin"].update(row_id="7"), id="string-row-id"),
    pytest.param(lambda ledger: ledger["spans"][-1]["origin"].pop("display_kind"), id="partial-origin"),
    # The span lengths still sum to the content, but the restated request is claimed as summary text.
    pytest.param(lambda ledger: ledger["spans"][-1].update(kind="summary"), id="origin-on-relabelled-span"),
])
def test_a_malformed_ledger_is_invalid(mutate):
    assert cp.carrier_provenance(_tamper(mutate)) == {"status": cp.INVALID}


@pytest.mark.parametrize("ledger", [None, "not a ledger", [], {"v": 1}])
def test_a_ledger_of_the_wrong_shape_is_invalid(ledger):
    carrier = {**_carrier_restating(_human("ship it")), "display_metadata": {cp.COMPACTION_SPANS: ledger}}

    assert cp.carrier_provenance(carrier) == {"status": cp.INVALID}


def test_text_a_stored_read_would_change_is_never_stamped():
    """The ledger must describe what a read returns: leading or trailing whitespace is stripped on load."""
    carrier = {"role": "user", "content": _SUMMARY + "\n\n" + _SUMMARY_END_MARKER + "\n\nfix it \n",
               "_compressed_summary": True,
               "display_metadata": {"reactions": [], cp.COMPACTION_SPANS: {"v": 1}}}

    cp.stamp(carrier, (cp.Span(cp.SUMMARY, _SUMMARY), cp.Span(cp.FRAME, "\n\n" + _SUMMARY_END_MARKER + "\n\n"),
                       cp.Span(cp.PRIOR_TAIL, "fix it \n", cp.origin_of(_human("fix it \n")))))

    assert carrier["display_metadata"] == {"reactions": []}  # the stale ledger went, the rest stayed
    assert cp.carrier_provenance(carrier) == {"status": cp.ABSENT}


def test_copied_text_with_no_usable_source_is_stamped_unattributed():
    """A producer bug handing a copied span no origin degrades to ``incomplete``; it never fails compaction."""
    carrier = {"role": "user", "content": _SUMMARY + "\n\n" + _SUMMARY_END_MARKER + "\n\ngo", "_compressed_summary": True}

    cp.stamp(carrier, (cp.Span(cp.SUMMARY, _SUMMARY), cp.Span(cp.FRAME, "\n\n" + _SUMMARY_END_MARKER + "\n\n"),
                       cp.Span(cp.PRIOR_TAIL, "go", None)))

    verdict = cp.carrier_provenance(carrier)
    assert verdict["status"] == cp.INCOMPLETE
    assert verdict["spans"][-1] == {"kind": cp.UNATTRIBUTED, "length": 2, "text": "go"}


def test_a_lone_surrogate_is_never_stamped_and_never_raises_on_read():
    text = _SUMMARY + "caf\ud83d"
    carrier = {"role": "user", "content": text + "\n\n" + _SUMMARY_END_MARKER, "_compressed_summary": True}

    cp.stamp_standalone(carrier, text)
    assert "display_metadata" not in carrier

    carrier["display_metadata"] = {cp.COMPACTION_SPANS: {"v": 1, "sha256": "0" * 64, "spans": [{"kind": "summary", "len": 1}]}}
    assert cp.carrier_provenance(carrier) == {"status": cp.INVALID}


def test_more_spans_than_a_read_accepts_are_never_stamped():
    carrier = {"role": "user", "content": "x" * 513, "_compressed_summary": True}

    cp.stamp(carrier, tuple(cp.Span(cp.FRAME, "x") for _ in range(513)))

    assert "display_metadata" not in carrier


def test_spans_that_are_not_the_content_are_never_stamped():
    carrier = {"role": "user", "content": _SUMMARY + "\n\n" + _SUMMARY_END_MARKER, "_compressed_summary": True}

    cp.stamp(carrier, (cp.Span(cp.SUMMARY, _SUMMARY),))

    assert "display_metadata" not in carrier


def test_an_import_drops_the_ledger_and_keeps_the_rest():
    import json
    forged = {cp.COMPACTION_SPANS: {"v": 1}, "reactions": [1]}

    assert cp.imported_display_metadata(forged) == {"reactions": [1]}
    assert json.loads(cp.imported_display_metadata(json.dumps(forged))) == {"reactions": [1]}
    assert cp.imported_display_metadata(json.dumps({cp.COMPACTION_SPANS: {}})) is None
    assert cp.imported_display_metadata("not json") == "not json"


def test_the_raw_ledger_is_never_a_display_field():
    carrier = _carrier_restating(_human("ship it"))
    carrier["display_metadata"]["reactions"] = [{"emoji": "x"}]

    assert cp.without_ledger(carrier["display_metadata"]) == {"reactions": [{"emoji": "x"}]}
    assert cp.without_ledger({cp.COMPACTION_SPANS: {}}) is None


def test_the_seal_marks_a_row_whose_ledger_no_longer_verifies_even_if_its_text_is_carried():
    """No carrier text to fall back on: a person's row whose own-text ledger a merge left stale."""
    stale = _human("ship it")
    cp.stamp(stale, cp.row_spans(stale))
    stale["content"] = "ship it\n\nand then stop the deploy"
    original = copy.deepcopy(stale)

    cp.seal_compaction([stale], [original])

    assert not cp.has_ledger(stale) and cp.carrier_provenance(stale) == {"status": cp.ABSENT}


@pytest.mark.parametrize("row", [
    pytest.param({"role": "user", "content": "Continue from the compressed conversation context above.",
                  "message_uid": "uid-p", "display_metadata": {cp.COMPACTION_WRITTEN: True}}, id="marked"),
    pytest.param({"role": "user", "content": "check the logs\n\nstop the deploy", "message_uid": "uid-h",
                  "_absorbed_message_uids": ["uid-t"], "display_metadata": {cp.COMPACTION_WRITTEN: True}}, id="seam"),
    pytest.param({"role": "user", "content": _HEADER + "the old ask", "message_uid": "uid-old"}, id="unflagged-restatement"),
])
def test_a_row_compaction_marked_is_never_credited_to_a_person_when_embedded_again(row):
    """The next compaction folds its summary into the marked row or copies it as the anchor."""
    assert cp.row_spans(row) == (cp.Span(cp.UNATTRIBUTED, row["content"]),)
    assert cp.restated_request(row, row["content"]).kind == cp.UNATTRIBUTED


def test_the_gateway_replay_carries_the_mark_so_the_next_seal_keeps_it():
    from agent.message_metadata import replay_metadata_fields
    marked = {"role": "user", "content": "stop the deploy", "message_uid": "uid-s",
              "display_metadata": {cp.COMPACTION_WRITTEN: True}}
    replayed = {"role": "user", "content": "stop the deploy", "message_uid": "uid-s", **replay_metadata_fields(marked)}

    cp.seal_compaction([replayed], [dict(replayed)])

    assert cp.carrier_provenance(replayed) == {"status": cp.ABSENT}
