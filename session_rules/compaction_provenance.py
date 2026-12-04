"""Producer-owned per-span provenance for compaction carriers (#162479).

A compaction carrier is one stored row holding text from several authors: the compressor's summary and
framing, and the real content of the tail row it was merged into or the in-flight request it restated.
The row-level ``_compressed_summary`` flag cannot say which part is which, and the display projection
(``project_compaction_message_for_display``) finds the parts by splitting on marker text a person can
also type. A reader deciding whether a person said something (a human stop) needs the producer's own
account of every span, bound to the exact text it describes.

The ``ContextCompressor`` writes that account, the *ledger*, into the carrier's ``display_metadata``
under :data:`COMPACTION_SPANS` at the moment it builds the text: an ordered list of spans that tiles the
content exactly, each with its kind and, for content that came from another row, that row's
``message_uid``, stored row id, role and display kind. A digest of the content binds the ledger to it:
it proves the text is unchanged, never who wrote the ledger. That comes from the write paths: only the
producer writes the key (no client RPC accepts ``display_metadata``, and a session import drops it,
:func:`imported_display_metadata`). The ledger is only written for string content already in the form a stored read returns (sanitized, stripped), so the
stored row verifies against what every read loads.

:func:`carrier_provenance` is the read side. It never trusts the ledger: any rewrite of the content
after the stamp, a malformed or truncated ledger, or a span the producer could not attribute turns the
verdict into something other than ``complete``. Readers apply their own policy to each attributed
span's original role and display kind; anything short of ``complete`` must be treated as unknown.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping, Optional

from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS,
    COMPACTION_SPANS,
    INFLIGHT_TASK_RESTATEMENT,
    MERGED_TURN_PREFIX,
    STEER_DISPLAY_KIND,
    STORED_DISPLAY_KIND,
    _INFLIGHT_TASK_REPLAY_HEADER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    TODO_INJECTION_HEADER,
    _is_synthetic_compression_user_turn,
    drop_compaction_spans,
    is_compaction_summary_message,
    message_uid_or_none,
    restates_inflight_request,
    sanitize_context,
)

# The ledger rides in ``display_metadata[COMPACTION_SPANS]``: persisted with the row, never sent to a model
# (``display_metadata`` is persistence-only) and stripped from every display projection.
LEDGER_VERSION = 1
# Set on every row compaction wrote or rewrote without a ledger that verifies (:func:`seal_compaction`, and the
# anchor merge, whose ledger a later consecutive-user merge may drop): it reads ``absent``, never as an ordinary row.
COMPACTION_WRITTEN = "compaction_written"

# Text compaction wrote: the summary, its fixed framing, the in-flight restatement header, the todo snapshot.
SUMMARY = "summary"
FRAME = "frame"
RESTATEMENT_HEADER = "restatement_header"
TODO_SNAPSHOT = "todo_snapshot"
SYNTHETIC_KINDS = frozenset({SUMMARY, FRAME, RESTATEMENT_HEADER, TODO_SNAPSHOT})
# Text copied from another row, with that row's origin: a carried tail row's content (before the summary
# in the merged layout, after the end marker in the leading layout) and a restated in-flight request.
PRIOR_TAIL = "prior_tail"
RESTATED_REQUEST = "restated_request"
ATTRIBUTED_KINDS = frozenset({PRIOR_TAIL, RESTATED_REQUEST})
# Text the producer embedded but could not attribute (an older carrier with no ledger, say).
UNATTRIBUTED = "unattributed"
_KINDS = SYNTHETIC_KINDS | ATTRIBUTED_KINDS | {UNATTRIBUTED}

# Verdicts. Only ``complete`` proves every span; every other one means "do not infer authorship".
COMPLETE = "complete"
INCOMPLETE = "incomplete"
ABSENT = "absent"
INVALID = "invalid"
TRUNCATED = "truncated"

_ROLES = frozenset({"user", "assistant", "tool", "system"})
_ORIGIN_KEYS = frozenset({"message_uid", "row_id", "role", "display_kind"})
_LEDGER_KEYS = frozenset({"v", "sha256", "spans"})
_MAX_SPANS = 512


@dataclass(frozen=True)
class Span:
    """One run of a carrier's text: its kind, the text itself, and the source row of copied text."""

    kind: str
    text: str
    origin: Optional[Mapping[str, Any]] = None


def _digest(text: str) -> str:
    # ``surrogatepass``: a read never raises on text a stamp would have refused (``_loaded_form``).
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _loaded_form(text: str) -> bool:
    """True when a stored read hands *text* back unchanged (``_loaded_view_content``). A lone surrogate
    (scraped tool output, a broken model reply) never does: the store writes it as U+FFFD."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return sanitize_context(text).strip() == text


def origin_of(message: Mapping[str, Any]) -> dict[str, Any]:
    """Where a row's text came from, as the producer holds it: durable uid, stored id, role, display kind."""
    row_id = message.get("_row_id")
    # A messaging-gateway replay keeps the stored type aside, not as ``display_kind`` (STORED_DISPLAY_KIND).
    display_kind = message.get("display_kind") or message.get(STORED_DISPLAY_KIND)
    return {
        "message_uid": message_uid_or_none(message),
        "row_id": row_id if type(row_id) is int and row_id > 0 else None,
        "role": message["role"] if isinstance(message.get("role"), str) and message["role"] in _ROLES else None,
        "display_kind": display_kind if isinstance(display_kind, str) and display_kind else None,
    }


def _ledger(metadata: Any) -> Any:
    return metadata.get(COMPACTION_SPANS) if isinstance(metadata, Mapping) else None


def _valid_origin(origin: Any) -> bool:
    if not isinstance(origin, Mapping) or set(origin) != _ORIGIN_KEYS:
        return False
    uid, row_id, display_kind = origin["message_uid"], origin["row_id"], origin["display_kind"]
    return ((uid is None or (isinstance(uid, str) and uid != ""))
            and (row_id is None or (type(row_id) is int and row_id > 0))
            and isinstance(origin["role"], str) and origin["role"] in _ROLES
            and (display_kind is None or (isinstance(display_kind, str) and display_kind != "")))


def _verified_spans(content: Any, ledger: Any) -> Optional[list[Span]]:
    """The ledger's spans with their text when it is well formed and describes exactly *content*, else None."""
    if not isinstance(content, str) or not isinstance(ledger, Mapping) or set(ledger) != _LEDGER_KEYS:
        return None
    raw_spans = ledger["spans"]
    if (ledger["v"] != LEDGER_VERSION or type(ledger["v"]) is not int or ledger["sha256"] != _digest(content)
            or not isinstance(raw_spans, list) or not raw_spans or len(raw_spans) > _MAX_SPANS):
        return None
    spans, offset = [], 0
    for raw in raw_spans:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("kind"), str) or raw["kind"] not in _KINDS:
            return None
        kind, length = raw["kind"], raw.get("len")
        if type(length) is not int or length < 0:
            return None
        if kind in ATTRIBUTED_KINDS:
            if set(raw) != {"kind", "len", "origin"} or not _valid_origin(raw["origin"]):
                return None
        elif set(raw) != {"kind", "len"}:
            return None
        spans.append(Span(kind, content[offset:offset + length], raw.get("origin")))
        offset += length
    return spans if offset == len(content) else None


def _marked_written(message: Mapping[str, Any]) -> bool:
    metadata = message.get("display_metadata")
    return isinstance(metadata, Mapping) and metadata.get(COMPACTION_WRITTEN) is True


def _folded(message: Mapping[str, Any]) -> bool:
    """A row other rows were merged into: its text is several rows', its identity only the survivor's."""
    return bool(message.get(ABSORBED_MESSAGE_UIDS) or message.get("_absorbed_row_ids") or message.get(MERGED_TURN_PREFIX))


def row_spans(message: Mapping[str, Any], kind: str = PRIOR_TAIL) -> Optional[tuple[Span, ...]]:
    """*message*'s current content as spans for embedding in a carrier; None when it is not plain text.

    A row with a verified ledger (an earlier carrier or restatement) keeps its own spans; a carrier
    without one is unattributed; the producer-flagged standalone restatement splits into its header and
    the restated request; any other row is one *kind* span attributed to the row itself."""
    content = message.get("content")
    if not isinstance(content, str):
        return None
    proven = _verified_spans(content, _ledger(message.get("display_metadata")))
    if proven is not None:
        return tuple(proven)
    # A todo snapshot folded into a person's row has no record of its own: never credit it to the person.
    metadata = message.get("display_metadata")
    flagged_restatement = isinstance(metadata, Mapping) and metadata.get(INFLIGHT_TASK_RESTATEMENT) is True
    if (is_compaction_summary_message(message) or _folded(message) or TODO_INJECTION_HEADER in content
            or _marked_written(message) or _is_synthetic_compression_user_turn(message)
            # a restatement stored before the producer flag existed (or pasted): compaction's frame, no account
            or (restates_inflight_request(message) and not flagged_restatement)):
        return (Span(UNATTRIBUTED, content),)
    origin = origin_of(message)
    if origin["role"] is None:
        return (Span(UNATTRIBUTED, content),)
    header = _INFLIGHT_TASK_REPLAY_HEADER + "\n"
    if flagged_restatement and content.startswith(header):
        # An unstamped restatement row: its own stored id is the copy's, not the request's source row.
        return Span(RESTATEMENT_HEADER, header), Span(RESTATED_REQUEST, content[len(header):], {**origin, "row_id": None})
    return (Span(kind, content, origin),)


def restated_request(source: Mapping[str, Any], text: str) -> Span:
    """The span for *text*, an in-flight request the compressor restates from the row *source*.

    A plain row is the request's own source, whatever form of it the compressor restates (the typed ask,
    say). A row with spans (an earlier restatement or a carrier holding one) passes on the origin of its
    one restated request with exactly this text; anything else is unattributed."""
    spans = row_spans(source, RESTATED_REQUEST) or ()
    metadata = source.get("display_metadata")
    ledgered = isinstance(metadata, Mapping) and COMPACTION_SPANS in metadata
    if len(spans) == 1 and spans[0].kind == RESTATED_REQUEST and not ledgered:
        return Span(RESTATED_REQUEST, text, spans[0].origin)
    matches = [span for span in spans if span.kind == RESTATED_REQUEST and span.text == text]
    return Span(RESTATED_REQUEST, text, matches[0].origin) if len(matches) == 1 else Span(UNATTRIBUTED, text)


def _ledger_entry(span: Span) -> dict[str, Any]:
    if span.kind not in ATTRIBUTED_KINDS:
        return {"kind": span.kind, "len": len(span.text)}
    # Copied text with no usable source is written as such: the row then reads incomplete, never invalid.
    if not _valid_origin(span.origin):
        return {"kind": UNATTRIBUTED, "len": len(span.text)}
    return {"kind": span.kind, "len": len(span.text), "origin": dict(span.origin)}


def stamp(message: MutableMapping[str, Any], spans: Optional[tuple[Span, ...] | list[Span]]) -> None:
    """Write the ledger for *spans* onto *message*, or remove a stale one.

    Written only when the spans are exactly the message's string content, that content is in its loaded
    form and the spans fit a read's limit; otherwise any ledger the message carried is dropped, so the row
    reads ``absent``. Never raises: a compaction must not fail over its provenance."""
    metadata = message.get("display_metadata")
    if metadata is not None and not isinstance(metadata, Mapping):
        return  # never overwrite metadata this cannot merge into; a ledger is only ever read from a dict
    content = message.get("content")
    if (spans and len(spans) <= _MAX_SPANS and isinstance(content, str)
            and "".join(span.text for span in spans) == content and _loaded_form(content)):
        ledger = {"v": LEDGER_VERSION, "sha256": _digest(content), "spans": [_ledger_entry(span) for span in spans]}
        message["display_metadata"] = {**(metadata if isinstance(metadata, Mapping) else {}), COMPACTION_SPANS: ledger}
        return
    drop_compaction_spans(message)


def stamp_standalone(message: MutableMapping[str, Any], summary: str) -> None:
    """A standalone handoff row: the summary and its end marker."""
    stamp(message, (Span(SUMMARY, summary), Span(FRAME, "\n\n" + _SUMMARY_END_MARKER)))


def stamp_merged(message: MutableMapping[str, Any], carried: Optional[tuple[Span, ...]], summary: str, *,
                 leading: bool) -> None:
    """A tail row the summary was folded into; *carried* is ``row_spans`` of the row before the fold. *leading*:
    the summary leads and the row's own text follows its end marker; otherwise the row's text is the
    delimited prior context before the summary."""
    if carried is None:
        stamp(message, None)
    elif leading:
        stamp(message, (Span(SUMMARY, summary), Span(FRAME, "\n\n" + _SUMMARY_END_MARKER + "\n\n"), *carried))
    else:
        stamp(message, (Span(FRAME, _MERGED_PRIOR_CONTEXT_HEADER + "\n"), *carried,
                        Span(FRAME, "\n\n" + _MERGED_SUMMARY_DELIMITER + "\n\n"), Span(SUMMARY, summary),
                        Span(FRAME, "\n\n" + _SUMMARY_END_MARKER)))


def restatement(source: Mapping[str, Any], text: str) -> tuple[Span, Span]:
    """The restatement header and the restated request *text* (from the row *source*), as the compressor writes them."""
    return Span(RESTATEMENT_HEADER, _INFLIGHT_TASK_REPLAY_HEADER + "\n"), restated_request(source, text)


def stamp_restated_carrier(message: MutableMapping[str, Any], held: Optional[tuple[Span, ...]],
                           restated: tuple[Span, Span]) -> None:
    """A carrier (*held*: its spans before) with a restated request appended after a blank line."""
    stamp(message, held and (*held, Span(FRAME, "\n\n"), *restated))


def has_ledger(message: Mapping[str, Any]) -> bool:
    metadata = message.get("display_metadata")
    return isinstance(metadata, Mapping) and COMPACTION_SPANS in metadata


def stamp_todo_fold(message: MutableMapping[str, Any], held: Optional[tuple[Span, ...]], snapshot: str) -> None:
    """A ledgered row (*held*: its spans before) with the todo snapshot appended; standalone when *held* is ``()``."""
    if held is not None:
        stamp(message, (*held, *((Span(FRAME, "\n\n"),) if held else ()), Span(TODO_SNAPSHOT, snapshot)))
    mark_written(message)  # a merge may later drop the ledger: the row still holds compaction's todo text


def stamp_anchor_merge(target: MutableMapping[str, Any], anchor: Mapping[str, Any], held: Optional[tuple[Span, ...]]) -> None:
    """A scaffolding row (*held*: its spans before) a copy of the person's ask *anchor* was folded in front of."""
    text = anchor.get("content")
    if held is not None and isinstance(text, str) and text:
        stamp(target, (restated_request(anchor, text), Span(FRAME, "\n\n"), *held))
    mark_written(target)


def mark_written(message: MutableMapping[str, Any]) -> None:
    metadata = message.get("display_metadata")
    if metadata is None or isinstance(metadata, Mapping):
        message["display_metadata"] = {**(metadata or {}), COMPACTION_WRITTEN: True}


def stamp_trimmed(message: MutableMapping[str, Any], held: Optional[tuple[Span, ...]]) -> None:
    """Re-stamp a ledgered row (*held*: its spans before) whose trailing synthetic spans were cut off its text."""
    spans, content = list(held or ()), message.get("content")
    while spans and "".join(span.text for span in spans) != content and spans[-1].kind in SYNTHETIC_KINDS:
        spans.pop()
    if spans and "".join(span.text for span in spans) == content:
        stamp(message, spans)


def _row_key(message: Mapping[str, Any]) -> tuple:
    # Rows without a uid share ``None``: a compaction-written copy matching such a row's role and text exactly
    # stays unmarked, which is only possible for text identical to a stored row's.
    return message_uid_or_none(message), message.get("role"), json.dumps(message.get("content"), sort_keys=True, default=str)


def _type_set_aside(message: Mapping[str, Any]) -> bool:
    """A gateway replay row typed as automation in the store whose type this write drops (the store writes only
    ``display_kind``): marked, so neither it nor a person's text merged into it reads as an ordinary person row.
    A steer is the person's own input and stays ordinary."""
    kind = message.get(STORED_DISPLAY_KIND)
    return isinstance(kind, str) and kind != STEER_DISPLAY_KIND and not message.get("display_kind")


def seal_compaction(compacted: list, originals: list) -> None:
    """At the commit boundary: every user or assistant row of *compacted* that compaction wrote or rewrote and
    can't vouch for (no ledger that verifies) is marked :data:`COMPACTION_WRITTEN`, its stale ledger dropped. A
    row carried unchanged from *originals* is left alone. Whatever path wrote a row, none reads as a person's."""
    unchanged = {_row_key(m) for m in originals if isinstance(m, Mapping) and m.get("role") in ("user", "assistant")}
    for message in compacted:
        if not isinstance(message, MutableMapping) or message.get("role") not in ("user", "assistant"):
            continue
        metadata = message.get("display_metadata")
        if isinstance(metadata, Mapping) and COMPACTION_SPANS in metadata:
            if _verified_spans(message.get("content"), metadata[COMPACTION_SPANS]) is not None:
                continue
            # Only compaction writes a ledger: one that no longer verifies marks the row, whatever its text.
            drop_compaction_spans(message)
            mark_written(message)
        elif _row_key(message) not in unchanged or _type_set_aside(message):
            mark_written(message)


def without_ledger(metadata: Any) -> Any:
    """*metadata* as a display projection may show it: the raw ledger is never a wire field."""
    if isinstance(metadata, Mapping) and COMPACTION_SPANS in metadata:
        return {key: value for key, value in metadata.items() if key != COMPACTION_SPANS} or None
    return metadata


def imported_display_metadata(metadata: Any) -> Any:
    """An imported row's ``display_metadata`` (a dict or its JSON text) without a ledger.

    The digest proves only that a ledger matches its text, not who wrote it, and an import is written
    by whoever made the payload (with another store's row ids besides): imported rows never carry one."""
    if isinstance(metadata, str):
        try:
            decoded = json.loads(metadata)
        except ValueError:
            return metadata  # unreadable metadata is no ledger: every read ignores it
        if not (isinstance(decoded, Mapping) and COMPACTION_SPANS in decoded):
            return metadata
        rest = without_ledger(decoded)
        return None if rest is None else json.dumps(rest)
    return without_ledger(metadata)


def _attributed(span: Span) -> bool:
    # The logical message's durable uid names the source; a stored row id is only reported when the producer held
    # one (a gateway replay or an unflushed turn holds none).
    return span.kind in ATTRIBUTED_KINDS and (span.origin or {}).get("message_uid") is not None


def carrier_provenance(message: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The verified provenance of a stored row, for a transcript projection; None for an ordinary row.

    A row is reported when it holds a ledger, reads as a compaction carrier (by flag or content) or as the
    compressor's restatement of an unfinished request. ``{"status": "absent"}``: such a row with no ledger
    (one the compressor could not stamp is never shown as an ordinary row). ``{"status": "invalid"}``: a ledger that is
    malformed or no longer describes the content. ``complete``/``incomplete`` add ``spans``, each
    ``{kind, length}`` plus, for copied or unattributed text, its ``text`` and (copied) its ``origin``;
    ``incomplete`` when any span is unattributed or lacks its source message's uid."""
    if message.get("role") not in ("user", "assistant"):
        return None
    metadata = message.get("display_metadata")
    if not (isinstance(metadata, Mapping) and COMPACTION_SPANS in metadata):
        compaction_written = (isinstance(metadata, Mapping) and metadata.get(COMPACTION_WRITTEN) is True) or (
            is_compaction_summary_message(message) or restates_inflight_request(message)
            # rows stored before ledgers (a todo snapshot, the continuation placeholder), known by content
            or _is_synthetic_compression_user_turn(message))
        return {"status": ABSENT} if compaction_written else None
    spans = _verified_spans(message.get("content"), metadata[COMPACTION_SPANS])
    if spans is None:
        return {"status": INVALID}
    complete = all(span.kind in SYNTHETIC_KINDS or _attributed(span) for span in spans)
    wire = []
    for span in spans:
        item: dict[str, Any] = {"kind": span.kind, "length": len(span.text)}
        if span.kind not in SYNTHETIC_KINDS:
            item["text"] = span.text
        if span.kind in ATTRIBUTED_KINDS:
            item["origin"] = dict(span.origin or {})
        wire.append(item)
    return {"status": COMPLETE if complete else INCOMPLETE, "spans": wire}


__all__ = [
    "ABSENT",
    "ATTRIBUTED_KINDS",
    "COMPACTION_SPANS",
    "COMPACTION_WRITTEN",
    "COMPLETE",
    "FRAME",
    "INCOMPLETE",
    "INVALID",
    "LEDGER_VERSION",
    "PRIOR_TAIL",
    "RESTATED_REQUEST",
    "RESTATEMENT_HEADER",
    "SUMMARY",
    "SYNTHETIC_KINDS",
    "TODO_SNAPSHOT",
    "TRUNCATED",
    "UNATTRIBUTED",
    "Span",
    "carrier_provenance",
    "has_ledger",
    "imported_display_metadata",
    "mark_written",
    "origin_of",
    "restated_request",
    "restatement",
    "row_spans",
    "seal_compaction",
    "stamp",
    "stamp_anchor_merge",
    "stamp_merged",
    "stamp_restated_carrier",
    "stamp_standalone",
    "stamp_todo_fold",
    "stamp_trimmed",
    "without_ledger",
]
