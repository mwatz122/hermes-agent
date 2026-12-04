"""Contract cases for the oldest-first keyset listing: ``SessionOrder.STARTED_AT_ASC`` with ``SessionQuery.after`` and
``SessionListEntry.order_key`` (``persistence/conversation/sessions.py``), the order ``session.list``'s complete stored
walk pages. Each case pins one behaviour on both backends."""

from __future__ import annotations

import pytest

from persistence import SessionId
from persistence.conversation.sessions import END_REASON_COMPRESSION, NewSession, SessionOrder, SessionQuery, SessionWindow
from tests.contracts._scopes import MEDIA_ROOT
from tests.contracts.authority.test_bindings_contract import begin
from tests.contracts.conversation.test_local_lineage_contract import _local, _reset

OLDEST = SessionQuery(order=SessionOrder.STARTED_AT_ASC)
WINDOW = SessionWindow(limit=50)
T0 = 1_767_268_800.0
# Outside the trusted epoch window: a garbage double salvaged from a damaged page.
UNTRUSTED = 5e246


def _walk(store, after, window=WINDOW):
    return store.sessions.list_sessions(SessionQuery(order=SessionOrder.STARTED_AT_ASC, after=after), window)


def _walk_one_at_a_time(store):
    """Every row of a walk that resumes after each row's ``order_key``, one row per read."""
    walked, after = [], None
    while page := _walk(store, after, SessionWindow(limit=1)):
        walked.append(page[0].session.session_id)
        after = page[0].order_key
        assert len(walked) < 50
    return walked


def test_oldest_first_sorts_on_the_order_key_and_after_resumes_past_it(backend, scope_a):
    # CONTRACT: rows come oldest first by their stored (started_at, id); ``after`` keeps exactly the rows past it.
    store = backend.open(scope_a)
    for n in range(6):
        store.sessions.create(NewSession(session_id=SessionId(f"k-{n}"), source="cli"))
    listed = store.sessions.list_sessions(OLDEST, WINDOW)
    keys = [entry.order_key for entry in listed]
    assert keys == sorted(keys)
    assert [key[1] for key in keys] == [entry.session.session_id for entry in listed] == [f"k-{n}" for n in range(6)]
    for i, key in enumerate(keys):
        assert [entry.order_key for entry in _walk(store, key)] == keys[i + 1:]


def test_only_an_oldest_first_listing_carries_order_keys(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SessionId("only"), source="cli"))
    for order in (SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE):
        assert [entry.order_key for entry in store.sessions.list_sessions(SessionQuery(order=order), WINDOW)] == [None]


def test_a_walk_resumes_on_the_stored_cell_however_it_decodes(backend, scope_a):
    # CONTRACT: the key is the stored cell, not the decoded instant: a sub-microsecond start (the decoded instant
    # rounds it) or an untrusted one (decoded to the floor) still resumes exactly once past its own row.
    store = backend.open(scope_a)
    for sid in ("u-a", "u-b", "u-c", "u-d"):
        store.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
    rows = backend.scope_store(scope_a)["sessions"]
    rows["u-a"]["started_at"] = T0
    rows["u-b"]["started_at"] = UNTRUSTED
    rows["u-c"]["started_at"] = T0 + 0.1234564
    rows["u-d"]["started_at"] = T0 + 0.1234566
    assert _walk_one_at_a_time(store) == ["u-a", "u-c", "u-d", "u-b"]


def test_a_walk_orders_mixed_stored_cells_as_sqlite_compares_them(backend, scope_a):
    # CONTRACT: numbers (an infinite one included) sort before a damaged text cell, and the walk resumes past each.
    store = backend.open(scope_a)
    for sid in ("m-a", "m-b", "m-c", "m-d"):
        store.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
    rows = backend.scope_store(scope_a)["sessions"]
    rows["m-a"]["started_at"] = T0 + 1
    rows["m-b"]["started_at"] = "damaged"
    rows["m-c"]["started_at"] = float("inf")
    rows["m-d"]["started_at"] = T0
    assert _walk_one_at_a_time(store) == ["m-d", "m-a", "m-c", "m-b"]


def test_a_keyset_walk_is_not_shifted_by_rows_leaving_behind_it(backend, scope_a):
    # CONTRACT: hiding, archiving or deleting rows the walk already passed never makes it skip one it has not.
    store = backend.open(scope_a)
    for n in range(8):
        store.sessions.create(NewSession(session_id=SessionId(f"w-{n}"), source="cli"))
    whole = [entry.session.session_id for entry in store.sessions.list_sessions(OLDEST, WINDOW)]
    page = store.sessions.list_sessions(OLDEST, SessionWindow(limit=3))
    store.sessions.set_hidden(page[0].session.session_id, True)
    store.sessions.set_archived(page[1].session.session_id, True)
    store.sessions.delete(page[2].session.session_id, media_root=MEDIA_ROOT)
    rest = [entry.session.session_id for entry in _walk(store, page[-1].order_key)]
    assert rest == whole[3:]


def test_a_compression_root_is_keyed_on_its_own_stored_row(backend, scope_a):
    # CONTRACT: a projected root surfaces its tip's id, but its order_key names the root's stored row; a walk past
    # that key lists neither the root nor its tip again.
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SessionId("c-1-root"), source="cli"))
    store.sessions.end(SessionId("c-1-root"), END_REASON_COMPRESSION)
    store.sessions.create(NewSession(session_id=SessionId("c-2-tip"), source="cli", parent_session_id=SessionId("c-1-root")))
    store.sessions.create(NewSession(session_id=SessionId("c-3-later"), source="cli"))
    listed = store.sessions.list_sessions(OLDEST, WINDOW)
    assert [(entry.session.session_id, entry.lineage_root_id) for entry in listed] == [("c-2-tip", "c-1-root"), ("c-3-later", None)]
    assert listed[0].order_key[1] == "c-1-root"
    assert [entry.session.session_id for entry in _walk(store, listed[0].order_key)] == ["c-3-later"]


def test_a_local_reset_mid_walk_lists_its_new_segment_past_the_cursor(backend, scope_a):
    # CONTRACT: a reset of a conversation the walk has not reached yet drops the superseded segment before the page
    # is cut and lists the new segment, keyed on its own (later) start, after the cursor: the conversation is not
    # skipped.
    store = backend.open(scope_a)
    for n in range(4):
        store.sessions.create(NewSession(session_id=SessionId(f"r-w{n}"), source="cli"))
    epoch = begin(store)
    owner, binding = _local(store, epoch, "req-walk")
    rows = backend.scope_store(scope_a)["sessions"]
    for n in range(4):
        rows[f"r-w{n}"]["started_at"] = T0 + n
    rows[owner]["started_at"] = T0 + 10
    first = store.sessions.list_sessions(OLDEST, SessionWindow(limit=2))
    assert [entry.session.session_id for entry in first] == ["r-w0", "r-w1"]
    _reset(store, epoch, owner, "r-segment", binding)
    rest = [entry.session.session_id for entry in _walk(store, first[-1].order_key)]
    assert rest == ["r-w2", "r-w3", "r-segment"]


def test_after_pages_the_oldest_first_order_only():
    # CONTRACT: a keyset over any other order is refused where the query is built.
    for order in (SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE):
        with pytest.raises(ValueError):
            SessionQuery(order=order, after=(1.0, SessionId("x")))


def test_pins_are_refused_with_the_oldest_first_order():
    # CONTRACT: pins are appended after a page, out of key order and without an order_key, so a walk would skip.
    with pytest.raises(ValueError):
        SessionQuery(order=SessionOrder.STARTED_AT_ASC, include_pinned=True)


@pytest.mark.parametrize("text_filter", [{"search_text": "x"}, {"id_query": "x"}])
def test_text_filters_are_refused_with_the_oldest_first_order(text_filter):
    # CONTRACT: search_text and id_query filter LAST_ACTIVE only; with the keyset order they are refused, never a
    # silently unfiltered walk.
    with pytest.raises(ValueError):
        SessionQuery(order=SessionOrder.STARTED_AT_ASC, **text_filter)
