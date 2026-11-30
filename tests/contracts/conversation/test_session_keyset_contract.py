"""Contract cases for the oldest-first keyset listing: ``SessionOrder.STARTED_AT_ASC`` with ``SessionQuery.after``
(``persistence/conversation/sessions.py``), the order ``session.list``'s complete stored walk pages. Each case pins
one behaviour on both backends."""

from __future__ import annotations

import pytest

from persistence import SessionId
from persistence.conversation.sessions import END_REASON_COMPRESSION, NewSession, SessionOrder, SessionQuery, SessionWindow
from tests.contracts._scopes import MEDIA_ROOT

OLDEST = SessionQuery(order=SessionOrder.STARTED_AT_ASC)
WINDOW = SessionWindow(limit=50)


def _key(entry):
    return (entry.session.started_at, entry.lineage_root_id or entry.session.session_id)


def _walk(store, after, window=WINDOW):
    return store.sessions.list_sessions(SessionQuery(order=SessionOrder.STARTED_AT_ASC, after=after), window)


def test_oldest_first_sorts_on_the_start_key_and_after_resumes_past_it(backend, scope_a):
    # CONTRACT: rows come oldest first by (started_at, id); ``after`` keeps exactly the rows whose key sorts past it.
    store = backend.open(scope_a)
    for n in range(6):
        store.sessions.create(NewSession(session_id=SessionId(f"k-{n}"), source="cli"))
    listed = store.sessions.list_sessions(OLDEST, WINDOW)
    keys = [_key(entry) for entry in listed]
    assert keys == sorted(keys)
    assert {key[1] for key in keys} == {f"k-{n}" for n in range(6)}
    for i, key in enumerate(keys):
        assert [_key(entry) for entry in _walk(store, key)] == keys[i + 1:]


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
    rest = [entry.session.session_id for entry in _walk(store, _key(page[-1]))]
    assert rest == whole[3:]


def test_a_compression_root_is_keyed_on_its_own_start_and_id(backend, scope_a):
    # CONTRACT: a projected root surfaces its tip's id but keeps its own started_at and names itself in
    # ``lineage_root_id``; a walk past that key lists neither the root nor its tip again.
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SessionId("c-1-root"), source="cli"))
    store.sessions.end(SessionId("c-1-root"), END_REASON_COMPRESSION)
    store.sessions.create(NewSession(session_id=SessionId("c-2-tip"), source="cli", parent_session_id=SessionId("c-1-root")))
    store.sessions.create(NewSession(session_id=SessionId("c-3-later"), source="cli"))
    root = store.sessions.get(SessionId("c-1-root"))
    listed = store.sessions.list_sessions(OLDEST, WINDOW)
    assert [(entry.session.session_id, entry.lineage_root_id) for entry in listed] == [("c-2-tip", "c-1-root"), ("c-3-later", None)]
    assert _key(listed[0]) == (root.started_at, "c-1-root")
    assert [entry.session.session_id for entry in _walk(store, _key(listed[0]))] == ["c-3-later"]


def test_after_pages_the_oldest_first_order_only():
    # CONTRACT: a keyset over any other order is refused where the query is built.
    for order in (SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE):
        with pytest.raises(ValueError):
            SessionQuery(order=order, after=(1.0, SessionId("x")))
