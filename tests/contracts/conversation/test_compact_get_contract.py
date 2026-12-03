"""Contract cases for ``SessionRepository.get(compact_rows=True)``: the row a listing reads for every session it
examines, without the prompt storage a full ``get`` resolves (agent-home #1131).

Every case seeds through ``SessionRepository.create`` / ``update_system_prompt`` / ``end`` and observes through
``SessionRepository.get``.
"""

from __future__ import annotations

from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId

PROMPT = "system prompt " * 4096
IDENTITY = ("session_id", "source", "user_id", "session_key", "chat_id", "chat_type", "origin", "profile_name",
            "model", "title", "parent_session_id", "started_at", "ended_at", "end_reason", "message_count")


def _seed(store) -> SessionId:
    sid = SessionId("s1")
    store.sessions.create(NewSession(session_id=sid, source="cli", user_id="u", session_key="agent:main:local:s1",
                                     chat_id="local-s1", model="m", origin={"platform": "local", "chat_id": "local-s1"}))
    store.sessions.update_system_prompt(sid, PROMPT)
    store.sessions.set_title(sid, "a title")
    store.sessions.end(sid, "cli_exit")
    return sid


def test_a_compact_row_carries_the_identity_columns_of_the_full_row(backend, scope_a):
    """CONTRACT: every identity and lifecycle column reads as the full ``get`` reads it."""
    store = backend.open(scope_a)
    sid = _seed(store)
    full, compact = store.sessions.get(sid), store.sessions.get(sid, compact_rows=True)
    assert full.system_prompt == PROMPT
    assert {name: getattr(compact, name) for name in IDENTITY} == {name: getattr(full, name) for name in IDENTITY}


def test_a_compact_row_leaves_out_the_prompt_storage(backend, scope_a):
    """CONTRACT: ``system_prompt`` and ``system_prompt_hash`` are None on a compact row, whatever is stored."""
    store = backend.open(scope_a)
    compact = store.sessions.get(_seed(store), compact_rows=True)
    assert (compact.system_prompt, compact.system_prompt_hash) == (None, None)


def test_a_compact_read_of_a_missing_session_is_none(backend, scope_a):
    """CONTRACT: no row reads None, as the full ``get`` does."""
    assert backend.open(scope_a).sessions.get(SessionId("missing"), compact_rows=True) is None
