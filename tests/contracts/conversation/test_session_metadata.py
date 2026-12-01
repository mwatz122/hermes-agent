"""Committed picker/identity reads preserve their usage-bearing counterparts' cells."""
from dataclasses import fields

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionMetadata, SessionOrder, SessionQuery, SessionWindow


def test_metadata_is_fresh_physical_identity_with_scope_and_missing_row_refusal(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    origin = {'platform': 'telegram', 'chat_id': 'room', 'user_id': 'owner', 'chat_type': 'dm'}
    store.sessions.create(NewSession('root', 'telegram', user_id='owner', session_key='route', chat_id='room',
        profile_name='profile-a', origin=origin))
    store.sessions.set_title('root', 'original')
    first = store.sessions.metadata('root')
    assert (first.source, first.user_id, first.session_key, first.chat_id, first.profile_name) == (
        'telegram', 'owner', 'route', 'room', 'profile-a')
    assert first.origin == origin
    store.sessions.set_title('root', 'changed')
    assert store.sessions.metadata('root').title == 'changed'
    assert first.title == 'original'
    store.sessions.end('root', 'compression')
    store.sessions.create(NewSession('tip', 'cli', parent_session_id='root', user_id='different', chat_id='tip-room'))
    assert store.sessions.metadata('root').chat_id == 'room'
    assert store.sessions.metadata('tip').chat_id == 'tip-room'
    assert store.sessions.metadata('missing') is None
    assert backend.open(scope_b).sessions.metadata('root') is None


@pytest.mark.parametrize('query,window', [
    (SessionQuery(order=SessionOrder.LAST_ACTIVE), SessionWindow(limit=1)),
    (SessionQuery(order=SessionOrder.LAST_ACTIVE), SessionWindow(limit=2, offset=1)),
    (SessionQuery(order=SessionOrder.LAST_ACTIVE, search_text='rotated'), SessionWindow(limit=10)),
    (SessionQuery(include_hidden=True, include_archived=True), SessionWindow(limit=10)),
    (SessionQuery(workspace_key='/work'), SessionWindow(limit=10)),
    (SessionQuery(include_pinned=True), SessionWindow(limit=1, offset=1)),
])
def test_picker_projection_keeps_listing_filters_windows_and_compression(backend, scope_a, query, window):
    store = backend.open(scope_a)
    for sid, cwd in [('root', '/work'), ('other', '/elsewhere'), ('hidden', '/work'), ('archived', '/work')]:
        store.sessions.create(NewSession(sid, 'cli', model='root-model', cwd=cwd))
        store.messages.append(sid, NewMessage('user', content=sid + ' question'))
    store.sessions.set_hidden('hidden', True)
    store.sessions.set_archived('archived', True)
    store.sessions.set_pinned('other', True)
    store.sessions.set_title('root', 'rotated title')
    store.sessions.end('root', 'compression')
    store.sessions.create(NewSession('tip', 'cli', model='tip-model', parent_session_id='root', cwd='/tip'))
    store.messages.append('tip', NewMessage('user', content='tip question'))
    expected = store.sessions.list_sessions(query, window, compact_rows=True)
    actual = store.sessions.picker_sessions(query, window)
    assert len(actual) == len(expected)
    for picked, listed in zip(actual, expected):
        assert {field.name: getattr(picked.session, field.name) for field in fields(SessionMetadata)} == {
            field.name: getattr(listed.session, field.name) for field in fields(SessionMetadata)}
        assert (picked.preview, picked.last_active, picked.lineage_root_id, picked.lineage_ids,
                picked.continuation_kind) == (
            listed.preview, listed.last_active, listed.lineage_root_id, listed.lineage_ids, listed.continuation_kind)
