"""Stored picker reads stay independent of genuinely queued accounting."""
import asyncio
import json
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionEntry, SessionStore
from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_listing import _stored_closed, legacy_readable, stored_picker_sessions
from gateway.session_contract import SessionRef
from gateway.session_route_recovery import mountable
from gateway.session_local import commit_local_session
from gateway.session_local_recovery import local_source, restore_local_session
from gateway.session_policy import build_policy
from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal
from persistence.conversation.sessions import SessionQuery
from tests.fixtures.storage_holder import history_binding_key, raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until


def _owner(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = storage_handle(tmp_path)
    routes = SessionStore(tmp_path / 'sessions', GatewayConfig(multiplex_profiles=True))
    runner = SimpleNamespace(_draining=False, session_store=routes, adapters={})
    epoch = store.runtime.begin_epoch(instance_id='owner')
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', epoch=epoch,
                                 persistence=store)
    runner.session_authority = authority
    connection = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
        'profile_id': str(tmp_path), 'instance_id': 'owner'})
    return store, authority, connection


async def _list(connection, **params):
    reply = await connection.dispatch({'id': 1, 'method': 'session.list',
        'params': {'scope': 'stored', 'picker': True, 'limit': 200, **params}})
    assert 'result' in reply, reply
    assert reply['result']['next_cursor'] is None
    return reply['result']


def _closed_local(store, authority, connection, *, live):
    request = 'closed'
    sid = local_session_id(authority.profile_id, connection.actor.subject, request)
    source = local_source(authority, sid, connection.actor.subject)
    route = authority.runner.session_store._generate_session_key(source)
    now = datetime.now()
    entry = SessionEntry(route, sid, now, now, origin=source, platform=source.platform)
    policy = build_policy({'source': 'gui', 'model': 'm', 'toolsets': []},
                          {'model': {'default': 'm'}, 'platform_toolsets': {'cli': []}})
    commit_local_session(store, epoch=authority.epoch, receipt={
        'profile_id': authority.profile_id, 'principal_id': connection.actor.subject,
        'request_id': request, 'session_id': sid, 'route': route, 'entry': entry.to_dict(),
        'policy': asdict(policy), 'lineage': [sid]})
    seed_messages(store, sid, {'role': 'user', 'content': 'question'},
                  {'role': 'assistant', 'content': 'answer'})
    store.sessions.end(sid, 'tui_close')
    if live:
        restore_local_session(authority, sid)
    return sid


def _seed(store, authority, connection, kind):
    if kind.startswith('canonical'):
        return _closed_local(store, authority, connection, live=kind.endswith('live'))
    if kind.startswith('legacy'):
        seed_session(store, 'root', 'cli', model='m', title='title')
        if kind == 'legacy-foreign-profile':
            raw_holder(store)._write_sql("UPDATE sessions SET profile_name='foreign' WHERE id='root'")
        elif kind == 'legacy-foreign-owner':
            raw_holder(store)._write_sql("UPDATE sessions SET source='unknown',profile_name=NULL WHERE id='root'")
            raw_holder(store)._write_sql('INSERT INTO state_meta(key,value) VALUES(?,?)',
                (history_binding_key('root'), json.dumps(['other-profile', 'other-user'])))
    else:
        route = 'agent:main:telegram:dm:111'
        fields = {'model': 'm', 'user_id': '111', 'session_key': route, 'chat_id': '111', 'chat_type': 'dm',
                  'origin': {'platform': 'telegram', 'chat_id': '111', 'chat_type': 'dm', 'user_id': '111'}}
        seed_session(store, 'root', 'telegram', title='inherited title', **fields)
        seed_messages(store, 'root', {'role': 'user', 'content': 'question'},
                      {'role': 'assistant', 'content': 'answer'})
        seed_session(store, 'tip', 'telegram', parent_session_id='root', **fields)
        raw_holder(store)._write_sql("UPDATE sessions SET ended_at=?,end_reason='compression' WHERE id='root'",
                                     (time.time(),))
        seed_messages(store, 'tip', {'role': 'user', 'content': 'tip question'},
                      {'role': 'assistant', 'content': 'tip answer'})
        return 'root'
    seed_messages(store, 'root', {'role': 'user', 'content': 'question'},
                  {'role': 'assistant', 'content': 'answer'})
    return 'root'


@pytest.mark.asyncio
@pytest.mark.requires_wal  # committed metadata reads use a pooled WAL reader beside the held writer
@pytest.mark.parametrize('kind', ['legacy', 'legacy-model', 'legacy-foreign-profile', 'legacy-foreign-owner',
                                 'compressed', 'canonical-live', 'canonical-retired'])
async def test_picker_finishes_before_blocked_accounting_and_keeps_every_wire_field(tmp_path, monkeypatch, kind):
    store, authority, connection = _owner(tmp_path, monkeypatch)
    sid = _seed(store, authority, connection, kind)
    holder = raw_holder(store)
    baseline = await _list(connection)
    refused = kind in {'legacy-foreign-profile', 'legacy-foreign-owner'}
    assert [row['id'] for row in baseline['sessions']] == ([] if refused else [sid])
    if kind == 'compressed':
        assert baseline['sessions'][0]['title'] == 'inherited title'
        assert baseline['sessions'][0]['preview'] == 'tip question'
    held, release = threading.Event(), threading.Event()
    errors = []

    def hold_writer():
        try:
            with holder._lock:
                held.set()
                assert release.wait(timeout=90), 'synthetic writer was never released'
        except BaseException as exc:
            errors.append(exc)

    writer = threading.Thread(target=hold_writer, name='picker-accounting-pressure')
    pending = None
    before_live = dict(authority.sessions)
    try:
        assert holder._wal_active
        writer.start()
        assert held.wait(timeout=10)
        accounting = {'model': 'accounted-model', 'billing_provider': 'fallback'} if kind == 'legacy-model' else {}
        holder.queue_token_counts(sid, input_tokens=7, api_call_count=1, source='cli', **accounting)
        wait_until(lambda: holder._token_writer_busy, timeout=10, what='queued writer entered apply')
        assert holder._read_one('SELECT input_tokens FROM sessions WHERE id=?', (sid,))[0] == 0
        changes = holder._conn.total_changes
        started = time.monotonic()
        pending = asyncio.create_task(_list(connection))
        # Well inside the writer's 90 s hold: finishing at all proves it never waited for the writer.
        done, _ = await asyncio.wait([pending], timeout=30)
        assert pending in done, 'picker waited for blocked accounting instead of committed metadata'
        assert await pending == baseline
        assert store.sessions.metadata(sid).model == 'm'
        assert holder._conn.total_changes == changes
        assert authority.sessions == before_live
        assert holder._read_one('SELECT input_tokens FROM sessions WHERE id=?', (sid,))[0] == 0
        print(f'PICKER_METADATA kind={kind} blocked_seconds={time.monotonic() - started:.6f}')
    finally:
        release.set()
        writer.join(timeout=15)
        assert not writer.is_alive() and not errors
        if pending is not None:
            await pending  # join an off-loop read even when the regression assertion failed
        assert holder.flush_token_counts(timeout=15)
        drained = store.sessions.get(sid)
        assert drained.input_tokens == 7
        if kind == 'legacy-model':
            assert drained.model == store.sessions.metadata(sid).model == 'accounted-model'
            baseline['sessions'][0]['model'] = 'accounted-model'
        if kind == 'legacy-foreign-profile':
            assert store.sessions.metadata(sid).profile_name == 'foreign'
        if kind == 'legacy-foreign-owner':
            assert store.sessions.metadata(sid).source == 'cli'
            assert store.sessions.metadata(sid).profile_name == store.sessions.store_owner() == 'default'
            assert not legacy_readable(authority, connection.actor, sid)
        assert await _list(connection) == baseline
        if kind == 'canonical-retired':
            assert store.sessions.picker_sessions(SessionQuery())[0].session.session_id == sid
            holder._write_sql("UPDATE sessions SET chat_id='foreign' WHERE id=?", (sid,))
            assert not _stored_closed(authority, connection.actor, sid)
        await connection.close()
        authority.runner.session_store.close_all_db_handles()
        store.close()
        token_writer = holder._token_writer_thread
        assert token_writer is None or not token_writer.is_alive()


@pytest.mark.asyncio
async def test_metadata_reads_keep_fresh_runtime_identity_and_picker_refusals(tmp_path, monkeypatch):
    store, authority, connection = _owner(tmp_path, monkeypatch)
    holder = raw_holder(store)
    for sid, fields in [('allowed', {}), ('hidden', {'hidden': True}), ('archived', {'archived': True}),
                        ('foreign', {'profile_name': 'other'}), ('imported', {})]:
        seed_session(store, sid, 'cli', model='m', **fields)
        seed_messages(store, sid, {'role': 'user', 'content': sid})
    seed_session(store, 'internal', 'tool', model='m')
    holder._write_sql('INSERT INTO state_meta(key,value) VALUES(?,?)',
                     (history_binding_key('imported'), json.dumps(['other-profile', 'other-user'])))
    remote = AuthorityConnection(authority, object(), {'provider': 'remote', 'user_id': 'remote'}, operator=True)
    try:
        first = store.sessions.metadata('allowed')
        holder._write_sql('UPDATE sessions SET runtime_revision=3,runtime_generation=4 WHERE id=?', ('allowed',))
        current = store.sessions.metadata('allowed')
        assert (first.runtime_revision, first.runtime_generation) == (0, 0)
        assert (current.runtime_revision, current.runtime_generation) == (3, 4)
        ref = SessionRef(authority.profile_id, 'allowed')
        handle = authority._handle(ref)
        assert (handle.revision, handle.execution_generation) == (3, 4)
        changes = holder._conn.total_changes
        assert [row['id'] for row in (await _list(connection))['sessions']] == ['allowed']
        assert {row['id'] for row in (await _list(connection, include_hidden=True))['sessions']} == {'allowed', 'hidden'}
        assert (await _list(remote))['sessions'] == []
        with pytest.raises(AuthorityRefusal, match='profile_mismatch'):
            stored_picker_sessions(authority, replace(connection.actor, profile_id='other'), limit=200)
        assert holder._conn.total_changes == changes
        assert authority.sessions == {}
        seed_session(store, 'messaging', 'telegram', session_key='agent:main:telegram:dm:111',
                     chat_id='111', user_id='111', chat_type='dm')
        assert mountable(authority, 'messaging')
        assert store.sessions.picker_sessions(SessionQuery(id_query='messaging'))
        holder._write_sql("UPDATE sessions SET session_key='agent:foreign:telegram:dm:111' WHERE id='messaging'")
        assert not mountable(authority, 'messaging')
        listed = store.sessions.picker_sessions(SessionQuery())
        assert any(entry.session.session_id == 'allowed' for entry in listed)
        holder._write_sql("UPDATE sessions SET profile_name='other' WHERE id='allowed'")
        assert not legacy_readable(authority, connection.actor, 'allowed')
        store.sessions.delete('allowed', media_root=str(tmp_path / 'media'))
        assert store.sessions.metadata('allowed') is None
        with pytest.raises(AuthorityRefusal, match='not_found'):
            authority._handle(ref)
    finally:
        await remote.close()
        await connection.close()
        authority.runner.session_store.close_all_db_handles()
        store.close()
