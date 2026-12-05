"""Exact-ID inspection never restores ownership or commits compression catch-up.

The real dispatcher and isolated SQLite store exercise the read boundary, including generation
replacement while a worker is reading. No model, live gateway or external profile is used.
"""
import asyncio
import json
from dataclasses import replace
import threading

import pytest

from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles
from tests.gateway.test_session_create_tier_cwd import _owner

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


@pytest.fixture
def owner(tmp_path, monkeypatch):
    from gateway.session_local import create_local_session
    store, runner, authority, connection = _owner(tmp_path / 'home', monkeypatch, {
        'model': {'default': 'fixture'}, 'platform_toolsets': {'cli': []}})
    ref = create_local_session(authority, connection.actor, {
        'request_id': 'inspection', 'source': 'gui', 'cwd': str(tmp_path), 'model': 'fixture', 'toolsets': []})
    yield store, runner, authority, connection, ref
    store.close_all_db_handles()


def _request(ref, *, method='session.inspect', **params):
    return {'id': 'inspect', 'method': method, 'params': {'session_id': ref.session_id, **params}}


def _no_writes(monkeypatch, db):
    def refused(*args, **kwargs):
        pytest.fail('inspection attempted a durable write')
    monkeypatch.setattr(raw_holder(db), '_execute_write', refused)
    monkeypatch.setattr(raw_holder(db), 'flush_for_read', refused)


@pytest.mark.asyncio
async def test_cold_inspection_projects_unadopted_lineage_controls_and_visibility(owner, monkeypatch):
    from hermes_cli.loops import LoopState
    from gateway.config import Platform
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2
    store, runner, authority, connection, ref = owner
    db = authority.persistence
    receipt = db.bindings.receipt(ref.session_id)
    old_json = db.state_meta.get(policy_key(ref.session_id))
    # Use the existing real-store older-writer fixture: it creates compression rows while
    # preserving both the private receipt and the routing entry at the old target.
    _compact_like_0_22_2(db, ref.session_id, 'tip')
    assert db.bindings.compression_adoptable(receipt)
    db.sessions.set_archived('tip', True)
    db.sessions.set_hidden('tip', True)
    paused = LoopState('preserve human hold', status='paused', created_at=20)
    db.state_meta.set('loop:tip', paused.to_json())
    db.state_meta.set('loop:' + ref.session_id, LoopState('stale root', status='active').to_json())
    live = authority.sessions.pop(ref.session_id)
    authority.retired_local.add(ref.session_id)
    authority.retired_routes[ref.session_id] = live.route
    routes = dict(store._entries)
    adapter = runner.adapters[Platform.LOCAL]
    sources, policies = dict(adapter.sources), dict(adapter.policies)
    pending, _ = db.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
        session_id=ref.session_id, request_id='held-input', payload={'text': 'synthetic queued input'})
    before = raw_holder(db)._conn.total_changes
    _no_writes(monkeypatch, db)
    result = await connection.dispatch(_request(ref))
    assert 'result' in result, result
    info = result['result']
    assert info['session_id'] == ref.session_id and info['profile_id'] == authority.profile_id
    assert info['resolved_id'] == 'tip' and info['lineage'] == [ref.session_id, 'tip']
    assert info['archived'] is True and info['hidden'] is True and info['in_memory'] is False
    assert info['control']['loop']['status'] == 'paused'
    assert info['control']['loop']['prompt'] == 'preserve human hold'
    assert db.state_meta.get(policy_key(ref.session_id)) == old_json
    assert db.bindings.compression_adoptable(receipt)
    assert raw_holder(db)._conn.total_changes == before
    assert ref.session_id not in authority.sessions and ref.session_id in authority.retired_local
    assert authority.retired_routes == {ref.session_id: live.route}
    assert store._entries == routes and adapter.sources == sources and adapter.policies == policies
    assert db.admissions.get(admission_id=pending.admission_id).status == 'queued'


@pytest.mark.asyncio
async def test_live_inspection_preserves_retirement_and_returns_current_generation(owner, monkeypatch):
    _, _, authority, connection, ref = owner
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    authority.retired_routes[ref.session_id] = live.route
    before = db.sessions.get(ref.session_id)
    _no_writes(monkeypatch, db)
    result = await connection.dispatch(_request(ref, profile=None))
    assert 'result' in result, result
    assert result['result']['in_memory'] is True
    assert result['result']['revision'] == before.runtime_revision
    assert result['result']['execution_generation'] == before.runtime_generation
    assert live.retire_timer is None and not live.subscribers


@pytest.mark.asyncio
async def test_metadata_inspection_reads_only_visibility_of_the_unadopted_tip(owner, monkeypatch):
    from gateway import session_ancillary
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2

    store, _, authority, connection, ref = owner
    db = authority.persistence
    receipt = db.bindings.receipt(ref.session_id)
    _compact_like_0_22_2(db, ref.session_id, 'metadata-tip')
    db.sessions.set_archived('metadata-tip', True)
    db.state_meta.set('loop:metadata-tip', 'unreadable private control body')
    live = authority.sessions.pop(ref.session_id)
    authority.retired_local.add(ref.session_id)
    authority.retired_routes[ref.session_id] = live.route
    entries = dict(store._entries)
    pending, _ = db.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
        session_id=ref.session_id, request_id='queued', payload={'text': 'private queued input'})
    before = raw_holder(db)._conn.total_changes
    _no_writes(monkeypatch, db)

    def forbidden(*args, **kwargs):
        pytest.fail('the metadata method must not construct controls or read picker rows')

    monkeypatch.setattr(session_ancillary, 'control_snapshot_for_target', forbidden)
    monkeypatch.setattr(type(db.sessions), 'list_row', forbidden)
    caps = await connection.dispatch({'id': 'describe', 'method': 'runtime.describe'})
    assert 'session-inspect-metadata-v1' in caps['result']['capabilities']
    response = await connection.dispatch(_request(ref, method='session.inspect.metadata'))
    row = db.sessions.metadata(ref.session_id)
    assert response.get('result') == {
        'session_id': ref.session_id, 'resolved_id': 'metadata-tip', 'lineage': [ref.session_id, 'metadata-tip'],
        'archived': True, 'hidden': False, 'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
        'authority_epoch': authority.epoch, 'revision': row.runtime_revision,
        'execution_generation': row.runtime_generation,
    }, response
    assert db.bindings.receipt(ref.session_id) == receipt and db.bindings.compression_adoptable(receipt)
    assert raw_holder(db)._conn.total_changes == before and store._entries == entries
    assert not authority.sessions and authority.retired_routes == {ref.session_id: live.route}
    assert not connection.subscriptions and db.admissions.get(admission_id=pending.admission_id).status == 'queued'


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['ambiguous', 'invalid-flag', 'corrupt-lineage-marker', 'unpublished-tip'])
async def test_metadata_inspection_refuses_unqualified_physical_visibility(owner, monkeypatch, case):
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2

    _, _, authority, connection, ref = owner
    db = authority.persistence
    authority.sessions.clear()
    if case == 'ambiguous':
        _compact_like_0_22_2(db, ref.session_id, 'one-candidate')
        _compact_like_0_22_2(db, ref.session_id, 'another-candidate')
        db.sessions.set_archived('another-candidate', True)
    elif case == 'corrupt-lineage-marker':
        _compact_like_0_22_2(db, ref.session_id, 'corrupt-tip')
        db.sessions.set_archived('corrupt-tip', True)
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET model_config='invalid JSON' WHERE id='corrupt-tip'"))
    elif case == 'unpublished-tip':
        db.sessions.end(ref.session_id, 'compression')
        db.sessions.set_archived(ref.session_id, True)
    else:
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            'UPDATE sessions SET archived=2 WHERE id=?', (ref.session_id,)))
    _no_writes(monkeypatch, db)
    response = await connection.dispatch(_request(ref, method='session.inspect.metadata'))
    assert response.get('error', {}).get('message') == 'storage_unavailable', response
    assert not authority.sessions
    if case == 'unpublished-tip':
        legacy = await connection.dispatch(_request(ref))
        assert legacy['result']['resolved_id'] == ref.session_id and legacy['result']['archived'] is True


@pytest.mark.asyncio
async def test_metadata_authorizes_from_identity_without_reading_private_policy(owner, monkeypatch):
    from gateway import session_policy

    _, _, authority, connection, ref = owner
    db = authority.persistence
    key = policy_key(ref.session_id)
    receipt = json.loads(db.state_meta.get(key))
    receipt['policy'].update(skills_prompt='private synthetic policy', request_json='malformed synthetic JSON')
    db.state_meta.set(key, json.dumps(receipt))
    db.sessions.set_archived(ref.session_id, True)
    authority.sessions.clear()
    _no_writes(monkeypatch, db)
    original_actor = connection.actor
    full = await connection.dispatch(_request(ref))
    assert full.get('error', {}).get('message') == 'storage_unavailable', full
    assert full['error']['data']['field'] == 'request_json'

    def forbidden(*args, **kwargs):
        pytest.fail('metadata inspection must not reconstruct the private launch policy')

    monkeypatch.setattr(session_policy, 'restore_policy', forbidden)
    monkeypatch.setattr(type(db.bindings), 'receipt', forbidden)
    connection.actor = replace(original_actor, subject='foreign')
    with monkeypatch.context() as foreign:
        foreign.setattr(type(db.sessions), 'metadata', forbidden)
        denied = await connection.dispatch(_request(ref, method='session.inspect.metadata'))
    assert denied['error'] == {'code': 4001, 'message': 'permission_denied',
                               'data': {'reason': 'permission_denied'}}
    connection.actor = original_actor
    allowed = await connection.dispatch(_request(ref, method='session.inspect.metadata'))
    assert allowed['result']['archived'] is True and allowed['result']['resolved_id'] == ref.session_id
    assert db.state_meta.get(key) == json.dumps(receipt) and not authority.sessions


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.inspect', 'session.inspect.metadata'])
@pytest.mark.parametrize('case,reason', [
    ('missing', 'not_found'), ('capability', 'permission_denied'), ('foreign_actor', 'permission_denied'),
    ('profile', 'profile_mismatch'), ('selector', 'profile_mismatch'), ('retired', 'runtime_retired'),
    ('epoch', 'stale_epoch'), ('route', 'storage_unavailable'), ('lineage', 'storage_unavailable'),
    ('params', 'invalid_params'),
])
async def test_inspection_refuses_without_adoption_or_ownership_changes(owner, monkeypatch, case, reason, method):
    _, _, authority, connection, ref = owner
    db = authority.persistence
    params = {}
    def corrupt_receipt():
        receipt = json.loads(db.state_meta.get(policy_key(ref.session_id)))
        receipt[case] = {'route': 'foreign-route', 'lineage': ['foreign'], 'policy': {}}[case]
        db.state_meta.set(policy_key(ref.session_id), json.dumps(receipt))
    changes = {
        'missing': lambda: params.update(session_id='absent'),
        'capability': lambda: setattr(connection, 'actor', replace(connection.actor, capabilities=frozenset())),
        'foreign_actor': lambda: setattr(connection, 'actor', replace(connection.actor, subject='foreign')),
        'profile': lambda: setattr(connection, 'actor', replace(connection.actor, profile_id='foreign')),
        'selector': lambda: params.update(profile='foreign'),
        'retired': lambda: setattr(authority, 'retired', True),
        'epoch': lambda: db.runtime.begin_epoch(instance_id='successor'),
        'route': corrupt_receipt, 'lineage': corrupt_receipt, 'policy': corrupt_receipt,
        'params': lambda: params.update(adopt=False),
    }
    changes[case]()
    authority.sessions.clear()
    _no_writes(monkeypatch, db)
    response = await connection.dispatch(_request(ref, method=method, **params))
    assert response.get('error', {}).get('message') == reason, response
    assert authority.sessions == {}


@pytest.mark.asyncio
async def test_full_inspection_still_refuses_malformed_controls(owner, monkeypatch):
    _, _, authority, connection, ref = owner
    db = authority.persistence
    db.state_meta.set('loop:' + ref.session_id, 'invalid JSON')
    _no_writes(monkeypatch, db)
    response = await connection.dispatch(_request(ref))
    assert response.get('error', {}).get('message') == 'storage_unavailable', response


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.inspect', 'session.inspect.metadata'])
async def test_live_replacement_during_worker_read_refuses_original_generation(owner, monkeypatch, method):
    from gateway import session_ancillary
    from gateway.session_authority import LiveSession
    _, _, authority, connection, ref = owner
    entered, release = threading.Event(), threading.Event()
    read = session_ancillary._inspect_local
    def held(*args):
        entered.set()
        assert release.wait(10), 'test did not release inspection worker'
        return read(*args)
    monkeypatch.setattr(session_ancillary, '_inspect_local', held)
    task = asyncio.create_task(connection.dispatch(_request(ref, method=method)))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        old = authority.sessions[ref.session_id]
        replacement = LiveSession(old.source, old.route)
        authority.sessions[ref.session_id] = replacement
        release.set()
        response = await task
        assert response.get('error', {}).get('message') == 'stale_generation', response
        assert authority.sessions[ref.session_id] is replacement
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_one_store_generation_pairs_visibility_with_controls_during_concurrent_edit(owner, monkeypatch):
    from hermes_cli.loops import LoopState
    from tests.fixtures.storage_holder import _sqlite_store
    _, _, authority, connection, ref = owner
    db = authority.persistence
    db.state_meta.set('loop:' + ref.session_id, LoopState('old', status='paused').to_json())
    repo = _sqlite_store(db).state_meta
    original = type(repo).get
    entered, release = threading.Event(), threading.Event()
    def held(self, key):
        if key == 'loop:' + ref.session_id and not entered.is_set():
            entered.set()
            assert release.wait(10)
        return original(self, key)
    monkeypatch.setattr(type(repo), 'get', held)
    task = asyncio.create_task(connection.dispatch(_request(ref)))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        db.sessions.set_archived(ref.session_id, True)
        db.state_meta.set('loop:' + ref.session_id, LoopState('new', status='active').to_json())
        release.set()
        response = await task
        if 'error' in response:
            assert response['error']['message'] == 'storage_unavailable', response
        else:
            snap = response['result']
            assert snap['archived'] is False and snap['control']['loop']['prompt'] == 'old'
        current = await connection.dispatch(_request(ref))
        assert current['result']['archived'] is True
        assert current['result']['control']['loop']['prompt'] == 'new'
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_operator_scope_must_come_from_verified_transport_and_never_changes_receipt(owner, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    _, _, authority, _, ref = owner
    db = authority.persistence
    receipt = db.bindings.receipt(ref.session_id)
    authority.sessions.clear()
    untrusted = AuthorityConnection(authority, object(), {
        'user_id': 'other', 'capabilities': ['session:read', 'session:operator']})
    operator = AuthorityConnection(authority, object(), {'user_id': 'other'}, operator=True)
    _no_writes(monkeypatch, db)
    denied = await untrusted.dispatch(_request(ref))
    assert denied.get('error', {}).get('message') == 'permission_denied', denied
    allowed = await operator.dispatch(_request(ref))
    assert allowed.get('result', {}).get('session_id') == ref.session_id, allowed
    assert db.bindings.receipt(ref.session_id) == receipt and not authority.sessions


@pytest.mark.platforms('posix')
@pytest.mark.asyncio
async def test_database_replacement_during_control_projection_refuses_the_entire_inspection(owner, monkeypatch):
    from gateway import session_ancillary
    from tests.persistence_sqlite.core.test_same_store_generation import _replace_state_db
    _, _, authority, connection, ref = owner
    original = session_ancillary.control_snapshot_for_target
    replaced = False
    def replace_after_controls(store, target):
        nonlocal replaced
        result = original(store, target)
        if not replaced:
            replaced = True
            _replace_state_db(store.scope.profile_dir, store)
        return result
    monkeypatch.setattr(session_ancillary, 'control_snapshot_for_target', replace_after_controls)
    response = await connection.dispatch(_request(ref))
    assert replaced and response.get('error', {}).get('message') == 'storage_unavailable', response
    assert raw_holder(authority.persistence)._db_replaced
