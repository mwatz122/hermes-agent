"""Exact-ID inspection never restores ownership or commits compression catch-up.

The real dispatcher and isolated SQLite store exercise the read boundary, including generation
replacement while a worker is reading. No model, live gateway or external profile is used.
"""
import asyncio
import contextlib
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


@pytest.fixture(params=['sqlite', 'in_memory'])
def metadata_batch_owner(request, tmp_path, monkeypatch):
    from gateway.session_local import commit_local_session, stage_local_session
    from persistence import ProfileScope
    from tests.contracts.conftest import registered_backend_factory
    from tests.gateway.test_local_receipt_untracked_compression import _unrecovered_owner

    home = tmp_path / 'batch-home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    authority, connection = _unrecovered_owner(home, 'metadata-batch')
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(authority.runner.session_store.close_all_db_handles)
        if request.param in {'in_memory', 'in_memory_cold'}:
            backend = cleanup.enter_context(registered_backend_factory('in_memory')())
            authority.persistence = backend.open(ProfileScope(profile_dir=home, name='default'))
            # The cold owner presents a claimed epoch to an untouched reference scope.
            if request.param == 'in_memory':
                authority.epoch = authority.persistence.runtime.begin_epoch(instance_id=authority.instance_id)
        db = authority.persistence

        def reserve(request_id, actor=connection.actor):
            receipt = stage_local_session(authority, actor, {
                'request_id': request_id, 'source': 'gui', 'cwd': str(tmp_path), 'model': 'fixture', 'toolsets': []})
            commit_local_session(db, epoch=authority.epoch, receipt=receipt)
            return receipt['session_id']

        yield authority, connection, db, reserve, request.param


def _metadata_batch_request(ids):
    return {'id': 'inspect-batch', 'method': 'session.inspect.metadata.batch', 'params': {'session_ids': ids}}


def _dispatch_inline(connection, request, monkeypatch):
    # This path has no socket or timer. Preserve the real wire dispatcher and storage
    # readers while avoiding an event loop for synchronous store-contract checks.
    async def run_inline(read, *args):
        return read(*args)

    with monkeypatch.context() as patch, contextlib.closing(connection.dispatch(request)) as pending:
        patch.setattr(asyncio, 'to_thread', run_inline)
        with pytest.raises(StopIteration) as result:
            pending.send(None)
        return result.value.value


@pytest.mark.parametrize('method', ['session.inspect.metadata', 'session.inspect.metadata.batch'])
@pytest.mark.parametrize(('metadata_batch_owner', 'case'), [
    ('in_memory_cold', 'cold'),
    ('in_memory', 'stale-epoch'),
    ('in_memory', 'missing-receipt'),
    ('in_memory', 'missing-route'),
    ('in_memory', 'owned'),
], indirect=['metadata_batch_owner'])
def test_reference_metadata_dispatch_leaves_committed_state_unchanged(metadata_batch_owner, monkeypatch, method, case):
    from gateway.session_contract import SessionRef
    from persistence.conversation.sessions import NewSession

    authority, connection, db, reserve, _ = metadata_batch_owner
    backend = db.backend
    sid = 'ordinary'
    if case == 'missing-receipt':
        db.sessions.create(NewSession(session_id=sid, source='cli'))
    elif case != 'cold':
        sid = reserve('owned')
        if case == 'stale-epoch':
            db.runtime.begin_epoch(instance_id='successor')
        else:
            receipt = db.bindings.receipt(sid)
            db.sessions.end(sid, 'compression')
            db.sessions.create(NewSession(session_id='tip', source='cli', parent_session_id=sid,
                                          session_key=receipt.route, chat_id=sid, user_id=receipt.principal_id))
            db.sessions.set_archived('tip', True)
            if case == 'missing-route':
                db.scope_store(db.scope).pop('routing')

    batch = method == 'session.inspect.metadata.batch'
    request = _metadata_batch_request([sid]) if batch else _request(SessionRef(authority.profile_id, sid), method=method)
    before = backend._stored_state()
    with db.messages.read_snapshot() as consistent:
        response = _dispatch_inline(connection, request, monkeypatch)
        if case == 'owned':
            projection = response['result']['projections'][0] if batch else response['result']
            assert projection['lineage'] == [sid, 'tip'] and projection['archived'] is True
        elif case == 'missing-receipt' and batch:
            assert response['result']['projections'] == [None]
        else:
            expected = {'cold': 'stale_epoch', 'stale-epoch': 'stale_epoch',
                        'missing-receipt': 'not_found', 'missing-route': 'storage_unavailable'}
            assert response['error']['message'] == expected[case], response
        assert backend._stored_state() == before
        assert consistent()
    assert not authority.sessions and not connection.subscriptions


def test_metadata_batch_uses_one_snapshot_during_final_visibility_read(metadata_batch_owner, monkeypatch):
    authority, connection, db, reserve, backend_name = metadata_batch_owner
    first, second = reserve('first'), reserve('second')
    db.sessions.set_archived(first, True)
    db.sessions.set_archived(second, True)
    request = _metadata_batch_request([first, second])
    initial = _dispatch_inline(connection, request, monkeypatch)
    assert [proof['archived'] for proof in initial['result']['projections']] == [True, True]

    db.sessions.set_archived(second, False)
    original = db.sessions.visibility_flags
    read_ids = []

    def change_during_final_read(sid):
        read_ids.append(sid)
        if sid == second:
            # First has already been read. There is no point in this final read at which
            # both are archived. Independent snapshots would combine old first with new second.
            db.sessions.set_archived(first, False)
            db.sessions.set_archived(second, True)
        return original(sid)

    monkeypatch.setattr(db.sessions, 'visibility_flags', change_during_final_read)
    final = _dispatch_inline(connection, request, monkeypatch)
    assert read_ids == [first, second]
    if backend_name == 'sqlite':
        assert [proof['archived'] for proof in final['result']['projections']] == [True, False]
    else:
        assert final['error']['message'] == 'storage_unavailable'
    assert (original(first), original(second)) == ((False, False), (True, False))
    assert not authority.sessions and not connection.subscriptions


def test_metadata_batch_authorizes_each_slot_without_content(metadata_batch_owner, monkeypatch):
    from gateway import session_ancillary, session_policy
    from gateway.session_contract import SessionRef
    from persistence.conversation.sessions import NewSession

    authority, connection, db, reserve, _ = metadata_batch_owner
    owned = reserve('owned')
    foreign = reserve('foreign', replace(connection.actor, subject='foreign'))
    db.sessions.create(NewSession(session_id='ordinary', source='cli'))
    db.sessions.set_archived(owned, True)
    db.sessions.set_archived(foreign, True)
    full = _dispatch_inline(connection, _request(SessionRef(authority.profile_id, owned)), monkeypatch)
    assert 'result' in full, full
    assert full['result']['archived'] is True and 'control' in full['result']
    metadata = db.sessions.metadata

    def forbid(*args, **kwargs):
        pytest.fail('metadata attempted a content read, adoption, or publication')

    def owned_metadata(sid):
        assert sid == owned
        return metadata(sid)

    monkeypatch.setattr(session_ancillary, 'control_snapshot_for_target', forbid)
    monkeypatch.setattr(session_policy, 'restore_policy', forbid)
    monkeypatch.setattr(db.bindings, 'receipt', forbid)
    monkeypatch.setattr(db.bindings, 'adopt_untracked_compression', forbid)
    monkeypatch.setattr(db.sessions, 'list_row', forbid)
    monkeypatch.setattr(db.sessions, 'get', forbid)
    monkeypatch.setattr(db.sessions, 'metadata', owned_metadata)
    result = _dispatch_inline(connection, _metadata_batch_request([foreign, owned, 'ordinary', 'absent']), monkeypatch)
    assert 'result' in result, result
    first, proof, ordinary, absent = result['result']['projections']
    assert first is ordinary is absent is None
    assert proof == {
        'session_id': owned, 'resolved_id': owned, 'lineage': [owned], 'archived': True, 'hidden': False,
        'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
        'authority_epoch': authority.epoch, 'revision': metadata(owned).runtime_revision,
        'execution_generation': metadata(owned).runtime_generation,
    }
    assert not authority.sessions and not connection.subscriptions


def test_metadata_batch_rejects_invalid_ids_before_reading(metadata_batch_owner, monkeypatch):
    _, connection, db, _, _ = metadata_batch_owner

    def forbid(*args):
        pytest.fail('invalid batch opened a snapshot')

    monkeypatch.setattr(db.messages, 'read_snapshot', forbid)
    for ids in ([], 'exact-id', ['a', 'a'], ['a', True], [' '], ['a' * 257], [str(i) for i in range(17)]):
        reply = _dispatch_inline(connection, _metadata_batch_request(ids), monkeypatch)
        assert reply['error']['message'] == 'invalid_params'


@pytest.mark.parametrize('failure', ['store', 'epoch', 'receipt'])
def test_metadata_batch_discards_earlier_proof_on_global_failure(metadata_batch_owner, monkeypatch, failure):
    from persistence import PermanentStoreError
    from tests.contracts._reference._authority import authority_state
    from tests.contracts._reference.authority.bindings_lineage import RECEIPT_PREFIX

    _, connection, db, reserve, backend_name = metadata_batch_owner
    first, second = reserve('first'), reserve('second')
    db.sessions.set_archived(first, True)
    if failure == 'receipt':
        # The principal qualifies, but the stored receipt is missing its entry.
        malformed = json.dumps({'principal_id': connection.actor.subject})
        if backend_name == 'sqlite':
            db.state_meta.set(policy_key(second), malformed)
        else:
            authority_state(db, db.scope).snapshot['meta'][RECEIPT_PREFIX + second] = malformed
    visibility = db.sessions.visibility_flags
    read_ids = []

    def fail_on_second(sid):
        read_ids.append(sid)
        if sid == second:
            if failure == 'store':
                raise PermanentStoreError('synthetic backend failure')
            db.runtime.begin_epoch(instance_id='successor')
        return visibility(sid)

    monkeypatch.setattr(db.sessions, 'visibility_flags', fail_on_second)
    result = _dispatch_inline(connection, _metadata_batch_request([first, second]), monkeypatch)
    assert read_ids == ([first] if failure == 'receipt' else [first, second])
    assert 'result' not in result
    expected = 'stale_epoch' if failure == 'epoch' and backend_name == 'sqlite' else 'storage_unavailable'
    assert result['error']['message'] == expected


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


@pytest.mark.parametrize('advance_epoch', [
    pytest.param(False, id='same-epoch'),
    pytest.param(True, id='new-epoch', marks=pytest.mark.requires_wal),
])
def test_metadata_inspection_checks_durable_epoch_after_projection(owner, monkeypatch, advance_epoch):
    _, _, authority, connection, ref = owner
    db = authority.persistence
    for _ in range(6):
        authority.epoch = db.runtime.begin_epoch(instance_id=authority.instance_id)
    assert authority.epoch == db.runtime.current_epoch() == 7
    db.sessions.set_archived(ref.session_id, True)
    authority.sessions.clear()
    visibility_flags = db.sessions.visibility_flags

    def read_visibility(sid):
        if advance_epoch:
            # The writer commits, but this worker's pinned SQLite read still sees epoch 7.
            assert db.runtime.begin_epoch(instance_id='successor') == 8
            assert db.runtime.current_epoch() == 7
        return visibility_flags(sid)

    monkeypatch.setattr(db.sessions, 'visibility_flags', read_visibility)
    request = _request(ref, method='session.inspect.metadata')
    response = _dispatch_inline(connection, request, monkeypatch)
    assert authority.epoch == 7
    assert db.runtime.current_epoch() == (8 if advance_epoch else 7)
    assert not authority.sessions and not connection.subscriptions
    if advance_epoch:
        assert response.get('error', {}).get('message') == 'stale_epoch', response
    else:
        projection = response['result']
        assert (projection['resolved_id'], projection['archived'], projection['authority_epoch']) == (
            ref.session_id, True, 7)


@pytest.mark.parametrize('advance_epoch', [
    pytest.param(False, id='same-epoch'),
    pytest.param(True, id='new-epoch', marks=pytest.mark.requires_wal),
])
def test_full_inspection_checks_durable_epoch_after_projection(owner, monkeypatch, advance_epoch):
    """The full verb reports authority_epoch beside controls, so a takeover its pinned snapshot hid refuses
    it exactly as it refuses the metadata verb."""
    _, _, authority, connection, ref = owner
    db = authority.persistence
    epoch = authority.epoch
    authority.sessions.clear()
    list_row, successors = db.sessions.list_row, []

    def read_row(sid):
        # The full projection's last read, after its controls.
        if advance_epoch and not successors:
            # The writer commits, but this worker's pinned SQLite read still sees the old epoch.
            successors.append(db.runtime.begin_epoch(instance_id='successor'))
            assert db.runtime.current_epoch() == epoch
        return list_row(sid)

    monkeypatch.setattr(db.sessions, 'list_row', read_row)
    response = _dispatch_inline(connection, _request(ref), monkeypatch)
    assert authority.epoch == epoch and not authority.sessions and not connection.subscriptions
    if advance_epoch:
        assert successors and db.runtime.current_epoch() == successors[0] != epoch
        assert response.get('error', {}).get('message') == 'stale_epoch', response
    else:
        assert db.runtime.current_epoch() == epoch
        projection = response['result']
        assert (projection['resolved_id'], projection['authority_epoch'], projection['in_memory']) == (
            ref.session_id, epoch, False)
        assert set(projection['control']) >= {'goal', 'loop', 'heartbeat'}


@pytest.mark.parametrize('batch', [False, True], ids=['single', 'batch'])
@pytest.mark.parametrize('replace_file', [
    pytest.param(False, id='same-store'),
    pytest.param(True, id='replaced-store', marks=[pytest.mark.platforms('posix'), pytest.mark.requires_wal]),
])
def test_metadata_final_epoch_read_requires_the_projected_store(owner, monkeypatch, batch, replace_file):
    from persistence.sqlite.authority import _runtime_ends
    from tests.persistence_sqlite.core.test_same_store_generation import _replace_state_db

    _, _, authority, connection, ref = owner
    db = authority.persistence
    holder = raw_holder(db)
    db.sessions.set_archived(ref.session_id, True)
    authority.sessions.clear()
    epoch = authority.epoch
    current_epoch = _runtime_ends.current_epoch
    observed = []

    def read_epoch(held):
        assert held is holder
        if observed:
            # The projection and its last identity check are done. Replace the
            # path before the final SELECT, which still has the old WAL reader.
            assert held._pinned_read_conn() is None
            if replace_file:
                _replace_state_db(db.scope.profile_dir, db)
        elif replace_file:
            assert held._pinned_read_conn() is not None
        observed.append(current_epoch(held))
        return observed[-1]

    monkeypatch.setattr(_runtime_ends, 'current_epoch', read_epoch)
    request = _metadata_batch_request([ref.session_id]) if batch else _request(ref, method='session.inspect.metadata')
    response = _dispatch_inline(connection, request, monkeypatch)
    assert observed == [epoch, epoch] and authority.epoch == epoch and authority.persistence is db
    assert not authority.sessions and not connection.subscriptions
    if replace_file:
        assert response.get('error', {}).get('message') == 'storage_unavailable', response
        assert 'result' not in response and holder._db_replaced
    else:
        projection = response['result']['projections'][0] if batch else response['result']
        assert (projection['resolved_id'], projection['archived'], projection['authority_epoch']) == (
            ref.session_id, True, epoch)


@pytest.mark.parametrize('method', ['session.inspect', 'session.inspect.metadata', 'session.inspect.metadata.batch'])
@pytest.mark.parametrize('replaced', [False, True], ids=['qualified', 'replaced'])
def test_inspection_identity_fence_wraps_the_production_handle(owner, monkeypatch, method, replaced):
    from persistence.sqlite.authority import _runtime_ends
    from persistence_assembly import Persistence
    from tests.fixtures.storage_holder import state_db_replaced_error

    _, _, authority, connection, ref = owner
    db = authority.persistence
    # A served authority holds the assembly's handle, never the backend's own store.
    assert isinstance(db, Persistence)
    holder = raw_holder(db)
    db.sessions.set_archived(ref.session_id, True)
    authority.sessions.clear()
    fence, current_epoch = holder.committed_identity_read, _runtime_ends.current_epoch
    events, depth = [], []

    @contextlib.contextmanager
    def observed_fence():
        # Repository verbs fence their own reads too; only the outermost fence is the inspection's.
        outer = not depth
        if outer:
            events.append('enter')
        depth.append(outer)
        try:
            with fence():
                yield
        finally:
            depth.pop()
        if outer:
            events.append('exit')
            if replaced:
                raise state_db_replaced_error()('replaced after the final epoch read')

    def read_epoch(held):
        assert held is holder
        events.append('epoch')
        return current_epoch(held)

    monkeypatch.setattr(holder, 'committed_identity_read', observed_fence)
    monkeypatch.setattr(_runtime_ends, 'current_epoch', read_epoch)
    batch = method == 'session.inspect.metadata.batch'
    request = _metadata_batch_request([ref.session_id]) if batch else _request(ref, method=method)
    response = _dispatch_inline(connection, request, monkeypatch)
    assert events == ['enter', 'epoch', 'epoch', 'exit']
    if replaced:
        assert response.get('error', {}).get('message') == 'storage_unavailable', response
        assert 'result' not in response
    else:
        projection = response['result']['projections'][0] if batch else response['result']
        assert (projection['resolved_id'], projection['archived']) == (ref.session_id, True)


def test_metadata_identity_fence_refuses_an_unrecognized_store():
    from persistence import StoreUnavailable
    from persistence_assembly import committed_identity_read

    with pytest.raises(StoreUnavailable), committed_identity_read(object()):
        pytest.fail('an unqualified store was read')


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
async def test_full_inspection_authorizes_the_principal_before_reading_any_row(owner, monkeypatch):
    """A same-profile session:read actor who is neither owner nor operator learns nothing from the
    physical row: an existing foreign session is refused from its receipt identity alone, and an ID
    with no receipt is not_found, before either reads a session row or the private launch policy."""
    _, _, authority, connection, ref = owner
    db = authority.persistence
    authority.sessions.clear()
    _no_writes(monkeypatch, db)

    def forbidden(*args, **kwargs):
        pytest.fail('full inspection read a session row or receipt policy before authorizing the principal')

    connection.actor = replace(connection.actor, subject='foreign')
    with monkeypatch.context() as unauthorized:
        unauthorized.setattr(type(db.sessions), 'metadata', forbidden)
        unauthorized.setattr(type(db.bindings), 'receipt', forbidden)
        existing = await connection.dispatch(_request(ref))
        missing = await connection.dispatch(_request(ref, session_id='absent'))
    assert existing.get('error', {}).get('message') == 'permission_denied', existing
    assert missing.get('error', {}).get('message') == 'not_found', missing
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
@pytest.mark.parametrize('method', ['session.inspect', 'session.inspect.metadata', 'session.inspect.metadata.batch'])
async def test_live_replacement_during_worker_read_refuses_original_generation(owner, monkeypatch, method):
    from gateway import session_ancillary
    from gateway.session_authority import LiveSession
    _, _, authority, connection, ref = owner
    entered, release = threading.Event(), threading.Event()
    batch = method == 'session.inspect.metadata.batch'
    name = '_inspect_metadata_batch' if batch else '_inspect_local'
    read = getattr(session_ancillary, name)
    def held(*args):
        entered.set()
        assert release.wait(10), 'test did not release inspection worker'
        return read(*args)
    monkeypatch.setattr(session_ancillary, name, held)
    request = _metadata_batch_request([ref.session_id]) if batch else _request(ref, method=method)
    task = asyncio.create_task(connection.dispatch(request))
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
@pytest.mark.parametrize('method', ['session.inspect', 'session.inspect.metadata', 'session.inspect.metadata.batch'])
@pytest.mark.parametrize('moved', [False, True], ids=['same-route', 'moved-route'])
async def test_live_inspection_reads_storage_outside_the_event_stream_lock(owner, monkeypatch, method, moved):
    """The loop takes a live session's event stream lock for every streamed token, so inspection reads
    the store with no in-memory lock held and takes that lock only to compare the live route with the
    receipt it already read (``persistence.core.io_guard``)."""
    from persistence.core import io_guard
    from persistence.core.io_guard import held_sections
    from persistence.sqlite.authority import _runtime_ends
    _, _, authority, connection, ref = owner
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    receipt = db.bindings.receipt(ref.session_id)
    monkeypatch.setattr(io_guard, '_mode', 'raise')
    if moved:
        # An in-memory route move (a detach or handoff): the stored receipt still names the old route.
        monkeypatch.setattr(live, 'route', live.route + ':moved')
    route = live.route
    current_epoch, metadata, sections = _runtime_ends.current_epoch, db.sessions.metadata, []

    def read_epoch(held):  # the first read of every verb, and its last
        sections.append(held_sections())
        return current_epoch(held)

    def read_metadata(sid):
        sections.append(held_sections())
        return metadata(sid)

    monkeypatch.setattr(_runtime_ends, 'current_epoch', read_epoch)
    monkeypatch.setattr(db.sessions, 'metadata', read_metadata)
    _no_writes(monkeypatch, db)
    batch = method == 'session.inspect.metadata.batch'
    response = await connection.dispatch(_metadata_batch_request([ref.session_id]) if batch
                                          else _request(ref, method=method))
    assert sections and set(sections) == {()}, sections
    if moved and not batch:
        assert response.get('error', {}).get('message') == 'stale_generation', response
    else:
        assert 'result' in response, response
        result = response['result']
        if batch:
            # A stale live route is an indistinguishable null slot, never a whole-batch refusal.
            assert [p and p['session_id'] for p in result['projections']] == [None if moved else ref.session_id]
        else:
            assert result['session_id'] == ref.session_id
            if method == 'session.inspect':
                assert result['in_memory'] is True
    assert authority.sessions[ref.session_id] is live and live.route == route
    assert db.bindings.receipt(ref.session_id) == receipt


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.inspect', 'session.inspect.metadata', 'session.inspect.metadata.batch'])
async def test_inspection_refuses_route_move_after_worker_projection(owner, monkeypatch, method):
    """A completed worker proof cannot lend its route identity to a later loop-side route move."""
    import gateway.session_ancillary as ancillary
    _, _, authority, connection, ref = owner
    live = authority.sessions[ref.session_id]
    batch = method == 'session.inspect.metadata.batch'
    name = '_inspect_metadata_batch' if batch else '_inspect_local'
    read = getattr(ancillary, name)

    def move_after_read(*args, **kwargs):
        result = read(*args, **kwargs)
        live.route += ':moved-after-read'
        return result

    monkeypatch.setattr(ancillary, name, move_after_read)
    response = await connection.dispatch(_metadata_batch_request([ref.session_id]) if batch
                                         else _request(ref, method=method))
    assert response.get('error', {}).get('message') == 'stale_generation', response
    assert authority.sessions[ref.session_id] is live
    assert not connection.subscriptions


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
@pytest.mark.parametrize('projection', ['controls', 'metadata_batch'])
async def test_database_replacement_during_projection_refuses_the_entire_inspection(owner, monkeypatch, projection):
    from gateway import session_ancillary
    from tests.persistence_sqlite.core.test_same_store_generation import _replace_state_db
    _, _, authority, connection, ref = owner
    db = authority.persistence
    replaced = False
    def replace_after(read):
        def replacing(*args):
            result = read(*args)
            replace_store()
            return result
        return replacing

    def replace_store():
        nonlocal replaced
        if not replaced:
            replaced = True
            _replace_state_db(db.scope.profile_dir, db)

    if projection == 'metadata_batch':
        monkeypatch.setattr(db.sessions, 'visibility_flags', replace_after(db.sessions.visibility_flags))
        request = _metadata_batch_request([ref.session_id])
    else:
        monkeypatch.setattr(session_ancillary, 'control_snapshot_for_target',
                            replace_after(session_ancillary.control_snapshot_for_target))
        request = _request(ref)
    response = await connection.dispatch(request)
    assert replaced and response.get('error', {}).get('message') == 'storage_unavailable', response
    assert raw_holder(authority.persistence)._db_replaced
