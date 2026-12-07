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


def _request(ref, **params):
    return {'id': 'inspect', 'method': 'session.inspect', 'params': {'session_id': ref.session_id, **params}}


def _no_writes(monkeypatch, db):
    def refused(*args, **kwargs):
        pytest.fail('inspection attempted a durable write')
    monkeypatch.setattr(raw_holder(db), '_execute_write', refused)
    monkeypatch.setattr(raw_holder(db), 'flush_for_read', refused)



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
@pytest.mark.parametrize('case,reason', [
    ('missing', 'not_found'), ('capability', 'permission_denied'), ('foreign_actor', 'permission_denied'),
    ('profile', 'profile_mismatch'), ('selector', 'profile_mismatch'), ('retired', 'runtime_retired'),
    ('epoch', 'stale_epoch'), ('route', 'storage_unavailable'), ('lineage', 'storage_unavailable'),
    ('policy', 'storage_unavailable'), ('control', 'storage_unavailable'), ('params', 'invalid_params'),
])
async def test_inspection_refuses_without_adoption_or_ownership_changes(owner, monkeypatch, case, reason):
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
        'control': lambda: db.state_meta.set('loop:' + ref.session_id, 'invalid JSON'),
        'params': lambda: params.update(adopt=False),
    }
    changes[case]()
    authority.sessions.clear()
    _no_writes(monkeypatch, db)
    response = await connection.dispatch(_request(ref, **params))
    assert response.get('error', {}).get('message') == reason, response
    assert authority.sessions == {}


@pytest.mark.asyncio
async def test_live_replacement_during_worker_read_refuses_original_generation(owner, monkeypatch):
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
    task = asyncio.create_task(connection.dispatch(_request(ref)))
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


@pytest.mark.asyncio
async def test_live_inspection_waiting_on_the_writer_leaves_the_session_event_lock_free(owner, monkeypatch):
    """Regression for agent-home#1511: with no pooled reader (ceiling or read-only store) the worker's
    state.db reads wait on the writer lock, and the owner loop takes the event lock synchronously."""
    from gateway import session_ancillary
    _, _, authority, connection, ref = owner
    holder = raw_holder(authority.persistence)
    live = authority.sessions[ref.session_id]
    worker, waiting = set(), threading.Event()
    read, checkout = session_ancillary._inspect_local, holder._checkout_read_conn
    def tracked(*args):
        worker.add(threading.get_ident())
        return read(*args)
    def exhausted():
        if threading.get_ident() not in worker:
            return checkout()
        waiting.set()
        return None  # the inspection degrades to the writer connection under its lock
    monkeypatch.setattr(session_ancillary, '_inspect_local', tracked)
    monkeypatch.setattr(holder, '_checkout_read_conn', exhausted)
    held, release = threading.Event(), threading.Event()

    def commit_in_flight():
        # Off the loop thread: loop-side store work during the probe would wait here, never self-deadlock.
        with holder._lock:
            held.set()
            release.wait(30)

    writer = threading.Thread(target=commit_in_flight, name='inspection-writer-hold')
    writer.start()
    assert held.wait(10)
    task = asyncio.create_task(connection.dispatch(_request(ref)))
    try:
        assert await asyncio.to_thread(waiting.wait, 10)
        free = live.event_stream.lock.acquire(blocking=False)
        if free:
            live.event_stream.lock.release()
        assert free, 'inspection holds the session event lock while it waits on the writer'
        live.event_stream.watermark()  # loop-side event-lock work completes
        assert not task.done()
    finally:
        release.set()
        writer.join(15)
        response = await task  # joined on every path, so a failed probe leaves no pending dispatch
    assert not writer.is_alive()
    assert 'result' in response, response
    assert response['result']['in_memory'] is True and response['result']['session_id'] == ref.session_id


@pytest.mark.asyncio
@pytest.mark.parametrize('move', ['route', 'source', 'replacement'])
async def test_live_identity_moved_after_the_receipt_check_refuses_the_inspection(owner, monkeypatch, move):
    from gateway import session_ancillary
    from gateway.session_authority import LiveSession
    from gateway.session_detached import detach
    _, _, authority, connection, ref = owner
    live = authority.sessions[ref.session_id]
    entered, release = threading.Event(), threading.Event()
    original = session_ancillary.control_snapshot_for_target
    def held(store, target):
        entered.set()
        assert release.wait(10), 'test did not release inspection worker'
        return original(store, target)
    monkeypatch.setattr(session_ancillary, 'control_snapshot_for_target', held)
    task = asyncio.create_task(connection.dispatch(_request(ref)))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        if move == 'route':
            detach(authority, live, ref.session_id)
        elif move == 'source':
            live.source = replace(live.source, chat_name='moved')
        else:
            authority.sessions[ref.session_id] = LiveSession(live.source, live.route)
        release.set()
        response = await task
        assert response.get('error', {}).get('message') == 'stale_generation', response
    finally:
        release.set()
        await task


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


@pytest.mark.parametrize('replaced', [False, True], ids=['qualified', 'replaced'])
def test_inspection_identity_fence_wraps_the_production_handle(owner, monkeypatch, replaced):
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
    response = _dispatch_inline(connection, _request(ref), monkeypatch)
    assert events == ['enter', 'epoch', 'epoch', 'exit']
    if replaced:
        assert response.get('error', {}).get('message') == 'storage_unavailable', response
        assert 'result' not in response
    else:
        projection = response['result']
        assert (projection['resolved_id'], projection['archived']) == (ref.session_id, True)


def test_metadata_identity_fence_refuses_an_unrecognized_store():
    from persistence import StoreUnavailable
    from persistence_assembly import committed_identity_read

    with pytest.raises(StoreUnavailable), committed_identity_read(object()):
        pytest.fail('an unqualified store was read')


@pytest.mark.asyncio
@pytest.mark.parametrize('receipt_case', ['intact', 'route', 'lineage', 'policy'])
async def test_full_inspection_authorizes_the_receipt_principal_before_reading_session_rows(
        owner, monkeypatch, receipt_case):
    """A caller the receipt does not name is refused before any session row, entry, route or lineage is
    read or judged; a damaged receipt it does not own reads as unowned, not as storage it may probe."""
    from gateway import session_local_recovery
    _, _, authority, connection, ref = owner
    db = authority.persistence
    if receipt_case != 'intact':
        receipt = json.loads(db.state_meta.get(policy_key(ref.session_id)))
        receipt[receipt_case] = {'route': 'foreign-route', 'lineage': ['foreign'], 'policy': {}}[receipt_case]
        db.state_meta.set(policy_key(ref.session_id), json.dumps(receipt))
    authority.sessions.clear()
    connection.actor = replace(connection.actor, subject='foreign')
    reads = []

    def unread(name):
        def refused(*args, **kwargs):
            reads.append(name)
            raise AssertionError(f'{name} read before the receipt principal was authorized')
        return refused

    monkeypatch.setattr(db.sessions, 'metadata', unread('sessions.metadata'))
    monkeypatch.setattr(db.sessions, 'list_row', unread('sessions.list_row'))
    monkeypatch.setattr(session_local_recovery, 'restorable_receipt', unread('restorable_receipt'))
    _no_writes(monkeypatch, db)
    response = await connection.dispatch(_request(ref))
    assert response.get('error', {}).get('message') == 'permission_denied', response
    assert reads == [] and authority.sessions == {}


@pytest.mark.asyncio
@pytest.mark.parametrize('subject', ['owner', 'foreign'])
async def test_full_inspection_of_a_row_without_a_receipt_names_no_owner(owner, monkeypatch, subject):
    """No stored principal exists to authorize, so owner and stranger get the same refusal; an absent id
    stays not_found for both."""
    _, _, authority, connection, ref = owner
    db = authority.persistence
    raw_holder(db)._write_sql('DELETE FROM state_meta WHERE key = ?', (policy_key(ref.session_id),))
    assert db.state_meta.get(policy_key(ref.session_id)) is None
    assert db.sessions.metadata(ref.session_id) is not None
    authority.sessions.clear()
    if subject == 'foreign':
        connection.actor = replace(connection.actor, subject='foreign')
    _no_writes(monkeypatch, db)
    response = await connection.dispatch(_request(ref))
    assert response.get('error', {}).get('message') == 'storage_unavailable', response
    absent = await connection.dispatch(_request(ref, session_id='absent'))
    assert absent.get('error', {}).get('message') == 'not_found', absent
    assert authority.sessions == {}

