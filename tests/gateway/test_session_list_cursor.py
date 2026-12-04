"""``session.list``'s stored scope pages with ``cursor`` / ``next_cursor`` and filters by ``query`` (#141982)."""
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest


@asynccontextmanager
async def _stored(tmp_path, monkeypatch, rows, cwd=None):
    """A native reader over old local rows *rows*: ``(id, title, offered)``, oldest first. A row that is not
    offered belongs to another profile, so the stored listing reads it from storage and skips it.
    *cwd*: the folder the rows ran in (default: *tmp_path*). The listing carries the store (``db``) and the
    connection (``native``)."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    for sid, title, offered in rows:
        seed_session(db, sid, 'cli', title=title or None, model='m', cwd=cwd or str(tmp_path),
                     profile_name=None if offered else 'other')
        seed_messages(db, sid, {'role': 'user', 'content': f'{sid} question'})
        db.sessions.end(sid, 'cli_exit')
    runner = SimpleNamespace(session_store=store, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
        'profile_id': str(tmp_path), 'instance_id': 'owner'})

    async def listing(**params):
        return await native.dispatch({'id': 1, 'method': 'session.list', 'params': params})
    listing.db, listing.native = db, native
    try:
        yield listing
    finally:
        await native.close()
        store.close_all_db_handles()


async def _follow(listing, cursor=None, **params):
    """Every page of a stored listing, following ``next_cursor`` (from *cursor*, else the first page) until it is null."""
    pages = []
    while True:
        reply = await listing(scope='stored', **params, **({'cursor': cursor} if cursor else {}))
        assert 'result' in reply, reply
        pages.append([row['id'] for row in reply['result']['sessions']])
        cursor = reply['result']['next_cursor']
        if cursor is None:
            return pages
        assert len(pages) < 100


@pytest.mark.asyncio
async def test_following_next_cursor_lists_every_conversation_once_in_order(tmp_path, monkeypatch):
    # Every third storage row is skipped, and the rows span more than one 200-row storage batch.
    rows = [(f's{n:03}', None, n % 3 != 1) for n in range(240)]
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        whole = (await listing(scope='stored'))['result']
        assert whole['next_cursor'] is None
        unpaged = [row['id'] for row in whole['sessions']]
        assert len(unpaged) == 160
        pages = await _follow(listing, limit=7)
        assert all(len(page) == 7 for page in pages[:-1])
        assert [sid for page in pages for sid in page] == unpaged


@pytest.mark.asyncio
async def test_query_lists_only_matching_titles_and_pages_with_its_own_cursor(tmp_path, monkeypatch):
    rows = [(f'old{n}', f'needle notes {n}', True) for n in range(3)]
    rows += [(f'mid{n}', f'skip me needle {n}', False) for n in range(2)]
    rows += [(f'new{n:02}', f'chat {n}', True) for n in range(12)]
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        first = (await listing(scope='stored', limit=5))['result']
        assert not {'old0', 'old1', 'old2'} & {row['id'] for row in first['sessions']}
        pages = await _follow(listing, query='needle', limit=2)
        assert sorted(sid for page in pages for sid in page) == ['old0', 'old1', 'old2']
        assert len(pages) == 2
        assert (await listing(scope='stored', query='no such title'))['result'] == {
            'sessions': [], 'scope': 'stored', 'next_cursor': None}


@pytest.mark.asyncio
async def test_a_cursor_continues_a_listing_with_long_non_ascii_filters(tmp_path, monkeypatch):
    # The longest title a session can have, in a script JSON escapes, in a deeply nested folder.
    title = '\u4f1a\u8bdd\u6807\u9898' * 24
    folder = str(tmp_path.joinpath(*['\u9879\u76ee' * 20] * 12))
    rows = [(f'deep{n}', f'{title} {n}', True) for n in range(3)]
    async with _stored(tmp_path, monkeypatch, rows, cwd=folder) as listing:
        pages = await _follow(listing, query=title, workspace=folder, limit=1)
        assert sorted(sid for page in pages for sid in page) == ['deep0', 'deep1', 'deep2']


@pytest.mark.asyncio
async def test_cursor_and_query_refusals(tmp_path, monkeypatch):
    rows = [(f'needle{n}', f'needle {n}', True) for n in range(4)]
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        page = (await listing(scope='stored', query='needle', limit=1))['result']
        cursor = page['next_cursor']
        assert isinstance(cursor, str)
        assert 'result' in await listing(scope='stored', query='needle', limit=3, cursor=cursor)
        # The same cursor with an offset no store can hold: refused like any cursor the method did not issue.
        held = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
        held[1] = 2**63
        too_large = base64.urlsafe_b64encode(json.dumps(held).encode()).decode().rstrip('=')
        refused = [
            {'scope': 'stored', 'query': 'other', 'cursor': cursor},
            {'scope': 'stored', 'cursor': cursor},
            {'scope': 'stored', 'query': 'needle', 'workspace': str(tmp_path / 'x'), 'cursor': cursor},
            {'scope': 'stored', 'query': 'needle', 'include_hidden': True, 'cursor': cursor},
            {'cursor': cursor},
            {'scope': 'live', 'query': 'needle'},
            {'query': 'needle'},
            {'title': 'needle 1', 'query': 'needle'},
            {'scope': 'stored', 'query': '   '},
            {'scope': 'stored', 'query': 'x' * 201},
            {'scope': 'stored', 'cursor': 'not a cursor'},
            {'scope': 'stored', 'cursor': cursor[:-4]},
            {'scope': 'stored', 'query': 'needle', 'cursor': too_large},
        ]
        for params in refused:
            reply = await listing(**params)
            assert reply['error']['data']['reason'] == 'invalid_params', (params, reply)


def _held(cursor):
    """The fields an issued cursor carries: its tag, the position, then the binding digest."""
    return json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))


def _forged(cursor, **fields):
    """*cursor* with held fields replaced by index (``f1=...`` replaces field 1)."""
    held = _held(cursor)
    for name, value in fields.items():
        held[int(name[1:])] = value
    return base64.urlsafe_b64encode(json.dumps(held).encode()).decode().rstrip('=')


def _conversation(db, sid, tmp_path):
    """One more old local conversation of this profile, started now."""
    from tests.fixtures.storage_seed import seed_messages, seed_session
    seed_session(db, sid, 'cli', model='m', cwd=str(tmp_path))
    seed_messages(db, sid, {'role': 'user', 'content': f'{sid} question'})
    db.sessions.end(sid, 'cli_exit')


@pytest.mark.asyncio
async def test_the_oldest_walk_misses_nothing_that_stays_listable_while_the_store_changes(tmp_path, monkeypatch):
    from tests.fixtures.storage_seed import seed_messages
    rows = [(f's{n:02}', None, True) for n in range(12)]
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        db = listing.db
        first = (await listing(scope='stored', order='oldest', limit=5))['result']
        listed = [row['id'] for row in first['sessions']]
        # Between pages: two listed rows leave, a later one gains activity, a new conversation starts.
        db.sessions.set_hidden('s03', True)
        db.sessions.set_archived('s04', True)
        seed_messages(db, 's09', {'role': 'user', 'content': 'back again'})
        _conversation(db, 's99', tmp_path)
        pages = await _follow(listing, first['next_cursor'], order='oldest', limit=5)
        listed += [sid for page in pages for sid in page]
        assert listed == [sid for sid, _, _ in rows] + ['s99']


@pytest.mark.asyncio
async def test_the_oldest_walk_lists_every_conversation_once_even_as_rows_change_between_storage_reads(
        tmp_path, monkeypatch):
    # Every third storage row belongs to another profile: 160 of 240 are offered, so one call reads two 200-row
    # storage batches.
    from persistence.sqlite.conversation.sessions import SQLiteSessionRepository
    from tests.fixtures.storage_seed import seed_messages
    rows = [(f's{n:03}', None, n % 3 != 1) for n in range(240)]
    offered = [sid for sid, _, mine in rows if mine]
    read = SQLiteSessionRepository.list_sessions
    reads = []
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        pages, cursor = [], None
        while True:
            reply = (await listing(scope='stored', order='oldest', limit=7,
                                   **({'cursor': cursor} if cursor else {})))['result']
            pages.append([row['id'] for row in reply['sessions']])
            cursor = reply['next_cursor']
            if cursor is None:
                break
            assert len(pages) < 100
        assert all(len(page) == 7 for page in pages[:-1])
        assert [sid for page in pages for sid in page] == offered

        # One call: between its two storage reads a row the first read listed is hidden and a row of the second
        # gains activity; neither moves where the second read starts.
        def change_between_reads(self, query, window, *, compact_rows=False):
            if reads:
                assert listing.db.sessions.set_hidden('s000', True)
                seed_messages(listing.db, 's230', {'role': 'user', 'content': 'back again'})
            reads.append(query.after)
            return read(self, query, window, compact_rows=compact_rows)

        with monkeypatch.context() as hook:
            hook.setattr(SQLiteSessionRepository, 'list_sessions', change_between_reads)
            during = (await listing(scope='stored', order='oldest'))['result']
    assert reads[0] is None and reads[1] is not None  # the change landed between two reads of one call
    assert [row['id'] for row in during['sessions']] == offered
    assert during['next_cursor'] is None


@pytest.mark.asyncio
async def test_the_oldest_walk_lists_a_compressed_conversation_once_under_its_current_segment(tmp_path, monkeypatch):
    # s01 was compressed into s01-tip: the walk lists the tip in the root's place, and a page ending on it resumes
    # after the root's stored row (the tip is never listed again on its own).
    from tests.fixtures.storage_seed import seed_messages, seed_session
    rows = [(f's{n:02}', None, True) for n in range(4)]
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        db = listing.db
        db.sessions.reopen('s01')
        db.sessions.end('s01', 'compression')
        seed_session(db, 's01-tip', 'cli', model='m', cwd=str(tmp_path), parent_session_id='s01')
        seed_messages(db, 's01-tip', {'role': 'user', 'content': 'continued'})
        db.sessions.end('s01-tip', 'cli_exit')
        whole = [row['id'] for row in (await listing(scope='stored', order='oldest'))['result']['sessions']]
        pages = await _follow(listing, order='oldest', limit=1)
        assert [sid for page in pages for sid in page] == whole
        assert 's01' not in whole and whole.count('s01-tip') == 1 and len(whole) == 4


@pytest.mark.asyncio
async def test_the_runtime_advertises_the_stable_walk(tmp_path, monkeypatch):
    async with _stored(tmp_path, monkeypatch, []) as listing:
        described = await listing.native.dispatch({'id': 2, 'method': 'runtime.describe', 'params': {}})
        assert 'session-list-stable-walk-v1' in described['result']['capabilities']


@pytest.mark.asyncio
async def test_order_refusals(tmp_path, monkeypatch):
    rows = [(f's{n}', f'needle {n}', True) for n in range(4)]
    async with _stored(tmp_path, monkeypatch, rows) as listing:
        oldest = (await listing(scope='stored', order='oldest', limit=1))['result']['next_cursor']
        recent = (await listing(scope='stored', limit=1))['result']['next_cursor']
        assert 'result' in await listing(scope='stored', order='oldest', limit=2, cursor=oldest)
        assert 'result' in await listing(scope='stored', order='recent', limit=2, cursor=recent)
        # The default order is accepted wherever the field is, like any other defaulted field.
        for params in ({'order': 'recent'}, {'scope': 'live', 'order': 'recent'}):
            assert 'result' in await listing(**params), params
        refused = [
            {'scope': 'stored', 'order': 'newest'},
            {'scope': 'stored', 'order': 1},
            {'order': 1},
            {'scope': 'live', 'order': None},
            {'order': 'oldest'},
            {'scope': 'live', 'order': 'oldest'},
            {'title': 'needle 1', 'order': 'oldest'},
            {'scope': 'stored', 'order': 'oldest', 'query': 'needle'},
            # A cursor pages only the order and the filters that issued it.
            {'scope': 'stored', 'cursor': oldest},
            {'scope': 'stored', 'order': 'oldest', 'cursor': recent},
            {'scope': 'stored', 'order': 'oldest', 'include_hidden': True, 'cursor': oldest},
            {'scope': 'stored', 'order': 'oldest', 'workspace': str(tmp_path / 'x'), 'cursor': oldest},
            # A key no stored row can have, or that SQLite cannot bind back.
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f1=None)},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f1=True)},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f1=[1.0])},
            {'scope': 'stored', 'order': None},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f1=float('nan'))},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f1=10**400)},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f1=2**64)},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f2='')},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f2=7)},
            {'scope': 'stored', 'order': 'oldest', 'cursor': _forged(oldest, f2=chr(0xD800))},
        ]
        for params in refused:
            reply = await listing(**params)
            assert reply['error']['data']['reason'] == 'invalid_params', (params, reply)
        # An infinite cell is a key SQLite binds and orders: nothing of this store sorts after it.
        past = await listing(scope='stored', order='oldest', cursor=_forged(oldest, f1=float('inf')))
        assert past['result'] == {'sessions': [], 'scope': 'stored', 'next_cursor': None}


@pytest.mark.asyncio
async def test_an_oldest_cursor_resumes_only_in_the_profile_and_for_the_reader_it_was_issued_to(tmp_path, monkeypatch):
    # Resumed in another profile's store (a host-scoped socket pages several), or for a reader offered other rows
    # (another subject, or the same one with an operator grant, which also sees other owners' closed sessions), an
    # oldest key would skip rows that reader never saw and still end at null: refused like any foreign cursor.
    from gateway.session_controls import AuthorityConnection
    rows = [(f's{n}', None, True) for n in range(3)]
    homes = [tmp_path / 'a', tmp_path / 'b']
    for home in homes:
        home.mkdir()
    async with _stored(homes[0], monkeypatch, rows) as first:
        oldest = (await first(scope='stored', order='oldest', limit=1))['result']['next_cursor']
        authority = first.native.authority
        for user_id, operator in (('someone-else', False), ('native', True)):
            other = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': user_id,
                'profile_id': authority.profile_id, 'instance_id': 'owner'}, operator=operator)
            try:
                reply = await other.dispatch({'id': 1, 'method': 'session.list',
                                              'params': {'scope': 'stored', 'order': 'oldest', 'cursor': oldest}})
                assert reply['error']['data']['reason'] == 'invalid_params', (user_id, operator, reply)
            finally:
                await other.close()
        # The same reader on a new connection (a reconnect) continues its walk.
        again = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
            'profile_id': authority.profile_id, 'instance_id': 'owner'})
        try:
            reply = await again.dispatch({'id': 1, 'method': 'session.list',
                                          'params': {'scope': 'stored', 'order': 'oldest', 'cursor': oldest}})
            assert 'result' in reply, reply
        finally:
            await again.close()
        async with _stored(homes[1], monkeypatch, rows) as sibling:
            reply = await sibling(scope='stored', order='oldest', cursor=oldest)
            assert reply['error']['data']['reason'] == 'invalid_params', reply
            own = (await sibling(scope='stored', order='oldest', limit=1))['result']['next_cursor']
            assert 'result' in await sibling(scope='stored', order='oldest', cursor=own)


@pytest.mark.asyncio
async def test_the_oldest_walk_refuses_a_reader_it_offers_no_rows(tmp_path, monkeypatch):
    # A null cursor from the oldest walk claims coverage, so a reader the stored scope offers nothing gets a refusal,
    # never an empty walk that looks complete; the picker's recent order keeps its empty page.
    from gateway.session_controls import AuthorityConnection
    async with _stored(tmp_path, monkeypatch, [(f's{n}', None, True) for n in range(3)]) as listing:
        oldest = (await listing(scope='stored', order='oldest', limit=1))['result']['next_cursor']
        remote = AuthorityConnection(listing.native.authority, object(), {'provider': 'remote', 'user_id': 'remote',
            'profile_id': str(tmp_path), 'instance_id': 'owner'}, operator=True)
        try:
            async def as_remote(**params):
                return await remote.dispatch({'id': 1, 'method': 'session.list', 'params': params})
            # Another reader's cursor is foreign to this one, so only a fresh walk reaches the reader check.
            for params, reason in (({}, 'permission_denied'), ({'cursor': oldest}, 'invalid_params')):
                reply = await as_remote(scope='stored', order='oldest', **params)
                assert reply['error']['data']['reason'] == reason, (params, reply)
            assert (await as_remote(scope='stored'))['result'] == {'sessions': [], 'scope': 'stored', 'next_cursor': None}
        finally:
            await remote.close()


@pytest.mark.asyncio
async def test_the_oldest_walk_never_issues_a_cursor_it_would_refuse(tmp_path, monkeypatch):
    # A page ending on a key too long for a cursor answers storage_unavailable instead of a cursor decode refuses.
    long_id = 's1' + 'x' * 900
    async with _stored(tmp_path, monkeypatch, [('s0', None, True), (long_id, None, True), ('s2', None, True)]) as listing:
        first = (await listing(scope='stored', order='oldest', limit=1))['result']
        assert [row['id'] for row in first['sessions']] == ['s0']
        reply = await listing(scope='stored', order='oldest', limit=1, cursor=first['next_cursor'])
        assert reply['error']['data']['reason'] == 'storage_unavailable', reply
