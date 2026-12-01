"""``serves_same_store`` on SQLite is holder identity: a handle opened after ``state.db`` was replaced serves the new
generation, and the handle that held the old one does not serve the same store as it."""

import contextlib
import os
import sqlite3

import pytest

from persistence import DeletedWalGeneration, StoreQuarantined, StoreReplaced
from persistence.conversation.sessions import NewSession, SessionQuery
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.health import mark_storage_corrupt, reset_storage_state
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder

_READS = [
    lambda store: store.sessions.metadata('s'),
    lambda store: store.sessions.picker_sessions(SessionQuery()),
    lambda store: store.lineage.lineage('s'),
]
_READ_IDS = ['physical-metadata', 'picker-page', 'lineage-identity']


def _replace_state_db(home, owner):
    donor = StoreHolder(home / "donor" / "state.db")
    donor.set_meta("who", "replacement")
    donor.close()
    owner.state_meta.set("who", "original")
    held = raw_holder(owner)
    # Quiesce the WAL so a new connection reads the replacement's pages, not the old generation's frames.
    with held._lock:
        held._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    os.replace(home / "donor" / "state.db", home / "state.db")


@pytest.mark.platforms('posix')  # Windows refuses replacing a database while its handle is open.
def test_a_handle_opened_after_the_file_was_replaced_serves_another_generation(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        _replace_state_db(tmp_path, owner)
        with open_persistence(profile_scope(home=tmp_path), eager=True) as late:
            assert late.state_meta.get("who") == "replacement"
            assert not owner.serves_same_store(late) and not late.serves_same_store(owner)


def test_handles_on_an_unreplaced_file_serve_the_same_store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        owner.state_meta.set("who", "original")
        with open_persistence(profile_scope(home=tmp_path), eager=True) as late:
            assert owner.serves_same_store(late) and late.serves_same_store(owner)


@pytest.mark.platforms('posix')  # Exercise actual open-file replacement on hosts that support it.
@pytest.mark.parametrize('read', _READS, ids=_READ_IDS)
def test_committed_metadata_readers_refuse_a_replaced_generation(tmp_path, read):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        owner.sessions.create(NewSession('s', 'cli'))
        assert read(owner)  # warm the real reader before the file identity changes
        _replace_state_db(tmp_path, owner)
        with pytest.raises(StoreReplaced):
            read(owner)
        held = raw_holder(owner)
        assert held._db_replaced
        with held._lock:
            flag = getattr(sqlite3, 'SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE', None)
            if flag is not None and hasattr(held._conn, 'getconfig'):
                assert held._conn.getconfig(flag)
    # Closing the refused handle must leave the replacement untouched.
    with open_persistence(profile_scope(home=tmp_path), eager=True) as fresh:
        assert fresh.state_meta.get('who') == 'replacement'
        assert fresh.sessions.metadata('s') is None


@pytest.mark.platforms('posix')
@pytest.mark.parametrize('read', _READS, ids=_READ_IDS)
def test_committed_metadata_readers_refuse_replacement_during_read(tmp_path, monkeypatch, read):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        owner.sessions.create(NewSession('s', 'cli'))
        holder = raw_holder(owner)
        original = holder._read_retrying_ioerr
        replaced = False

        def replace_after_select(fn):
            nonlocal replaced
            result = original(fn)  # actual SQLite SELECT, then replace before the public read returns
            if not replaced:
                replaced = True
                _replace_state_db(tmp_path, owner)
            return result

        monkeypatch.setattr(holder, '_read_retrying_ioerr', replace_after_select)
        with pytest.raises(StoreReplaced):
            read(owner)
        assert replaced and holder._db_replaced


@pytest.mark.parametrize('read', _READS, ids=_READ_IDS)
@pytest.mark.parametrize('flag,error', [
    ('_db_replaced', StoreReplaced),
    ('_db_wal_generation_lost', DeletedWalGeneration),
    ('_db_corrupt', StoreQuarantined),
])
def test_committed_metadata_readers_respect_sticky_quarantine(tmp_path, monkeypatch, read, flag, error):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        owner.sessions.create(NewSession('s', 'cli'))
        assert read(owner)
        holder = raw_holder(owner)

        def unexpected_select(_fn):
            raise AssertionError('a quarantined identity read reached SQLite')

        monkeypatch.setattr(holder, '_read_retrying_ioerr', unexpected_select)
        setattr(holder, flag, True)
        try:
            with pytest.raises(error):
                read(owner)
        finally:
            setattr(holder, flag, False)  # synthetic flags own no retired WAL to capture during fixture cleanup


@pytest.mark.parametrize('read', _READS, ids=_READ_IDS)
def test_committed_metadata_readers_respect_another_holders_corruption_report(tmp_path, read):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        owner.sessions.create(NewSession('s', 'cli'))
        holder = raw_holder(owner)
        assert not holder._db_corrupt
        mark_storage_corrupt(holder.db_path, 'structural damage reported by another holder')
        try:
            with pytest.raises(StoreQuarantined):
                read(owner)
            assert holder._db_corrupt
            with holder._lock:
                flag = getattr(sqlite3, 'SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE', None)
                if flag is not None and hasattr(holder._conn, 'getconfig'):
                    assert holder._conn.getconfig(flag)
        finally:
            reset_storage_state(holder.db_path)  # the latch belongs only to this disposable fixture


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('read', _READS, ids=_READ_IDS)
@pytest.mark.parametrize('kind', ['writer', 'reader', 'reader-unrecorded'])
def test_committed_metadata_refuses_fresh_unlatched_wal_loss(tmp_path, read, kind):
    from tests.persistence_sqlite.core.test_deleted_wal_generation_guard import lose_sidecars
    with open_persistence(profile_scope(home=tmp_path), eager=True) as owner:
        owner.sessions.create(NewSession('s', 'cli'))
        opened = contextlib.nullcontext(owner) if kind == 'writer' else open_persistence_reader(tmp_path)
        with opened as reader:
            assert read(reader)
            holder = raw_holder(reader)
            assert holder._db_sidecar_identity and not holder._db_wal_generation_lost
            if kind != 'writer':
                assert holder.read_only and not holder._wal_active
            if kind == 'reader-unrecorded':
                # Existing descriptor-probe branch: a healthy empty identity is not loss,
                # but losing the real mapped sidecars before the next read must refuse.
                holder._db_sidecar_identity = {}
                assert read(reader)
                assert holder._db_sidecar_identity
                holder._db_sidecar_identity = {}
            lose_sidecars(holder.db_path, rename=False)
            with pytest.raises(DeletedWalGeneration):
                read(reader)
            assert holder._db_wal_generation_lost
