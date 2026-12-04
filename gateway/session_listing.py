"""Read-only native picker history; enumeration never adopts a transcript."""
import base64
import binascii
import dataclasses
import hashlib
import json
import math

from persistence.core.errors import AuthorityRefusal
from session_rules.legacy_local import client_history_row, validate_legacy_row

from gateway.owner_identity import same_owner
from gateway.session_persistence import authority_persistence, owner_rule
from gateway.session_route_recovery import _messaging_platform, mountable

# Local labels (a cron run is a canonical local session whose last viewer is its own fire).
_LOCAL_SOURCES = ('cli', 'tui', 'gui', 'desktop', 'local', 'cron')
_CURSOR_MAX_CHARS = 1024
_QUERY_MAX_CHARS = 200
_BATCH = 200


class _OffsetWalk:
    """``order: "recent"``, the picker's: the chain's last activity, newest first, resumed at the storage offset of the
    first row no read has examined. A new message or a hidden row between two reads shifts that offset, so a null
    cursor from this walk proves nothing about coverage."""

    tag, order = 'l1', 'LAST_ACTIVE'

    def __init__(self, held=(0,)):
        (self.offset,) = held

    @staticmethod
    def valid(held):
        return len(held) == 1 and type(held[0]) is int and 0 <= held[0] < 2**63

    def window(self, listing):
        from persistence.conversation.sessions import SessionWindow
        return listing, SessionWindow(limit=_BATCH, offset=self.offset)

    def passed(self, entry):
        self.offset += 1

    def held(self):
        return [self.offset]


class _KeyWalk:
    """``order: "oldest"``: the stored ``(started_at, id)``, oldest first (``SessionOrder.STARTED_AT_ASC``), resumed
    after the key of the last row examined, exactly as stored (``SessionListEntry.order_key``). No write moves that
    key, so activity, hiding, archiving or deleting a row never makes a walk skip another one, and a local lineage
    reset mid-walk stamps its new segment after it (inside the reset's write), as long as the segment it replaces
    did not start later than that stamp (a host clock that stepped backward, a future-dated or damaged start). A
    conversation that becomes listable mid-walk (a new, imported or recovered row, whose start may
    predate the cursor) may or may not appear. A key storage cannot hand back to compare against (a damaged cell)
    ends the call with ``storage_unavailable`` rather than a walk that restarts or skips."""

    tag, order = 'k1', 'STARTED_AT_ASC'

    def __init__(self, held=None):
        self.key = None if held is None else (held[0], held[1])

    @staticmethod
    def valid(held):
        return (len(held) == 2 and _storable(held[0]) and isinstance(held[1], str) and 0 < len(held[1])
                and _storable(held[1]))

    def window(self, listing):
        from persistence.conversation.sessions import SessionWindow
        return dataclasses.replace(listing, after=self._resumable()), SessionWindow(limit=_BATCH)

    def passed(self, entry):
        self.key = () if entry.order_key is None else entry.order_key  # no key to resume on: refused, never a restart

    def held(self):
        return list(self._resumable())

    def _resumable(self):
        """The key the next read resumes after (None: the walk's start). A key it cannot bind back (missing, a
        NaN or out-of-range cell) is refused only when a read or a cursor would resume on it."""
        if self.key is None:
            return None
        if not self.valid(list(self.key)):
            raise AuthorityRefusal('storage_unavailable')
        return tuple(self.key)


def _storable(value):
    """Whether *value* binds as the SQLite cell it came from: a float other than NaN (SQLite stores NaN as NULL, while
    it orders an infinite cell like any other real), a 64-bit integer, or UTF-8 text."""
    if type(value) is float:
        return not math.isnan(value)
    if type(value) is int:
        return -2**63 <= value < 2**63
    if type(value) is str:
        try:
            value.encode('utf-8')
        except UnicodeEncodeError:
            return False
        return True
    return False


_WALKS = {'recent': _OffsetWalk, 'oldest': _KeyWalk}


def check_page_params(params):
    """``query``, ``cursor`` and ``order: "oldest"`` filter and page the stored listing only; anything else is
    ``invalid_params``. ``order: "recent"`` is the default, so any scope takes it. ``query`` matches in the
    ``recent`` order only."""
    query, cursor, order = params.get('query'), params.get('cursor'), params.get('order')
    if 'order' in params and not (isinstance(order, str) and order in _WALKS):
        raise AuthorityRefusal('invalid_params', field='order')  # the contract types it 'recent' | 'oldest'
    given = [name for name, value in (('query', query), ('cursor', cursor)) if value is not None]
    if order == 'oldest':
        given.append('order')
    if not given:
        return
    if params.get('scope') != 'stored' or 'title' in params:
        raise AuthorityRefusal('invalid_params', field=given[0])
    if query is not None and not (isinstance(query, str) and query.strip() and len(query) <= _QUERY_MAX_CHARS):
        raise AuthorityRefusal('invalid_params', field='query')
    if cursor is not None and not isinstance(cursor, str):
        raise AuthorityRefusal('invalid_params', field='cursor')
    if order == 'oldest' and query is not None:
        raise AuthorityRefusal('invalid_params', field='query')


def _binding(authority, actor, workspace, query, include_hidden, order):
    """What a cursor pages: its filters and, for ``oldest``, the profile and the reader its key was read for (every
    actor field a row's judgment reads: subject and capabilities, ``session:operator`` included). Resumed in another
    profile's store (a host-scoped socket pages several) or for a reader offered other rows, an oldest key would skip
    rows that reader never saw and still end at null. A ``recent`` cursor's binding predates ``order``, so it names
    neither."""
    if order == 'recent':
        return (workspace, query, include_hidden)
    return (workspace, query, include_hidden, order, authority.profile_id, actor.subject, sorted(actor.capabilities))


def _binding_digest(binding):
    """The filters a cursor pages, at a fixed size: a cursor must fit ``_CURSOR_MAX_CHARS`` whatever their length."""
    return hashlib.sha256(json.dumps(list(binding)).encode()).hexdigest()[:32]


def _encode_cursor(walk, binding):
    """*walk*: where the next page resumes; *binding*: the filters it pages. A key too long for a cursor
    ``_decode_cursor`` would take back (a very long stored id or text cell) is ``storage_unavailable``: never a cursor
    this method would refuse."""
    held = [walk.tag, *walk.held(), _binding_digest(binding)]
    cursor = base64.urlsafe_b64encode(json.dumps(held).encode()).decode().rstrip('=')
    if len(cursor) > _CURSOR_MAX_CHARS:
        raise AuthorityRefusal('storage_unavailable')
    return cursor


def _decode_cursor(cursor, binding, walk_type):
    """The *walk_type* walk *cursor* resumes; ``invalid_params`` for any cursor this order and *binding* did not issue."""
    try:
        if len(cursor) > _CURSOR_MAX_CHARS:
            raise ValueError('cursor too long')
        held = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
        tag, position, digest = held[0], held[1:-1], held[-1]
    except (TypeError, ValueError, binascii.Error, IndexError, KeyError):
        raise AuthorityRefusal('invalid_params', field='cursor') from None
    if tag != walk_type.tag or not walk_type.valid(position) or digest != _binding_digest(binding):
        raise AuthorityRefusal('invalid_params', field='cursor')
    return walk_type(position)


def _excluded_sources():
    """Main's picker listed every source but the internal ones; the API transport has its own restore.
    Plugin platforms are ``Platform`` pseudo-members enum iteration never yields, so the query
    excludes rather than enumerates, and each messaging row is judged by the cold mount's own check."""
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    return (*INTERNAL_LISTING_SOURCES, 'api_server')


def _picker_row(row_id, row, tip, sid):
    return {'id': row_id, 'session_id': sid, 'resolved_id': sid, 'title': row.title or '',
            'source': tip.source, 'started_at': row.started_at,
            'message_count': row.message_count, 'model': tip.model, 'running': False}


def _own_profile(store):
    from persistence_assembly import store_owner_name
    return store_owner_name(store.scope.profile_dir) or 'default'


def _native_reader(authority, actor):
    """The native transport old local rows are offered to: the one that may resume (adopt) them."""
    return (getattr(authority, '_native_legacy_transports', {}).get(actor.transport_id) == actor
            and {'session:read', 'session:create'} <= actor.capabilities)


def legacy_readable(authority, actor, sid):
    """Whether this picker lists old local row *sid* (unadopted: no receipt, no route) to *actor*, so a
    read of it may show it without adopting it (``gateway/session_stored_reads.py``)."""
    from gateway.session_local_migration import legacy_row
    store = authority_persistence(authority)
    row = store.sessions.get(sid)
    if actor.profile_id != authority.profile_id or row is None or not _native_reader(authority, actor):
        return False
    rule = owner_rule()
    try:
        validate_legacy_row(_own_profile(store), legacy_row(row), subject=actor.subject, rule=rule)
        return store.bindings.authorize_history(session_id=sid, profile_id=actor.profile_id, subject=actor.subject,
                                                may_create='session:create' in actor.capabilities, owner=rule)
    except AuthorityRefusal as exc:
        if exc.reason not in {'not_found', 'permission_denied'}:
            raise
        return False


class _StoredRows:
    """What one stored listing call offers for each storage row it examines. *seen*: the ids this call already
    listed (a messaging lineage under its root, a closed local session under its owner, each once)."""

    def __init__(self, authority, actor, store):
        from gateway.session_local_migration import legacy_row
        self.authority, self.actor, self.store = authority, actor, store
        self.own_profile, self.rule, self.seen, self.legacy_row = _own_profile(store), owner_rule(), set(), legacy_row

    def listed(self, entry):
        """``(picker row, (first row, current segment, listed row))`` for a row this actor may resume, else None."""
        row = entry.session
        local = row.source in _LOCAL_SOURCES or client_history_row(self.legacy_row(row), self.rule)
        if not local and _messaging_platform(row.source) is None:
            return None  # neither a local nor a messaging label (acp, unknown, ...): nothing this picker resumes
        sid = self.store.lineage.tip(row.session_id)
        tip = self.store.sessions.get(sid)
        if tip is None:
            return None
        if not local:
            # A messaging conversation, under its lineage root (the cold mount; the listing
            # projects a compressed lineage onto its tip): this profile's rows the mount opens.
            root = entry.lineage_root_id or row.session_id
            if row.profile_name not in (None, '', self.own_profile) or not mountable(self.authority, root):
                return None
            return self._once(root, _picker_row(root, row, tip, root), (root, sid, entry))
        closed = _closed_local_session(self.authority, self.actor, row, tip)
        if closed is not None:
            return self._once(closed['id'], closed, (closed['id'], sid, entry))
        if not legacy_readable(self.authority, self.actor, sid):
            return None
        return _picker_row(row.session_id, row, tip, sid), (entry.lineage_root_id or row.session_id, sid, entry)

    def _once(self, listed_id, picker_row, source):
        if listed_id in self.seen:
            return None
        self.seen.add(listed_id)
        return picker_row, source


def stored_picker_sessions(authority, actor, *, limit, include_hidden=False, workspace=None, picker=False,
                           query=None, cursor=None, order='recent'):
    """Offer legacy local rows only to the same native transport that may resume them.

    Canonical sessions are already in the live feed. Old local rows have no policy
    receipt until explicit resume; listing them must not claim or restore anything.
    *workspace*: only the folder's rows (``hermes -c``'s rule). *picker*: each row carries the picker
    fields, from the columns the listing already read (``gateway/session_picker_fields.py``).
    *query*: only titles or ids containing it (``list_sessions_rich(search_query=)``). *cursor*: continue after
    the page that returned it; ``next_cursor`` is None once the storage listing is exhausted. *order*: ``recent``
    (the picker's) or ``oldest``, the walk whose null ``next_cursor`` proves every conversation listable for the
    whole walk was listed (``_KeyWalk``). A cursor holds the position of the stored row behind a conversation this
    call listed, never of one it skipped: a call stops reading at the row that fills its page.
    """
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    binding = _binding(authority, actor, workspace, query, include_hidden, order)
    walk = _decode_cursor(cursor, binding, _WALKS[order]) if cursor is not None else _WALKS[order]()
    if not _native_reader(authority, actor):
        if order == 'oldest':
            # A null cursor from this walk is a coverage claim; a reader offered no stored rows gets a refusal, not
            # an empty walk that looks complete.
            raise AuthorityRefusal('permission_denied')
        return {'sessions': [], 'scope': 'stored', 'next_cursor': None}
    from persistence.conversation.sessions import SessionOrder, SessionQuery
    store = authority_persistence(authority)
    judge = _StoredRows(authority, actor, store)
    listing = SessionQuery(exclude_sources=_excluded_sources(), order=SessionOrder[walk.order],
                           include_hidden=include_hidden, workspace_key=workspace, search_text=query)
    sessions, sources, exhausted = [], [], False  # sources: (first row, current segment, listed row)
    while len(sessions) < limit:
        rows = store.sessions.list_sessions(*walk.window(listing), compact_rows=True)
        examined = 0
        for entry in rows:
            walk.passed(entry)
            examined += 1
            listed = judge.listed(entry)
            if listed is not None:
                sessions.append(listed[0])
                sources.append(listed[1])
                if len(sessions) == limit:
                    break
        if len(rows) < _BATCH:
            exhausted = examined == len(rows)
            break
    if picker and sessions:
        from gateway.session_picker_fields import fill_picker_fields
        fill_picker_fields(store, [(row, *source) for row, source in zip(sessions, sources)])
    return {'sessions': sessions, 'scope': 'stored',
            'next_cursor': None if exhausted else _encode_cursor(walk, binding)}


def _closed_local_session(authority, actor, row, tip):
    """A canonical local session (created here, or adopted from main) its last viewer closed: main's
    picker listed it as resumable. None for anything else, including a session another principal owns."""
    from gateway.session_contract import SessionRef
    from gateway.session_local_close import closed_and_unviewed
    owner = tip.chat_id
    live = authority.sessions.get(owner) if owner else None
    if live is None:
        if not owner or not _stored_closed(authority, actor, owner):
            return None
    else:
        try:
            handle = authority._handle(SessionRef(authority.profile_id, owner))
            authority.authorize(actor, handle.ref, 'session:read')
        except AuthorityRefusal:
            return None
        if not closed_and_unviewed(authority, owner, handle):
            return None
    return {'id': owner, 'session_id': owner, 'resolved_id': owner, 'title': tip.title or row.title or '',
            'source': tip.source, 'started_at': row.started_at,
            'message_count': row.message_count, 'model': tip.model, 'running': False}


def _stored_closed(authority, actor, owner):
    """Boot leaves an ended session unrestored and a listing never restores one (a worker thread): judge
    its stored receipt as ``authorize`` and ``closed_and_unviewed`` would after a restore. No viewer.
    The stored receipt is judged by the checks a restore runs on it (``restorable_receipt``); the
    restore's live route check (another session on its route) stays the restore's."""
    from gateway.session_local_recovery import restorable_receipt
    if actor.profile_id != authority.profile_id or 'session:read' not in actor.capabilities:
        return False
    store = authority_persistence(authority)
    try:
        receipt, entry = restorable_receipt(authority, owner)
        row = store.sessions.get(entry.session_id)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    return ((same_owner(receipt['principal_id'], actor.subject) or 'session:operator' in actor.capabilities)
            and row is not None and row.ended_at is not None
            and not store.admissions.list(session_id=owner))
