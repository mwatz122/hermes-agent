"""Desktop/Ink projections of existing owner state, plus the session-scoped process verbs.

No legacy server, manager construction, process recovery, or execution on reads. ``process.stop``
and ``process.kill`` stop only processes ``process.list`` projects for the session; ``reload.mcp``
reconciles only the requesting profile's MCP servers; ``file.attach`` stages for one owned session.
"""
import asyncio
from functools import partial
from pathlib import Path
import sys

from gateway.session_busy_controls import authorize
from gateway.session_contract import SUBSCRIPTION_REQUIRED
from persistence.core.errors import AuthorityRefusal


_SUBAGENT_FIELDS = (
    'subagent_id', 'parent_id', 'depth', 'goal', 'delegation_id', 'model',
    'started_at', 'status', 'tool_count', 'last_tool', 'accepting_steer',
)
_TAIL_BYTES = 16384
_PROCESS_TAIL_CHARS = 32768  # main's dock tail view (cli_process_dock.process_tail)


def handlers(connection):
    return {**{name: partial(read, connection, kind=kind) for name, kind in {
        'session.control.read': 'control', 'process.list': 'processes',
        'subagent.list': 'subagents', 'subagent.tail': 'tail',
    }.items()}, 'session.inspect': partial(inspect_session, connection),
        'session.inspect.metadata': partial(inspect_session, connection, metadata_only=True),
        'session.inspect.metadata.batch': partial(inspect_metadata_batch, connection),
        'approval.pending': partial(approvals, connection),
        'approval.received': partial(approvals, connection, ack=True),
        'process.stop': partial(stop_processes, connection),
        'process.kill': partial(kill_process, connection), 'reload.mcp': partial(reload_mcp, connection),
        'file.attach': partial(attach_file, connection), 'tools.show': partial(show_tools, connection),
        'skills.reload': partial(reload_skills, connection),
        **{name: partial(subagent_control, connection, steer=name == 'subagent.steer')
           for name in ('subagent.steer', 'subagent.interrupt')}}


async def inspect_session(connection, ref, params, *, metadata_only=False):
    """Inspect a receipt-backed local identity without restoring its route or input ownership."""
    from gateway.session_authorities import require_serving
    authority, actor = connection.authority, connection.actor
    if (set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id
            or (params.get('profile') is not None and not isinstance(params['profile'], str))):
        raise AuthorityRefusal('invalid_params')
    require_serving(authority)
    if actor.profile_id != authority.profile_id or ref.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if 'session:read' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    live, epoch = authority.sessions.get(ref.session_id), authority.epoch
    live_identity = _inspection_live_identity(live)
    result = await asyncio.to_thread(_inspect_local, authority, actor, ref, live, epoch, metadata_only)
    # Retirement/replacement can run while the worker reads: a prior live generation never
    # lends its identity to a replacement. A cold read never publishes or pins a LiveSession.
    require_serving(authority)
    if (authority.epoch != epoch or authority.sessions.get(ref.session_id) is not live
            or _inspection_live_identity(live) != live_identity):
        raise AuthorityRefusal('stale_generation')
    return result


async def inspect_metadata_batch(connection, ref, params):
    """Project exact local IDs on this authority without any per-session attach."""
    from gateway.session_authorities import require_serving
    from tui_gateway.contracts.canonical_stored_reads import METADATA_INSPECTION_ID_LENGTH, METADATA_INSPECTION_MAX_IDS
    authority, actor = connection.authority, connection.actor
    ids = params.get('session_ids')
    if (set(params) - {'session_ids', 'profile'}
            or (params.get('profile') is not None and not isinstance(params['profile'], str))
            or type(ids) is not list or not 1 <= len(ids) <= METADATA_INSPECTION_MAX_IDS
            or any(type(sid) is not str or not 1 <= len(sid) <= METADATA_INSPECTION_ID_LENGTH
                   or sid.strip() != sid for sid in ids)
            or len(set(ids)) != len(ids)):
        raise AuthorityRefusal('invalid_params')
    require_serving(authority)
    if actor.profile_id != authority.profile_id or ref.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if 'session:read' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    targets = tuple((sid, authority.sessions.get(sid)) for sid in ids)
    live_identities = tuple(_inspection_live_identity(live) for _, live in targets)
    epoch, store = authority.epoch, authority.persistence
    result = await asyncio.to_thread(_inspect_metadata_batch, authority, actor, store, targets, epoch)
    require_serving(authority)
    if (authority.epoch != epoch or authority.persistence is not store
            or any(authority.sessions.get(sid) is not live
                   or _inspection_live_identity(live) != identity
                   for (sid, live), identity in zip(targets, live_identities))):
        raise AuthorityRefusal('stale_generation')
    return result


def _inspection_live_identity(live):
    """Capture only in-memory routing state; never read storage under the event lock."""
    if live is None:
        return None
    with live.event_stream.lock:
        return live.route, live.source.to_dict() if live.source is not None else None


def _inspect_metadata_batch(authority, actor, store, targets, epoch):
    from persistence_assembly import committed_identity_read
    projections = []
    witness = None
    # No in-memory lock is held across these reads (persistence.core.io_guard): a live target's
    # event stream lock covers only its route comparison (_inspection_receipt), one at a time.
    with committed_identity_read(store):
        with store.messages.read_snapshot() as consistent:
            if store.runtime.current_epoch() != epoch:
                raise AuthorityRefusal('stale_epoch')
            for sid, live in targets:
                try:
                    proof = _inspection_projection(authority, actor, store, sid, live, epoch, metadata_only=True)
                except AuthorityRefusal as exc:
                    if exc.reason not in {'not_found', 'permission_denied', 'stale_generation'}:
                        raise  # in particular storage_unavailable invalidates every slot
                    proof = None
                if proof is not None:
                    witness = sid
                projections.append(proof)
            # Only an authorized subject can be the witness. An all-null batch certifies nothing.
            if witness is not None and store.sessions.metadata(witness) is None:
                raise AuthorityRefusal('storage_unavailable')
            if not consistent():
                raise AuthorityRefusal('storage_unavailable')
        # A new authority may acquire the store during a pinned snapshot of its predecessor.
        if store.runtime.current_epoch() != epoch:
            raise AuthorityRefusal('stale_epoch')
    return {'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
            'authority_epoch': epoch, 'projections': projections}


def _inspect_local(authority, actor, ref, live, epoch, metadata_only=False):
    from gateway.session_persistence import authority_persistence
    from persistence_assembly import committed_identity_read
    store = authority_persistence(authority)
    # Both verbs report authority_epoch, so both keep the projection and its final epoch read on
    # one physical store. No in-memory lock is held across these reads (persistence.core.io_guard).
    with committed_identity_read(store):
        with store.messages.read_snapshot() as consistent:
            if store.runtime.current_epoch() != epoch:
                raise AuthorityRefusal('stale_epoch')
            projection = _inspection_projection(authority, actor, store, ref.session_id, live, epoch,
                                                metadata_only=metadata_only)
            # The pin vouches for transactional consistency, not that the database path still
            # names its inode. Fence the entire projection after its last read too.
            store.sessions.metadata(ref.session_id)
            if not consistent():
                raise AuthorityRefusal('storage_unavailable')
        # As in the batch read, a pinned snapshot can hide a durable authority takeover.
        if store.runtime.current_epoch() != epoch:
            raise AuthorityRefusal('stale_epoch')
    return projection


def _inspection_projection(authority, actor, store, sid, live, epoch, *, metadata_only):
    # Both verbs authorize the receipt's principal before reading any row data, so a same-profile
    # session:read actor who is neither owner nor operator cannot tell an existing foreign row
    # from a missing one (no receipt is not_found, as in the metadata verb).
    if metadata_only:
        resolved = _inspection_receipt(authority, actor, store, sid, live, metadata_only=True)
    else:
        resolved = None
        _authorize_inspection_principal(actor, store, sid)
    root = store.sessions.metadata(sid)
    if root is None:
        raise AuthorityRefusal('not_found')
    receipt, target = resolved or _inspection_receipt(authority, actor, store, sid, live)
    identity = {'session_id': sid, 'profile_id': authority.profile_id,
                'instance_id': authority.instance_id, 'authority_epoch': epoch,
                'revision': root.runtime_revision, 'execution_generation': root.runtime_generation,
                'resolved_id': target.session_id, 'lineage': receipt['lineage']}
    if metadata_only:
        if identity['lineage'][0] != sid:
            raise AuthorityRefusal('storage_unavailable')
        visibility = store.sessions.visibility_flags(target.session_id)
        if visibility is None:
            raise AuthorityRefusal('not_found')
        archived, hidden = visibility
        return {**identity, 'archived': archived, 'hidden': hidden}
    # Controls follow the validated compression projection, not the receipt's stale tip.
    control = control_snapshot_for_target(store, target.session_id)
    visibility = store.sessions.list_row(target.session_id)
    if visibility is None:
        raise AuthorityRefusal('not_found')
    return {**identity, 'source': target.source, 'archived': visibility.archived, 'hidden': visibility.hidden,
            'ended_at': target.ended_at, 'in_memory': live is not None, 'control': control}


def _authorize_inspection_principal(actor, store, sid):
    """Refuse unless *actor* owns *sid*'s stored receipt or holds ``session:operator``, reading only
    the policy-free receipt identity (``bindings.receipt_identity``) and no session row."""
    from gateway.owner_identity import same_owner
    try:
        principal = store.bindings.receipt_identity(sid)['principal_id']
    except AuthorityRefusal:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    if not isinstance(principal, str) or not principal:
        raise AuthorityRefusal('storage_unavailable')
    if not same_owner(principal, actor.subject) and 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')


def _inspection_receipt(authority, actor, store, sid, live, *, metadata_only=False):
    from gateway.owner_identity import same_owner
    from gateway.session_local_recovery import metadata_receipt, restorable_receipt
    try:
        if metadata_only:
            receipt, entry = metadata_receipt(authority, sid, actor, store=store)
        else:
            receipt, entry = restorable_receipt(authority, sid)
            if not same_owner(receipt['principal_id'], actor.subject) and 'session:operator' not in actor.capabilities:
                raise AuthorityRefusal('permission_denied')
        if live is not None:
            # In memory only, against the receipt read above: the event stream lock never covers
            # storage I/O (persistence.core.io_guard; the loop takes it for every streamed token).
            with live.event_stream.lock:
                stale = (live.source is None or live.route != receipt['route']
                         or live.source.to_dict() != entry.origin.to_dict())
            if stale:
                raise AuthorityRefusal('stale_generation')
        target = store.sessions.metadata(entry.session_id)
        if target is None:
            raise AuthorityRefusal('not_found')
        return receipt, target
    except AuthorityRefusal:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise AuthorityRefusal('storage_unavailable') from exc


async def subagent_control(connection, ref, params, *, steer):
    """Desktop's per-child Steer / Stop: only a child of THIS session's live agent (the
    ``subagent.list`` rule). The sidecar handler never held an authority session."""
    fields = {'session_id', 'profile', 'subagent_id'} | ({'text'} if steer else set())
    if (set(params) - fields or not ref.session_id or any(not isinstance(params.get(k), str) or not params[k]
                                                           for k in fields - {'profile'})):
        raise AuthorityRefusal('invalid_params')
    if ref.session_id not in connection.authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:control')
    live, sub = connection.authority.sessions[ref.session_id], params['subagent_id']
    target = physical_target(connection.authority, ref)  # reads storage: before the event lock
    with live.event_stream.lock:
        _require_current_route(connection.authority, ref, target=target)
        child = next((r['agent'] for r in _owner_objects(connection.authority, ref)[1] if r.get('subagent_id') == sub), None)
    if not steer:
        from agent.interrupt_compat import request_hard_interrupt
        return {'found': child is not None and bool(request_hard_interrupt(child, f'Interrupted via Desktop ({sub})')),
                'subagent_id': sub}
    from agent.subagents import registry
    with registry._active_subagents_lock:  # linearized with the child's final steer drain
        record = registry._active_subagents.get(sub)
        queued = bool(child is not None and record and record.get('agent') is child and record.get('accepting_steer')
                      and child.steer(params['text']))
    return {'status': 'queued' if queued else 'rejected', 'subagent_id': sub, 'text': params['text']}


async def show_tools(connection, ref, params):
    """``/tools``: the session's catalog as main's CLI listed it (``get_tool_definitions`` with the
    session's toolsets, pre tool_search assembly), resolved in the owner, where the MCP and plugin
    tools live. Rows carry the first description sentence, grouped by toolset."""
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    from gateway.session_authorities import owner_scope
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    agent = authority.agent(ref)

    def build():
        from tools import schemas as tool_schemas
        from agent.skill_utils import parse_config_string_list
        from tools.toolsets import session_disabled_toolsets
        with owner_scope(authority):
            if agent is not None:
                enabled, disabled = getattr(agent, 'enabled_toolsets', None), getattr(agent, 'disabled_toolsets', None)
            else:
                config = policy.config(authority, secrets=False) if policy is not None else {}
                enabled = list(policy.current_toolsets(config)) if policy is not None else None
                disabled = session_disabled_toolsets(parse_config_string_list(
                    (config.get('agent') or {}).get('disabled_toolsets')) or None,
                    policy.platform if policy is not None else 'cli',
                    oneshot=policy is not None and policy.source == 'oneshot')
            tools = tool_schemas.get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled,
                                                     quiet_mode=True, skip_tool_search_assembly=True)
            sections = {}
            for tool in sorted(tools or [], key=lambda item: item['function']['name']):
                name = tool['function']['name']
                desc = str(tool['function'].get('description', '') or '').split('\n')[0]
                if '. ' in desc:
                    desc = desc[:desc.index('. ') + 1]
                sections.setdefault(tool_schemas.get_toolset_for_tool(name) or 'unknown', []).append(
                    {'name': name, 'description': desc})
        return {'sections': [{'name': n, 'tools': rows} for n, rows in sorted(sections.items())],
                'total': len(tools or [])}
    return await asyncio.to_thread(build)


async def reload_skills(connection, ref, params):
    """``/reload skills`` (and the CLI's ``/skills install``): rescan the skill dirs in the owner,
    whose skill-command map serves this session's skill and bundle invocations. The CLI renders
    main's lines from ``result`` and queues main's next-turn note itself."""
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:control')
    from gateway.session_authorities import owner_scope
    from gateway.session_policy import policy_for_source, policy_scope
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)

    def rescan():
        from agent.skill_commands import reload_skills as rescan_skills
        with owner_scope(authority), policy_scope(policy, authority=authority):
            return rescan_skills()
    result = await asyncio.to_thread(rescan)
    added, removed = result.get('added') or [], result.get('removed') or []
    lines = ['Reloading skills...'] + ([] if added or removed else ['No new skills detected.'])
    for label, items in (('Added skills:', added), ('Removed skills:', removed)):
        if items:
            lines.append(label)
            lines.extend(f"  - {item.get('name', '')}" for item in items)
    lines.append(f"{int(result.get('total') or 0)} skill(s) available")
    return {'output': '\n'.join(lines), 'result': result}


async def attach_file(connection, ref, params):
    """Desktop's non-image attachment: stage the file for this session (its frozen launch cwd and
    the owner profile's ``attachments/``) and hand back the ``@file:`` ref its next submit carries.
    The sidecar handler looked the session up in its own table, which never holds an authority
    session, so every file drop failed with ``session not found``.

    A browser pick arrives as ``staged_upload`` (the Webapp upload route's receipt,
    ``hermes_cli/staged_uploads.py``): it is copied out of the profile it was uploaded to, which must
    be one this connection may reach."""
    staged_upload = params.get('staged_upload')
    if (set(params) - {'session_id', 'profile', 'path', 'data_url', 'name', 'staged_upload'} or not ref.session_id
            or any(not isinstance(value, str) for key, value in params.items() if key != 'staged_upload')
            or (staged_upload is not None and not isinstance(staged_upload, dict))):
        raise AuthorityRefusal('invalid_params')
    if ref.session_id not in connection.subscriptions:
        raise AuthorityRefusal('permission_denied', **SUBSCRIPTION_REQUIRED)
    authorize(connection, ref, params, 'session:submit')
    if staged_upload is not None and not _reachable_upload_home(connection, staged_upload.get('profile_home')):
        raise AuthorityRefusal('permission_denied')
    from gateway.session_policy import policy_for_source
    authority = connection.authority
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    if policy is None:
        raise AuthorityRefusal('permission_denied')
    # The staging helpers are bound onto the sidecar module's globals (method_ctx.bind_module).
    from tui_gateway import server
    session = {'cwd': policy.cwd, 'profile_home': authority.profile_id}

    def stage():
        if staged_upload is not None:
            # Only the receipt is read: a supplied path/data_url never stands in for a missing upload.
            return server._stage_browser_file_attachment(session, staged_upload, params.get('name', ''))
        return server._stage_session_file_attachment(
            session, raw_path=params.get('path', ''), data_url=params.get('data_url', ''),
            name=params.get('name', ''))
    try:
        stored, uploaded = await asyncio.to_thread(stage)
    except (ValueError, OverflowError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    except OSError as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    ref_path = server._attachment_ref_path(session, stored)
    return {'attached': True, 'name': stored.name, 'path': str(stored), 'ref_path': ref_path,
            'ref_text': f'@file:{server._format_ref_value(ref_path)}', 'uploaded': uploaded}


def _reachable_upload_home(connection, raw_home) -> bool:
    """A staged upload's source profile: this authority's own home or, for a host-scoped grant, a
    sibling this process serves (an owner-routed tile can receive a foreground browser pick). Never
    any other profile on disk, whatever its descriptor names."""
    from pathlib import Path
    if not isinstance(raw_home, str) or not raw_home:
        return False
    homes = {connection.authority.profile_id}
    if connection.host_scoped:
        registry = getattr(getattr(connection.authority, 'runner', None), 'session_authorities', None)
        homes |= {sibling.profile_id for sibling in (registry or ())}
    try:
        target = Path(raw_home).resolve()
        return any(Path(home).resolve() == target for home in homes)
    except (OSError, ValueError):
        return False


async def approvals(connection, ref, params, *, ack=False):
    """The Desktop's approval replay (``approval.pending``) and card ack (``approval.received``)
    over the owner's generation-bound prompt projection. Left to the legacy sidecar they answered
    ``session not found`` for every authority session, which the renderer reads as a reaped
    runtime and answers with a mid-turn re-resume."""
    fields = {'session_id', 'profile'} | ({'request_id'} if ack else set())
    if (set(params) - fields or not isinstance(ref.session_id, str) or not ref.session_id
            or (ack and (not isinstance(params.get('request_id'), str) or not params['request_id']))):
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    live = authority.sessions[ref.session_id]
    with live.event_stream.lock:
        pending = [(route, prompt) for route, prompt in live.controls.pending.values() if prompt['kind'] == 'approval']
    if ack:
        from approval.gate import ack_gateway_approval
        route = next((route for route, prompt in pending if prompt['prompt_id'] == params['request_id']), None)
        return {'acknowledged': route is not None and ack_gateway_approval(route, params['request_id'])}
    return {'approvals': [{'request_id': prompt['prompt_id'], 'command': prompt['command'],
                           'description': prompt['description'], 'choices': list(prompt['choices']),
                           'allow_permanent': 'always' in prompt['choices']} for _, prompt in pending]}


async def read(connection, ref, params, *, kind):
    fields = {'session_id', 'profile'} | ({'subagent_id'} if kind == 'tail' else set())
    if (set(params) - fields or not isinstance(ref.session_id, str) or not ref.session_id
            or (kind == 'tail' and (not isinstance(params.get('subagent_id'), str)
                                   or not params['subagent_id']))):
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    # Cold adoption belongs to session.resume, never an ancillary poll.
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    # In a worker thread (it inherits the dispatch's owner scope): the projection takes the session's
    # event lock, which every streamed token takes too, reads state.db (compression lineage, local
    # receipt, control meta) and the process registry under its lock. Clients poll these every 1-5 s per
    # open session, so on the loop they were a large share of loop time with many sessions running.
    live = authority.sessions[ref.session_id]

    def project():
        if kind == 'control':  # persisted state only: no live object to read under the event lock
            return locked_projection(authority, live, ref, partial(_project, authority, ref, params, kind), lock=False)

        def run():
            # The receipt and lineage reads touch state.db, so they run BEFORE the event lock (no storage
            # I/O under it: persistence.core.io_guard): ``approval.pending`` takes that lock on the loop.
            target = physical_target(authority, ref)
            lineage = _process_lineage(authority, ref, live) if kind == 'processes' else frozenset()
            stored = _compression_lineage(getattr(authority, 'persistence', None), target) if kind == 'subagents' else None
            return locked_projection(authority, live, ref, partial(_project, authority, ref, params, kind, lineage, stored, target))

        return _while_live(authority, live, ref, run)
    return await asyncio.to_thread(project)


def _while_live(authority, live, ref, fn):
    """Run *fn()*; a ``KeyError`` after delete/prune popped *live* from ``authority.sessions`` is
    ``not_found``, not a dispatch crash."""
    try:
        return fn()
    except KeyError:
        if authority.sessions.get(ref.session_id) is not live:
            raise AuthorityRefusal('not_found') from None
        raise


def locked_projection(authority, live, ref, project, *, lock=True):
    """``project()`` under the session's event lock (``lock=False``: without it), off the loop
    (``session.transcript`` reads a ``subagent_id``'s roster here)."""
    from contextlib import nullcontext
    with live.event_stream.lock if lock else nullcontext():
        return _while_live(authority, live, ref, project)


def _project(authority, ref, params, kind, lineage=frozenset(), stored=None, target=None):
    if kind == 'control':
        # Persisted per session id, never the route's live objects: readable after a messaging
        # route moved on to another conversation.
        return {'control': control_snapshot(authority, ref)}
    _require_current_route(authority, ref, target=target)
    agent, records = _owner_objects(authority, ref, include_fallback_evicted=kind == 'subagents', stored=stored)
    if kind == 'subagents':
        return {'subagents': [subagent_row(record) for record in records], 'delegations': []}
    if kind == 'tail':
        return subagent_tail(records, params['subagent_id'])
    return {'processes': process_snapshot(authority, ref, agent, records, lineage)}


async def _owned_targets(connection, ref, params, *, select):
    """``(registry, ids)``: the session's own processes (what ``process.list`` shows) that
    ``select(process)`` keeps; ``(None, [])`` when no process was ever registered here. Off the loop
    like ``read``, with the state.db lineage walk outside the session's event lock."""
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:control')

    live = authority.sessions[ref.session_id]

    def targets(lineage, target):
        _require_current_route(authority, ref, target=target)
        agent, records = _owner_objects(authority, ref)
        module = sys.modules.get('terminal_backends.process_registry')
        if module is None:
            return None, []
        registry = module.process_registry
        keys, owners = _ownership(authority, ref, agent, records, lineage)
        with registry._lock:
            return registry, [p.id for p in _owned_locked(registry, keys, owners) if select(p)]

    def lookup():
        return _while_live(
            authority, live, ref,
            lambda: locked_projection(authority, live, ref, partial(
                targets, _process_lineage(authority, ref, live), physical_target(authority, ref))))
    return await asyncio.to_thread(lookup)


async def kill_process(connection, ref, params):
    """Desktop's per-process Stop: one process THIS session owns (the ``process.list`` rule); any
    other id, another chat's included, is ``process_not_found``. The legacy sidecar handler looked the
    session up in its own table, which never holds an authority session."""
    if (set(params) - {'session_id', 'process_id', 'profile'} or not ref.session_id
            or not isinstance(params.get('process_id'), str) or not params['process_id']):
        raise AuthorityRefusal('invalid_params')
    registry, ids = await _owned_targets(connection, ref, params, select=lambda p: p.id == params['process_id'])
    if not ids:
        # Never ``not_found``: Desktop reads that reason as "this chat is gone" (dokterdok N64).
        raise AuthorityRefusal('process_not_found')
    return await asyncio.to_thread(registry.kill_process, ids[0])


async def reload_mcp(connection, ref, params):
    """Desktop's MCP add / toggle / repair: bring THIS profile's live MCP servers in step with its
    config (the owner's housekeeping reconcile, run now) and refresh this profile's cached agents.
    Never the sidecar's teardown of every server, which cut every chat's in-flight MCP calls. The calling
    session's MCP servers then change as a new policy generation when it is idle (``session``: applied,
    unchanged or busy); other sessions take theirs when next attached. A configured server that did not
    connect is named: a refusal when nothing took effect (no server registered or removed, no session
    generation), else ``unavailable`` beside the success. A call naming ``rev``, the revision the session
    already holds, is that same nothing-left-to-load, answered as success with ``loaded_rev``."""
    if set(params) - {'session_id', 'confirm', 'rev', 'profile'}:
        raise AuthorityRefusal('invalid_params')
    if 'session:control' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if params.get('confirm') is not True:
        return {'status': 'confirm_required', 'message': 'Reloading MCP refreshes every chat of this profile.'}
    from tools.mcp.auth import suppress_interactive_oauth
    from tools.mcp import manager as discovery

    def reconcile():
        with suppress_interactive_oauth():
            # A ``rev`` call is the TUI config watcher, which re-polls a refusal on its own timer:
            # only a user's reload skips the connect backoff, or the watcher would bypass it.
            if 'rev' not in params:
                discovery.retry_mcp_connections_now()
            reconciled = discovery.reconcile_mcp_servers_with_config()
            if 'rev' not in params:
                from tools.mcp.runtime import wake_disconnected_mcp_servers  # health: allow PLC0415 -- keep mcp lazy
                wake_disconnected_mcp_servers()
            return (reconciled, discovery.mcp_servers_not_connected(),
                    discovery.mcp_servers_ready())
    result, failed, ready = await asyncio.to_thread(reconcile)
    # ``added`` is what reconcile attempted: only those now registered (live or lazy) changed anything.
    result = {**result, 'added': [name for name in result.get('added', []) if name not in failed]}
    from gateway.session_authorities import served_profile_name
    runner = connection.authority.runner
    multiplex = bool(getattr(runner.config, 'multiplex_profiles', False))
    runner._mcp_reload_refresh_cached_agents(multiplex, served_profile_name(connection.authority.profile_id))
    session = await _commit_session_mcp(connection, ref, params)
    held_rev = await _held_mcp_rev(connection, ref) if params.get('rev') else ''
    # Refuse only a reload whose own work did not take effect: a call that names the revision the session
    # already holds has nothing left to load, and refusing it leaves a client that acknowledges on
    # ``reloaded`` retrying a parked server at poll rate with no way to close the handshake (#141769).
    if (failed and session != 'applied' and not (result.get('removed') or result['added'])
            and params.get('rev') != held_rev):
        raise AuthorityRefusal('mcp_servers_unavailable', field='mcp_servers',
                               detail=f'did not connect: {", ".join(failed)}')
    changed = ', '.join(f'{k}: {", ".join(v)}' for k, v in result.items() if v) or 'no server changes'
    note = {'applied': '; this chat\'s tools changed for its next turn',
            'busy': '; this chat is busy: its new tools apply once the turn finishes and reload runs again '
                    'or the chat is reopened'}.get(session or '', '')
    unavailable = f'; did not connect: {", ".join(failed)}' if failed else ''
    selected = {'session_servers': await asyncio.to_thread(_session_servers, connection.authority, ref.session_id,
                                                           ready)} if session else {}
    return {'status': 'reloaded', 'message': f'MCP servers reconciled ({changed}){note}{unavailable}',
            **({'loaded_rev': held_rev} if held_rev else {}),
            **({'session': session} if session else {}), **({'unavailable': failed} if failed else {}), **selected}


async def _held_mcp_rev(connection, ref):
    """The ``mcp_rev`` this session's committed policy already holds — the value ``config.get mtime`` shipped
    the client — or ``''`` when the call names no live local session. The policy is read on the loop (it
    walks ``authority.sessions`` and the adapter's maps, which only the loop mutates); only the config read
    and hash go to a worker thread."""
    sid = getattr(ref, 'session_id', None)
    live = connection.authority.sessions.get(sid) if sid else None
    if live is None or live.source is None:
        return ''
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(connection.authority.runner, live.source)
    return await asyncio.to_thread(_mcp_revision_in_scope, Path(connection.authority.profile_id), policy)


def _mcp_revision_in_scope(home, policy):
    from gateway.run import _profile_runtime_scope
    from gateway.session_config import mcp_revision
    from hermes_cli.config import load_config
    with _profile_runtime_scope(home):
        return mcp_revision(policy, load_config())


def _session_servers(authority, sid, ready):
    """The profile MCP servers the session's committed policy runs (its toolsets name them) that are *ready*
    (live or lazy): a server connected for the profile is not one a chat with ``no_mcp``, an explicit pick or
    a platform allowlist enabled, and one the policy names but that parked serves the chat nothing."""
    import json
    from gateway.session_policy import restore_policy
    from gateway.session_persistence import authority_persistence
    from tools.toolsets import enabled_mcp_server_names
    policy = restore_policy(authority_persistence(authority).bindings.receipt(sid).policy)
    return sorted(set(policy.toolsets) & enabled_mcp_server_names(json.loads(policy.config_json)) & set(ready))


async def _commit_session_mcp(connection, ref, params):
    """The calling local session's MCP servers as a gateway-committed generation (``commit_refresh``):
    never a running or queued turn's, never another session's."""
    from gateway.config import Platform
    authority, sid = connection.authority, getattr(ref, 'session_id', None)
    live = authority.sessions.get(sid) if sid else None
    if live is None or live.source is None or live.source.platform != Platform.LOCAL:
        return None
    authorize(connection, ref, params, 'session:control')
    from gateway.session_policy_refresh import commit_refresh
    try:
        return 'applied' if await commit_refresh(authority, ref, mcp_only=True) else 'unchanged'
    except AuthorityRefusal as exc:
        if exc.reason not in {'session_busy', 'unknown_execution', 'revision_conflict'}:
            raise
        return 'busy'


async def stop_processes(connection, ref, params):
    """Ink ``/stop``: kill the background processes this session owns (what ``process.list``
    shows), never the registry-wide ``kill_all`` the legacy sidecar ran, which on the shared owner
    reached every chat, Desktop window and served profile (dokterdok N2). An explicit stop, so a
    ``persist_on_release`` job of THIS session is still reached (#41225)."""
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    registry, targets = await _owned_targets(connection, ref, params,
                                       select=lambda p: not p.exited or p._scope_stop_pending)

    def kill():
        results = [registry.kill_process(pid, source='process.stop', consume_output=False) for pid in targets]
        return sum(r.get('status') in {'killed', 'already_exited'} and 'scope_stop_failed' not in r
                   for r in results)
    killed = await asyncio.to_thread(kill) if targets else 0
    return {'killed': killed, 'delegations': await asyncio.to_thread(_interrupt_delegations, connection.authority, ref)}


def _interrupt_delegations(authority, ref):
    """Main's ``/stop`` also interrupted the background (async) delegations; here only the ones this
    session dispatched (its route or its durable id), never another chat's."""
    module = sys.modules.get('agent.subagents.background')
    if module is None:
        return 0
    return module.interrupt_for_session(session_key=authority.sessions[ref.session_id].route,
                                        parent_session_id=physical_target(authority, ref), reason='/stop')


def _require_current_route(authority, ref, *, target=None):
    """The route still serves this conversation (a reused route must not lend its objects)."""
    live = authority.sessions[ref.session_id]
    target = physical_target(authority, ref) if target is None else target
    store = authority.runner.session_store
    with store._lock:
        entry = store._entries.get(live.route)
        if entry is None or entry.session_id != target:
            raise AuthorityRefusal('stale_generation')


def _owner_objects(authority, ref, *, include_fallback_evicted=False, stored=None):
    """``(agent, subagent records)`` of this in-process session. Process-local registries cannot
    describe (or stop) another interpreter's live objects: a managed worker is refused rather than
    answered with an empty success."""
    from gateway.session_managed_worker import managed_policy
    if managed_policy(authority, ref) is not None:
        raise AuthorityRefusal('unsupported_projection')
    agent = authority.agent(ref)
    session_id = (ref.session_id if stored is not None else physical_target(authority, ref)) if include_fallback_evicted else None
    route = authority.sessions[ref.session_id].route if include_fallback_evicted else None
    session_db = getattr(authority, 'persistence', None) if include_fallback_evicted else None
    return agent, subagent_records(
        agent, session_id=session_id, session_db=session_db, route=route, target_sids=stored,
        include_fallback_evicted=include_fallback_evicted)


def physical_target(authority, ref):
    from gateway.config import Platform
    source = authority.sessions[ref.session_id].source  # None: a history mount
    if source is not None and source.platform == Platform.LOCAL:
        from gateway.session_persistence import authority_persistence
        return authority_persistence(authority).bindings.receipt(ref.session_id).current_target
    return ref.session_id


def control_snapshot(authority, ref):
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    return control_snapshot_for_target(store, store.lineage.tip(physical_target(authority, ref)))


def control_snapshot_for_target(store, target):
    """The persisted controls of an already authorized physical segment; no manager loads."""
    from hermes_cli.goals import GoalState
    from hermes_cli.loops import LoopState
    from hermes_cli.heartbeat import HeartbeatState
    # These pure serializers don't bind/import the legacy server. In particular
    # do not reuse _snapshot_control: its manager loader can write on a read.
    from tui_gateway.methods_session_control import (
        _safe_goal_snapshot, _safe_loop_snapshot, _safe_heartbeat_snapshot,
        _snapshot_revision, _snapshot_updated_at,
    )
    states = []
    for kind, cls in [('goal', GoalState), ('loop', LoopState), ('heartbeat', HeartbeatState)]:
        raw = store.state_meta.get(kind + ':' + target)
        try:
            states.append(cls.from_json(raw) if raw else None)
        except (ValueError, TypeError, AttributeError) as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
    goal_state, loop_state, heartbeat_state = states
    goal = _safe_goal_snapshot(goal_state)
    # Project the persisted barrier, not GoalManager.is_waiting(), which clears
    # satisfied barriers and can query unrelated processes during a UI refresh.
    deferred = bool(goal and goal['status'] == 'active' and not goal.get('wait_barrier'))
    loop = _safe_loop_snapshot(loop_state, deferred_by_goal=bool(
        deferred and loop_state and loop_state.status == 'active'))
    heartbeat = _safe_heartbeat_snapshot(heartbeat_state)
    return {'goal': goal, 'loop': loop, 'heartbeat': heartbeat,
            'revision': _snapshot_revision(goal, loop, heartbeat),
            'updated_at': _snapshot_updated_at(*states)}


def _has_fallback_evicted_ancestor(agent, target_sids, expected_db, route, registry):
    if not target_sids:
        return False
    current = agent
    for _ in range(getattr(registry, '_MAX_ANCESTOR_HOPS', 8)):
        ref = getattr(current, '_delegate_parent_ref', None) if current is not None else None
        current = ref() if callable(ref) else None
        if current is None:
            return False
        marker = getattr(current, '_evicted_on_fallback', False)
        if not (marker is True or (isinstance(marker, str) and bool(marker))):
            continue
        if getattr(current, 'session_id', None) not in target_sids:
            continue
        if (expected_db is not None or getattr(current, '_session_db', None) is not None) and getattr(current, '_session_db', None) is not expected_db:
            continue
        if route is not None and marker != route:
            continue
        if route is None and isinstance(marker, str) and getattr(current, 'gateway_session_key', None) not in (None, marker):
            continue
        return True
    return False


def subagent_records(parent, session_id=None, *, session_db=None, route=None, include_fallback_evicted=True,
                     target_sids=None):
    registry = sys.modules.get('agent.subagents.registry')
    target_sid = (session_id or getattr(parent, 'session_id', None)) if include_fallback_evicted else None
    if registry is None or (parent is None and not target_sid):
        return []
    expected_db = session_db if session_db is not None else getattr(parent, '_session_db', None)
    effective_route = route if route is not None else getattr(parent, 'gateway_session_key', None)
    # A rotating /compress moves the conversation to a new stored id; an evicted parent keeps its earlier one.
    # *target_sids*: that walk, read by a caller that holds the event lock (no storage I/O under it).
    target_sids = _compression_lineage(expected_db, target_sid) if target_sids is None else target_sids
    with registry._active_subagents_lock:
        records = list(registry._active_subagents.values())
        owned = {id(record): record for record in records
                 if (parent is not None and registry._is_descendant_of(record.get('agent'), parent))
                 or _has_fallback_evicted_ancestor(record.get('agent'), target_sids, expected_db, effective_route, registry)
                 or _owned_by_lineage(record, target_sids, expected_db)}
        return [dict(record) for record in records
                if id(record) in owned or _below_owned(record, owned.values(), expected_db, registry)]


def _below_owned(record, owned, expected_db, registry):
    """A worker of a child this roster already owns, in the same profile's store. After a parent
    rebuild or eviction the orchestrator is found by its durable owner id, but its worker's owner id names the
    orchestrator and its spawn ancestry runs through the old parent, so only the orchestrator links it."""
    from persistence_assembly import store_home_key

    expected = store_home_key(expected_db)
    if expected is None or store_home_key(getattr(record.get('agent'), '_session_db', None)) != expected:
        return False
    return any(registry._is_descendant_of(record.get('agent'), r.get('agent')) for r in owned)


def _owned_by_lineage(record, target_sids, expected_db):
    """The read-only roster follows the conversation, as ``delegate_task(action="list")`` does: a
    child whose durable owner id is in this session's compression lineage, written to the same
    profile's store. Without it every cached-agent rebuild (``/reasoning``, ``/model``, a
    policy refresh, idle eviction) hid still-running children from the dock while the status bar
    kept counting them. Control and tail stay pinned to the resident parent."""
    if not target_sids or record.get('owner_agent_session_id') not in target_sids:
        return False
    from persistence_assembly import store_home_key

    expected = store_home_key(expected_db)
    return expected is not None and store_home_key(getattr(record.get('agent'), '_session_db', None)) == expected


def _compression_lineage(db, session_id):
    """*session_id* plus the sessions it continues by compression, walked backward so a closed sibling under a compressed parent cannot divert the walk."""
    if not session_id:
        return frozenset()
    from persistence_assembly import Persistence
    ids, current = {session_id}, session_id
    if isinstance(db, Persistence):
        row = db.sessions.get(current)
        while row and db.lineage.is_compression_child(row) and row.parent_session_id not in ids and len(ids) < 200:
            current = row.parent_session_id
            ids.add(current)
            row = db.sessions.get(current)
        return frozenset(ids)
    is_child, get = getattr(db, '_is_compression_child_row', None), getattr(db, 'get_session', None)
    if callable(is_child) and callable(get):
        row = get(current)
        while row and is_child(row) and row['parent_session_id'] not in ids and len(ids) < 200:
            current = row['parent_session_id']
            ids.add(current)
            row = get(current)
        return frozenset(ids)
    lineage = getattr(db, 'get_compression_lineage', None)
    found = lineage(session_id) if callable(lineage) else None
    return frozenset(found if isinstance(found, (list, tuple)) else ()) | ids


def subagent_row(record):
    """One ``subagent.list`` row; ``child_session_id`` is the child's own stored session, the one
    ``session.transcript`` reads for its ``subagent_id``."""
    child = getattr(record.get('agent'), 'session_id', None)
    return {**{key: record.get(key) for key in _SUBAGENT_FIELDS},
            'child_session_id': child if isinstance(child, str) and child else None}


def subagent_tail(records, subagent_id):
    result = {'subagent_id': subagent_id, 'available': False, 'text': '', 'truncated': False}
    record = next((r for r in records if r.get('subagent_id') == subagent_id), None)
    path = getattr(record.get('agent'), '_live_transcript_path', None) if record else None
    if not path:
        return result
    try:
        with open(path, 'rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - _TAIL_BYTES))
            text = stream.read(_TAIL_BYTES).decode('utf-8', errors='ignore')
    except OSError:
        return result
    return {**result, 'available': True, 'text': text, 'truncated': size > _TAIL_BYTES}


def _process_lineage(authority, ref, live):
    """The session's compression lineage (``_compression_lineage``, as ``subagent.list`` reads it): a
    process names the stored id it was spawned under, so a rotating compression would otherwise hide every
    process started before it. Read without the event lock; a session popped meanwhile is not_found."""
    from gateway.session_persistence import authority_persistence
    try:
        target = physical_target(authority, ref)
    except KeyError:
        if authority.sessions.get(ref.session_id) is not live:
            raise AuthorityRefusal('not_found') from None
        raise
    return _compression_lineage(authority_persistence(authority), target)


def _ownership(authority, ref, agent, records, lineage):
    """``(routing keys, owners)`` a registry process must match to belong to this session: its
    routing key AND an owner among the session's compression *lineage*, its agent and its subagents."""
    keys, owners = {authority.sessions[ref.session_id].route, *lineage}, set(lineage)
    if agent is not None:
        owners.add(getattr(agent, 'session_id', None))
    owners.update(r.get('subagent_id') for r in records)
    owners.discard(None)
    owners.discard('')
    return keys, owners


def _owned_locked(registry, keys, owners):
    """Matching process objects; the caller holds ``registry._lock``. Read directly:
    ``list_sessions`` refreshes recovered processes and writes checkpoints."""
    return [p for p in (*registry._running.values(), *registry._finished.values())
            if p.session_key in keys and (p.owner_task_id or p.task_id) in owners]


def process_snapshot(authority, ref, agent, records, lineage):
    module = sys.modules.get('terminal_backends.process_registry')
    if module is None:
        return []
    registry = module.process_registry
    keys, owners = _ownership(authority, ref, agent, records, lineage)
    # Keep ownership and output together.
    with registry._lock:
        return [{'session_id': p.id, 'command': p.command[:200],
                 'status': 'exited' if p.exited else 'running', 'exit_code': p.exit_code,
                 # The classic CLI dock's elapsed / exit-age / verdict and its 32k tail view.
                 'started_epoch': p.started_at, 'exited_at': p.exited_at or None,
                 'completion_reason': p.completion_reason if p.exited else None,
                 'output_tail': p.output_buffer[-_PROCESS_TAIL_CHARS:]} for p in _owned_locked(registry, keys, owners)]
