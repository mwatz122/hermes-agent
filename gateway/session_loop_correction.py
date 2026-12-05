"""``session.loop_correction``: a correction queued for the next wake of the session's interval /loop.

The existing loop-tick lifecycle carries it. ``LoopManager.fire_fenced_tick`` binds a pending correction to
the claim of the tick it fires, in that tick's one compare-and-set write; the wake's admitted text never holds
it. When the drain executes that wake's turn, ``inject_wake_correction`` re-checks the fence against the
claimed admission row and, in a claimed write that marks it ``injected``, appends it to the turn's text right
before the turn starts, all under the admission order lock: no input commits between that check and the append,
so input is either seen by the check or queued behind a wake that already holds the correction. ``complete_tick`` then settles it ``consumed`` in the claimed write that completes the
tick. A wake that never got it (fence failed, loop paused, stopped, replaced or resumed, tick abandoned)
settles it ``withdrawn``; once marked ``injected`` a wake that does not complete settles it ``uncertain``, and
it is never handed to a turn twice. It is never a turn of its own, so it cannot fall back to an ordinary
queued prompt the way an undelivered ``prompt.steer_queued`` transfer does.

The fence is the caller's observation: this profile and session, the loop revision, and the session idle at
an execution generation with nothing queued. The loop watcher checks it before the wake fires
(``wake_correction_refusal``), and the drain again at execution: the wake's claim must be the very next
generation, with nothing queued behind it. Any turn or input since, a person's or not, withdraws it. The verb
is a delivery mechanism, not policy: it grants no permission and lifts no hold.
"""
import asyncio
from functools import partial
from pathlib import Path

from gateway.session_contract import SessionRef
from persistence.core.errors import AuthorityRefusal

_ACTIONS = frozenset({'queue', 'withdraw', 'status'})


def handlers(connection):
    return {'session.loop_correction': partial(loop_correction, connection)}


def _session_refusal(authority, ref, generation):
    """Why *ref* is not the idle session at *generation* with nothing queued, else None."""
    from gateway.session_viewer_automation import viewer_driven
    if viewer_driven(authority, ref.session_id):
        return 'viewer_driven'  # the classic CLI fires this loop's ticks itself: it cannot check the fence
    try:
        handle = authority._handle(ref)
    except AuthorityRefusal:
        return 'not_found'
    if handle.execution_state != 'idle':
        return 'session_unknown' if handle.execution_state == 'unknown' else 'session_busy'
    if handle.execution_generation != generation:
        return 'generation_mismatch'
    if any(row['status'] == 'queued' for row in authority._pending_rows(ref)):
        return 'input_pending'
    return None


def correction_pending(state) -> bool:
    """*state* (a loop row) holds a correction no wake has carried yet."""
    return (getattr(state, 'correction', None) or {}).get('state') == 'pending'


def wake_correction_refusal(runner, state):
    """The loop watcher's verdict on *state*'s pending correction, right before its wake fires: None delivers
    it, a reason withdraws it (``LoopManager.fire_fenced_tick``)."""
    correction = state.correction
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is None or authority.profile_id != correction.get('profile'):
        return 'profile_mismatch'
    ref = SessionRef(authority.profile_id, correction.get('session_id') or '')
    if ref.session_id not in authority.sessions:
        return 'not_found'
    return _session_refusal(authority, ref, correction.get('generation'))


def _execution_refusal(authority, ref, row, correction):
    """Why the admitted wake *row* is not the very next turn of the idle session *correction* was fenced on."""
    if authority.profile_id != correction.get('profile'):
        return 'profile_mismatch'
    if ref.session_id != correction.get('session_id'):
        return 'session_mismatch'
    generation = correction.get('generation')
    if type(generation) is not int or row.get('generation') != generation + 1:
        return 'generation_mismatch'  # another turn ran in between
    if any(other['status'] == 'queued' and other['admission_id'] != row['admission_id']
           for other in authority._pending_rows(ref)):
        return 'input_pending'
    return None


async def inject_wake_correction(authority, ref, row, event):
    """Hand the correction bound to the wake *event* runs (``LoopManager.fire_fenced_tick``) to that turn: called
    by the drain right before the turn starts, under the turn's own profile scope. The fence verdict comes from
    the claimed admission row; the ``injected`` mark is durable before the text reaches the model."""
    from gateway.run_loop_acceptance import loop_tick_id
    claim = loop_tick_id(event)
    if claim is None or not isinstance(event.text, str):
        return
    sids = dict.fromkeys(filter(None, ((event.metadata or {}).get('gateway_session_id'),
                                       authority.physical_target(ref))))

    def bound():
        from hermes_cli.loops import LoopManager
        for sid in sids:
            mgr = LoopManager(session_id=sid)
            correction = getattr(mgr.state, 'correction', None) or {}
            if correction.get('state') == 'delivering' and correction.get('claim') == claim and mgr.owns_tick(claim):
                return sid, correction
        return None

    found = await authority.runner._run_in_executor_with_context(bound)
    if found is None:
        return
    sid, correction = found
    from gateway.session_runtime_workers import admission_order
    from hermes_cli.loops import WAKE_CORRECTION_TEMPLATE
    # One point in the FIFO's commit order: input committing before it is seen by the check (and withdraws the
    # correction), input committing after it queues behind this wake, which already carries the correction.
    async with admission_order(authority):
        refusal = _execution_refusal(authority, ref, row, correction)

        def inject():
            from hermes_cli.loops import LoopManager
            return LoopManager(session_id=sid).inject_wake_correction(claim, refusal)

        text = await authority.runner._run_in_executor_with_context(inject)
        if text is not None:
            event.text += WAKE_CORRECTION_TEMPLATE.format(text=text)


def _result(state, receipt=None):
    out = {'loop_status': state.status if state is not None else None,
           'loop_revision': state.revision() if state is not None else None,
           'awaiting_response': bool(state is not None and state.awaiting_response)}
    if receipt:
        out.update({key: receipt.get(key) for key in ('intent_id', 'state', 'reason', 'tick')})
        out['reason'] = out['reason'] or None
    return out


def _queue_fields(params):
    intent, text = params.get('intent_id'), params.get('text')
    if (not isinstance(intent, str) or not intent or not isinstance(text, str) or not text.strip()
            or not isinstance(params.get('loop_revision'), str) or type(params.get('execution_generation')) is not int):
        raise AuthorityRefusal('invalid_params')
    return intent, text


async def loop_correction(connection, ref, params):
    from gateway.session_busy_controls import adopts_owner_agent, authorize
    action, intent = params.get('action'), params.get('intent_id')
    if action not in _ACTIONS or not isinstance(ref.session_id, str) or not ref.session_id or (
            action == 'withdraw' and (not isinstance(intent, str) or not intent)):
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:read' if action == 'status' else 'session:control')
    authority = connection.authority
    from gateway.session_ancillary import physical_target
    target, home = physical_target(authority, ref), Path(authority.profile_id)

    def run(call):
        from gateway.run import _profile_runtime_scope
        from hermes_cli.loops import LoopCorrectionRefusal, LoopManager
        with _profile_runtime_scope(home):
            mgr = LoopManager(session_id=target)
            try:
                return _result(mgr.state, call(mgr))
            except LoopCorrectionRefusal as exc:
                return exc.reason

    async def answer(call):
        out = await asyncio.to_thread(run, call)
        if isinstance(out, str):
            raise AuthorityRefusal(out)
        return out

    if action == 'status':
        return await answer(lambda mgr: mgr.correction_receipt(intent) if intent else None)
    if action == 'withdraw':
        return await answer(lambda mgr: mgr.withdraw_correction(intent))
    intent, text = _queue_fields(params)
    # An exact retry replays its receipt whatever the session did since (the first answer may have been lost).
    replay = await asyncio.to_thread(run, lambda mgr: mgr.correction_receipt(intent))
    if not isinstance(replay, str):
        return await answer(lambda mgr: mgr.queue_correction(
            intent_id=intent, text=text, loop_revision=params['loop_revision'], fence={}))
    if not adopts_owner_agent(authority, ref):
        raise AuthorityRefusal('unsupported_session')  # a cron job or managed worker: no owner wake to carry it
    if (reason := _session_refusal(authority, ref, params['execution_generation'])) is not None:
        raise AuthorityRefusal(reason)
    fence = {'profile': authority.profile_id, 'session_id': ref.session_id,
             'generation': params['execution_generation']}
    return await answer(lambda mgr: mgr.queue_correction(
        intent_id=intent, text=text, loop_revision=params['loop_revision'], fence=fence))
