"""``session.loop_correction``: a correction for an idle session's next /loop wake reaches the model inside that
wake's own admitted turn, fenced to the session's idle generation; any input since withdraws it, also input that
lands after the watcher's fence check and before the wake runs.

Regression for agent-home #1041: the only way to correct an idle loop owner was an ordinary prompt (a separate
turn), and ``prompt.steer_queued`` can hand undrained text back to the FIFO as one. Real GatewayRunner,
DiscordAdapter, SessionAuthority and drain over SQLite, real LoopManager; the turn body is a stand-in.
"""
import json
import os
from types import SimpleNamespace

import pytest

from tests.waiting import async_wait_until

CAPABILITIES = frozenset({'session:read', 'session:control'})
CORRECTION = 'check the staging deploy, not production'


async def _owner(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    adapter.gateway_runner = runner

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    runner.adapters = {Platform.DISCORD: adapter}
    # A root profile is keyed by its home: the verb runs the loop store under that home's scope.
    authority = await initialize_session_authority(runner, profile_id=os.environ['HERMES_HOME'], instance_id='owner')
    runner._wire_adapter_handlers(adapter)
    executed = []

    async def turn(event, source, quick_key, run_generation):
        executed.append(event.text)
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    return SimpleNamespace(runner=runner, adapter=adapter, authority=authority, source=source, executed=executed,
                           key=runner.session_store._generate_session_key(source))


def _settled(owner):
    """No turn running and the authority's own handle idle (its settlement committed)."""
    from gateway.session_contract import SessionRef
    sid = owner.runner.session_store.peek_session_id(owner.key)
    return (not owner.runner._is_session_running(owner.key)
            and owner.authority._handle(SessionRef(owner.authority.profile_id, sid)).execution_state == 'idle')


async def _say(owner, text):
    from gateway.platforms.event import MessageEvent
    await owner.adapter.handle_message(MessageEvent(text=text, source=owner.source, message_id=text))
    await async_wait_until(lambda: text in owner.executed and _settled(owner), what=f'the turn {text!r} to settle')


def _rpc(owner, sid, **params):
    from gateway.session_contract import SessionRef
    from gateway.session_loop_correction import loop_correction
    connection = SimpleNamespace(authority=owner.authority, actor=SimpleNamespace(
        profile_id=owner.authority.profile_id, capabilities=CAPABILITIES, subject='nudge'))
    return loop_correction(connection, SessionRef(owner.authority.profile_id, sid), {'session_id': sid, **params})


async def _idle_loop(owner):
    """The session after one human turn, with an interval loop set and due; ``(sid, generation, revision)``."""
    from gateway.session_contract import SessionRef
    from hermes_cli.loops import LoopManager, dispatch_loop_command
    await _say(owner, 'hello')
    sid = owner.runner.session_store.peek_session_id(owner.key)
    dispatch_loop_command(LoopManager(sid), '1m check CI',
                          route={'platform': 'discord', 'chat_id': '42', 'chat_type': 'dm', 'user_id': '42'})
    generation = owner.authority._handle(SessionRef(owner.authority.profile_id, sid)).execution_generation
    status = await _rpc(owner, sid, action='status')
    assert (status['loop_status'], status['awaiting_response']) == ('active', False)
    return sid, generation, status['loop_revision']


async def _fire(owner, sid):
    from hermes_cli.loops import LoopManager
    await owner.runner._loop_wakeup_fire_one(sid, LoopManager(sid).state, 1e12, set())
    await async_wait_until(lambda: any(text.startswith('[/loop wakeup') for text in owner.executed)
                           and _settled(owner), what='the wake turn to run')
    return next(text for text in owner.executed if text.startswith('[/loop wakeup'))


@pytest.mark.asyncio
async def test_a_queued_correction_runs_inside_the_next_wake_never_as_its_own_turn(monkeypatch):
    from hermes_cli.loops import LoopManager
    owner = await _owner(monkeypatch)
    sid, generation, revision = await _idle_loop(owner)
    queued = await _rpc(owner, sid, action='queue', intent_id='nudge-1', text=CORRECTION,
                        loop_revision=revision, execution_generation=generation)
    assert queued['state'] == 'pending'

    wake = await _fire(owner, sid)
    assert CORRECTION in wake and wake.startswith('[/loop wakeup #1')
    assert owner.executed == ['hello', wake], 'the correction ran as a turn of its own'
    # The gateway's own post-turn hook completes the tick, and with it the correction it carried.
    await async_wait_until(lambda: LoopManager(sid).state.correction['state'] == 'consumed',
                           what='the wake completion to settle the correction')
    receipt = await _rpc(owner, sid, action='status', intent_id='nudge-1')
    assert (receipt['state'], receipt['reason'], receipt['tick']) == ('consumed', 'wake_completed', 1)
    assert not receipt['awaiting_response']
    # The first answer was lost: a retry with the same intent replays the outcome, even off its fence.
    retry = await _rpc(owner, sid, action='queue', intent_id='nudge-1', text=CORRECTION,
                       loop_revision=revision, execution_generation=generation)
    assert retry['state'] == 'consumed'


@pytest.mark.asyncio
async def test_input_after_the_correction_was_queued_withdraws_it_from_the_wake(monkeypatch):
    owner = await _owner(monkeypatch)
    sid, generation, revision = await _idle_loop(owner)
    await _rpc(owner, sid, action='queue', intent_id='nudge-2', text=CORRECTION,
               loop_revision=revision, execution_generation=generation)
    await _say(owner, 'actually, leave it alone')  # a person spoke since the caller's observation

    wake = await _fire(owner, sid)
    assert CORRECTION not in wake
    receipt = await _rpc(owner, sid, action='status', intent_id='nudge-2')
    assert (receipt['state'], receipt['reason']) == ('withdrawn', 'generation_mismatch')


@pytest.mark.asyncio
async def test_queue_refuses_a_stale_or_unsafe_fence_without_writing(monkeypatch):
    from gateway import session_busy_controls
    from persistence.core.errors import AuthorityRefusal
    owner = await _owner(monkeypatch)
    sid, generation, revision = await _idle_loop(owner)

    async def refusal(**params):
        with pytest.raises(AuthorityRefusal) as caught:
            await _rpc(owner, sid, action='queue', intent_id='nudge-3', text=CORRECTION, **params)
        return caught.value.reason

    assert await refusal(loop_revision=revision, execution_generation=generation - 1) == 'generation_mismatch'
    assert await refusal(loop_revision='0.0:0', execution_generation=generation) == 'loop_revision_mismatch'
    owner.authority.viewer_automation = {sid: SimpleNamespace(subscriptions={sid: True})}
    assert await refusal(loop_revision=revision, execution_generation=generation) == 'viewer_driven'
    owner.authority.viewer_automation = {}
    monkeypatch.setattr(session_busy_controls, 'adopts_owner_agent', lambda authority, ref: False)
    assert await refusal(loop_revision=revision, execution_generation=generation) == 'unsupported_session'
    with pytest.raises(AuthorityRefusal, match='not_found'):
        await _rpc(owner, sid, action='status', intent_id='nudge-3')


@pytest.mark.asyncio
async def test_input_between_the_fence_check_and_the_wake_admission_keeps_the_correction_out_of_the_turn(monkeypatch):
    """The watcher's fence held when it fired the tick (the correction is bound); a person's message is admitted and
    runs before the wake is: the drain's own fence check at execution keeps the stale correction out."""
    import asyncio
    from gateway import session_automation
    from hermes_cli.loops import LoopManager
    owner = await _owner(monkeypatch)
    sid, generation, revision = await _idle_loop(owner)
    await _rpc(owner, sid, action='queue', intent_id='nudge-race', text=CORRECTION,
               loop_revision=revision, execution_generation=generation)
    real, fenced, spoke = session_automation.admit_route_wake, asyncio.Event(), asyncio.Event()

    async def admit(*args, **kwargs):
        fenced.set()
        await spoke.wait()  # the wake's admission waits until the person's message ran
        return await real(*args, **kwargs)
    monkeypatch.setattr(session_automation, 'admit_route_wake', admit)

    async def person():
        await fenced.wait()
        assert LoopManager(sid).state.correction['state'] == 'delivering'  # past the watcher's fence
        await _say(owner, 'stop, leave it alone')
        spoke.set()
    talking = asyncio.create_task(person())
    wake = await _fire(owner, sid)
    await talking
    assert owner.executed[-2:] == ['stop, leave it alone', wake] and CORRECTION not in wake
    receipt = await _rpc(owner, sid, action='status', intent_id='nudge-race')
    assert (receipt['state'], receipt['reason']) == ('withdrawn', 'generation_mismatch')


async def _cycle(owner, sid, generation, revision, intents):
    """Queue then withdraw each intent, each fenced to the revision the previous answer reported; the queue
    requests as sent, for a delayed retry to replay them."""
    sent = {}
    for intent in intents:
        sent[intent] = {'intent_id': intent, 'text': f'{CORRECTION} ({intent})', 'loop_revision': revision,
                        'execution_generation': generation}
        queued = await _rpc(owner, sid, action='queue', **sent[intent])
        assert queued['state'] == 'pending' and queued['loop_revision'] != revision
        withdrawn = await _rpc(owner, sid, action='withdraw', intent_id=intent)
        assert withdrawn['state'] == 'withdrawn'
        revision = withdrawn['loop_revision']
    return sent


@pytest.mark.asyncio
async def test_a_delayed_retry_of_a_withdrawn_intent_never_rearms_after_later_ones(monkeypatch):
    owner = await _owner(monkeypatch)
    sid, generation, revision = await _idle_loop(owner)
    sent = await _cycle(owner, sid, generation, revision, ('nudge-a', 'nudge-b'))
    retry = await _rpc(owner, sid, action='queue', **sent['nudge-a'])  # A's first request, delivered again late
    assert (retry['intent_id'], retry['state'], retry['reason']) == ('nudge-a', 'withdrawn', 'caller_withdrew')
    wake = await _fire(owner, sid)
    assert CORRECTION not in wake


@pytest.mark.asyncio
async def test_a_retry_of_an_intent_forgotten_past_the_receipt_bound_is_refused_never_queued(monkeypatch):
    from hermes_cli.loops import CORRECTION_TOMBSTONES
    from persistence.core.errors import AuthorityRefusal
    owner = await _owner(monkeypatch)
    sid, generation, revision = await _idle_loop(owner)
    intents = [f'nudge-{n}' for n in range(CORRECTION_TOMBSTONES + 3)]  # 35: the two oldest are forgotten
    sent = await _cycle(owner, sid, generation, revision, intents)

    with pytest.raises(AuthorityRefusal, match='not_found'):
        await _rpc(owner, sid, action='status', intent_id='nudge-0')  # unknown now, never a made-up outcome
    for request in (sent['nudge-0'], {**sent['nudge-0'], 'text': 'some other correction'}):
        with pytest.raises(AuthorityRefusal, match='loop_revision_mismatch'):
            await _rpc(owner, sid, action='queue', **request)
    retained = await _rpc(owner, sid, action='queue', **sent['nudge-2'])  # the oldest one still remembered
    assert (retained['intent_id'], retained['state'], retained['reason']) == ('nudge-2', 'withdrawn', 'caller_withdrew')
    with pytest.raises(AuthorityRefusal, match='intent_conflict'):
        await _rpc(owner, sid, action='queue', **{**sent['nudge-2'], 'text': 'some other correction'})
    wake = await _fire(owner, sid)
    assert CORRECTION not in wake


def _bound_wake(sid, fence_generation=3):
    """A routed interval loop whose next wake is bound to a correction fenced at *fence_generation*;
    ``(claim, the wake's event)`` as the drain restores it from the admission row."""
    from hermes_cli.loops import LoopManager, dispatch_loop_command
    dispatch_loop_command(LoopManager(sid), '1m check CI', route={'platform': 'telegram', 'chat_id': '1'})
    LoopManager(sid).queue_correction(intent_id='nudge-r', text=CORRECTION, loop_revision=LoopManager(sid).state.revision(),
                                      fence={'profile': '/p', 'session_id': 's', 'generation': fence_generation})
    wake = LoopManager(sid).fire_fenced_tick(None)
    claim = LoopManager(sid).state.queued_turn
    return claim, SimpleNamespace(text=wake, metadata={'gateway_session_id': sid},
                                  message_id=json.dumps(['loop-tick', 'key', claim]))


def _drain_authority(sid, queued=()):
    async def in_executor(fn, *args):
        return fn(*args)
    rows = [{'admission_id': 'wake', 'status': 'started'}] + [{'admission_id': q, 'status': 'queued'} for q in queued]
    return SimpleNamespace(profile_id='/p', physical_target=lambda ref: sid, _pending_rows=lambda ref: rows,
                           runner=SimpleNamespace(_run_in_executor_with_context=in_executor))


@pytest.mark.asyncio
@pytest.mark.parametrize('row_generation, queued, delivered', [
    (4, (), True),  # the very next turn after the fenced idle generation 3
    (5, (), False),  # another turn ran first
    (4, ('human',), False),  # input waits behind the wake
])
async def test_the_drain_hands_a_bound_correction_only_to_the_very_next_turn(row_generation, queued, delivered):
    """Every step reads the durable loop row afresh, as a gateway restarted after the tick fired would."""
    from gateway.session_contract import SessionRef
    from gateway.session_loop_correction import inject_wake_correction
    from hermes_cli.loops import LoopManager
    sid = f'sid-drain-{row_generation}-{len(queued)}'
    _claim, event = _bound_wake(sid)
    text = event.text
    await inject_wake_correction(_drain_authority(sid, queued), SessionRef('/p', 's'),
                                 {'admission_id': 'wake', 'generation': row_generation}, event)
    receipt = LoopManager(sid).correction_receipt('nudge-r')
    if delivered:
        assert event.text.startswith(text) and event.text.endswith(CORRECTION)
        assert (receipt['state'], receipt['injected']) == ('delivering', True)
    else:
        assert event.text == text
        assert (receipt['state'], receipt['reason']) == (
            'withdrawn', 'generation_mismatch' if row_generation == 5 else 'input_pending')


@pytest.mark.asyncio
async def test_a_wake_run_again_after_a_restart_never_gets_the_correction_twice():
    from gateway.session_contract import SessionRef
    from gateway.session_loop_correction import inject_wake_correction
    from hermes_cli.loops import LoopManager
    sid = 'sid-drain-again'
    _claim, event = _bound_wake(sid)
    text = event.text
    row, ref = {'admission_id': 'wake', 'generation': 4}, SessionRef('/p', 's')
    await inject_wake_correction(_drain_authority(sid), ref, row, event)
    assert event.text.endswith(CORRECTION)
    event.text = text  # the restarted drain restores the same admitted wake from its row
    await inject_wake_correction(_drain_authority(sid), ref, row, event)
    assert event.text == text
    receipt = LoopManager(sid).correction_receipt('nudge-r')
    assert (receipt['state'], receipt['reason']) == ('uncertain', 'wake_reexecuted')


@pytest.mark.asyncio
@pytest.mark.parametrize('injected, outcome', [(False, 'withdrawn'), (True, 'uncertain')])
async def test_a_wake_released_after_a_restart_settles_by_whether_a_turn_was_handed_it(monkeypatch, injected, outcome):
    """The admission left the queue (a restart before admission, or one during or after execution before
    completion): the watcher's release proves nothing ran only while no turn was handed the correction."""
    from gateway import session_authorities, session_persistence
    from gateway.run import GatewayRunner
    from hermes_cli.loops import LoopManager
    sid = f'sid-release-{injected}'
    claim, _event = _bound_wake(sid)
    if injected:
        assert LoopManager(sid).inject_wake_correction(claim, None)
    runner = object.__new__(GatewayRunner)

    async def in_executor(fn, *args):
        return fn(*args)
    runner._run_in_executor_with_context = in_executor
    store = SimpleNamespace(admissions=SimpleNamespace(list=lambda session_id: []),
                            bindings=SimpleNamespace(lineage_owner=lambda owner: owner))
    monkeypatch.setattr(session_authorities, 'active_authority', lambda _runner: SimpleNamespace(logical_owner=str))
    monkeypatch.setattr(session_persistence, 'authority_persistence', lambda _authority: store)
    state = LoopManager(sid).state
    await runner._release_dropped_queued_tick(sid, state, state.last_fired_at + 3600)
    state = LoopManager(sid).state
    assert not state.awaiting_response
    assert (state.correction['state'], state.correction['reason']) == (outcome, 'wake_abandoned')
