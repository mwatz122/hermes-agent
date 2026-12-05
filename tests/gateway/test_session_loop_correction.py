"""``session.loop_correction``: a correction for an idle session's next /loop wake reaches the model inside that
wake's own admitted turn, fenced to the session's idle generation; any input since withdraws it.

Regression for agent-home #1041: the only way to correct an idle loop owner was an ordinary prompt (a separate
turn), and ``prompt.steer_queued`` can hand undrained text back to the FIFO as one. Real GatewayRunner,
DiscordAdapter, SessionAuthority and drain over SQLite, real LoopManager; the turn body is a stand-in.
"""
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
