"""A correction queued for a /loop's next wake rides inside that wake's own prompt and settles with the wake's
claim: consumed when that wake completes, withdrawn or uncertain otherwise, never re-armed or re-delivered.

Regression for agent-home #1041: an idle loop owner had no claim-fenced way to correct its next wake.
"""
import pytest

from hermes_cli import goals
from hermes_cli.loops import LoopCorrectionRefusal, LoopManager, dispatch_loop_command

SID = "sid-correct"
ROUTE = {"platform": "telegram", "chat_id": "1"}
FENCE = {"profile": "/profiles/p", "session_id": "s-1", "generation": 3}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals._DB_CACHE.clear()
    goals._get_session_db()
    yield
    goals._DB_CACHE.clear()


def _loop(spec="1m check CI", route=ROUTE):
    dispatch_loop_command(LoopManager(SID), spec, route=route)
    return LoopManager(SID)


def _queue(mgr, intent="intent-1", text="use the staging URL", revision=None):
    """Queue against the revision the caller observed: the stored row's unless the test names a stale one."""
    if revision is None:
        stored = LoopManager(SID).state
        revision = stored.revision() if stored is not None else "none"
    return mgr.queue_correction(intent_id=intent, text=text, loop_revision=revision, fence=FENCE)


def _due():
    mgr = LoopManager(SID)
    mgr.state.next_due_at = 0
    return mgr


def test_the_next_fenced_wake_carries_the_correction_once_and_its_completion_consumes_it(home):
    assert _queue(_loop())["state"] == "pending"

    wake = LoopManager(SID).fire_fenced_tick(None)
    assert "Recurring task: check CI" in wake and wake.endswith("use the staging URL")
    assert "not a message from the user" in wake
    state = LoopManager(SID).state
    assert (state.correction["state"], state.correction["claim"]) == ("delivering", state.queued_turn)

    LoopManager(SID).complete_tick("checked")
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"], receipt["tick"]) == ("consumed", "wake_completed", 1)
    assert "staging" not in _due().fire_fenced_tick(None)  # never delivered twice


@pytest.mark.parametrize("fire, reason", [
    (lambda mgr: mgr.fire_fenced_tick("generation_mismatch"), "generation_mismatch"),
    (lambda mgr: mgr.fire_tick(), "unfenced_wake"),  # CLI/TUI/viewer drivers cannot check the session fence
])
def test_a_wake_whose_fence_failed_fires_without_the_correction(home, fire, reason):
    _queue(_loop())
    wake = fire(LoopManager(SID))
    assert wake and "staging" not in wake
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"]) == ("withdrawn", reason)


@pytest.mark.parametrize("fired, act, outcome, reason", [
    (False, lambda mgr: mgr.pause(), "withdrawn", "loop_paused"),
    (False, lambda mgr: mgr.clear(), "withdrawn", "loop_stopped"),
    (False, lambda mgr: dispatch_loop_command(mgr, "5m another task", route=ROUTE), "withdrawn", "loop_replaced"),
    (True, lambda mgr: mgr.abandon_tick(), "withdrawn", "wake_not_run"),
    # A wake may already have carried it: its completion will never be recorded.
    (True, lambda mgr: mgr.clear(), "uncertain", "loop_stopped"),
    (True, lambda mgr: mgr.pause(), "uncertain", "loop_paused"),
])
def test_a_stopped_paused_replaced_or_abandoned_wake_settles_the_receipt(home, fired, act, outcome, reason):
    _queue(_loop())
    if fired:
        assert LoopManager(SID).fire_fenced_tick(None)
    act(LoopManager(SID))
    receipt = LoopManager(SID).correction_receipt("intent-1")  # readable on the new loop after a replace too
    assert (receipt["state"], receipt["reason"]) == (outcome, reason)


def test_an_exact_retry_replays_its_receipt_and_a_conflicting_one_is_refused(home):
    mgr = _loop()
    first = _queue(mgr)
    assert LoopManager(SID).queue_correction(intent_id="intent-1", text="use the staging URL",
                                             loop_revision="stale", fence={}) == first
    LoopManager(SID).fire_fenced_tick(None)
    LoopManager(SID).complete_tick("done")
    # The first answer was lost: the retry reads the settled outcome, it never queues the text again.
    assert _queue(LoopManager(SID))["state"] == "consumed"
    with pytest.raises(LoopCorrectionRefusal, match="intent_conflict"):
        _queue(LoopManager(SID), text="something else")


def _refusal(setup, revision=None):
    mgr = setup()
    with pytest.raises(LoopCorrectionRefusal) as caught:
        _queue(mgr, intent="intent-2", text="second", revision=revision)
    return caught.value.reason


def _paused():
    _loop().pause()
    return LoopManager(SID)


def _in_flight():
    _loop().fire_tick()
    return LoopManager(SID)


def _pending():
    _queue(_loop())
    return LoopManager(SID)


def _stale_manager():
    mgr = _loop()
    LoopManager(SID).pause()  # another driver wrote since this manager read the row
    return mgr


@pytest.mark.parametrize("setup, reason", [
    (lambda: LoopManager(SID), "loop_inactive"),
    (_paused, "loop_inactive"),
    (lambda: _loop(spec="1m /recap"), "unsupported_loop"),
    (lambda: _loop(spec="check CI"), "unsupported_loop"),  # self-paced
    (lambda: _loop(route={}), "unsupported_loop"),  # route-less: a CLI/TUI scheduler fires it
    (_in_flight, "loop_busy"),
    (_pending, "correction_pending"),
    (_stale_manager, "loop_changed"),
])
def test_queue_refuses_without_writing(home, setup, reason):
    assert _refusal(setup) == reason
    assert LoopManager(SID).state is None or LoopManager(SID).state.correction.get("intent_id") != "intent-2"


def test_a_revision_observed_before_a_wake_or_a_replace_is_refused(home):
    observed = _loop().state.revision()
    LoopManager(SID).fire_tick()
    LoopManager(SID).complete_tick("checked")  # a wake fired since the caller looked
    assert _refusal(lambda: LoopManager(SID), revision=observed) == "loop_revision_mismatch"
    observed = LoopManager(SID).state.revision()
    dispatch_loop_command(LoopManager(SID), "1m check CI", route=ROUTE)  # same loop text, a new loop
    assert _refusal(lambda: LoopManager(SID), revision=observed) == "loop_revision_mismatch"


def test_withdraw_settles_only_a_pending_correction(home):
    _queue(_loop())
    receipt = LoopManager(SID).withdraw_correction("intent-1")
    assert (receipt["state"], receipt["reason"]) == ("withdrawn", "caller_withdrew")
    assert LoopManager(SID).withdraw_correction("intent-1") == receipt  # a retry replays
    _queue(LoopManager(SID), intent="intent-2")
    LoopManager(SID).fire_fenced_tick(None)
    with pytest.raises(LoopCorrectionRefusal, match="correction_delivering"):
        LoopManager(SID).withdraw_correction("intent-2")
    with pytest.raises(LoopCorrectionRefusal, match="not_found"):
        LoopManager(SID).withdraw_correction("intent-1")  # superseded by intent-2's receipt
