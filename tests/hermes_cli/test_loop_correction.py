"""A correction queued for a /loop's next wake binds to that wake's claim, is handed to the wake's own turn once
(durably marked ``injected`` first) and settles with the claim: consumed when that wake completes, withdrawn when
no turn was handed it, uncertain when one was but the wake never completed; never re-armed or re-delivered.
Each step reads the row afresh (a new ``LoopManager``), as a restarted process would.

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


def _claim():
    return LoopManager(SID).state.queued_turn


def test_the_next_fenced_wake_carries_the_correction_once_and_its_completion_consumes_it(home):
    assert _queue(_loop())["state"] == "pending"

    wake = LoopManager(SID).fire_fenced_tick(None)
    assert "Recurring task: check CI" in wake and "staging" not in wake  # the admitted text never holds it
    state = LoopManager(SID).state
    assert (state.correction["state"], state.correction["claim"], state.correction["injected"]) == (
        "delivering", state.queued_turn, False)

    claim = _claim()
    assert LoopManager(SID).inject_wake_correction("another-claim", None) is None
    assert LoopManager(SID).inject_wake_correction(claim, None) == "use the staging URL"
    assert LoopManager(SID).state.correction["injected"] is True  # durable before the turn reads it
    LoopManager(SID).complete_tick("checked")
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"], receipt["tick"]) == ("consumed", "wake_completed", 1)
    assert _due().fire_fenced_tick(None) and LoopManager(SID).inject_wake_correction(_claim(), None) is None


def test_a_wake_executed_again_after_a_crash_is_never_handed_the_correction_twice(home):
    """Restart after the turn was handed the correction (during or after execution, before completion)."""
    _queue(_loop())
    LoopManager(SID).fire_fenced_tick(None)
    claim = _claim()
    assert LoopManager(SID).inject_wake_correction(claim, None)
    # The process died; recovery executes the same admitted wake again.
    assert LoopManager(SID).inject_wake_correction(claim, None) is None
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"]) == ("uncertain", "wake_reexecuted")


def test_the_execution_fence_withdraws_a_bound_correction_no_turn_was_handed(home):
    _queue(_loop())
    LoopManager(SID).fire_fenced_tick(None)
    assert LoopManager(SID).inject_wake_correction(_claim(), "generation_mismatch") is None
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"]) == ("withdrawn", "generation_mismatch")
    LoopManager(SID).complete_tick("checked")  # the wake itself still runs and completes
    assert LoopManager(SID).correction_receipt("intent-1")["state"] == "withdrawn"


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


def _replace(mgr):
    dispatch_loop_command(mgr, "5m another task", route=ROUTE)


@pytest.mark.parametrize("stage, act, outcome, reason", [
    ("queued", lambda mgr: mgr.pause(), "withdrawn", "loop_paused"),
    ("queued", lambda mgr: mgr.clear(), "withdrawn", "loop_stopped"),
    ("queued", _replace, "withdrawn", "loop_replaced"),
    # Bound to a claim but no turn was handed it (a restart before the wake was admitted or executed).
    ("bound", lambda mgr: mgr.abandon_tick(), "withdrawn", "wake_abandoned"),
    ("bound", lambda mgr: mgr.clear(), "withdrawn", "loop_stopped"),
    ("bound", lambda mgr: mgr.resume(), "withdrawn", "loop_resumed"),
    ("bound", lambda mgr: mgr.complete_tick("checked"), "withdrawn", "not_delivered"),
    # A turn was handed it (a crash during or after execution): it may have run, its completion never will.
    ("injected", lambda mgr: mgr.abandon_tick(), "uncertain", "wake_abandoned"),
    ("injected", lambda mgr: mgr.clear(), "uncertain", "loop_stopped"),
    ("injected", lambda mgr: mgr.pause(), "uncertain", "loop_paused"),
    ("injected", lambda mgr: mgr.resume(), "uncertain", "loop_resumed"),
    ("injected", _replace, "uncertain", "loop_replaced"),
])
def test_a_wake_that_never_completes_settles_the_receipt_from_durable_evidence(home, stage, act, outcome, reason):
    _queue(_loop())
    if stage != "queued":
        assert LoopManager(SID).fire_fenced_tick(None)
    if stage == "injected":
        assert LoopManager(SID).inject_wake_correction(_claim(), None)
    act(LoopManager(SID))  # a fresh manager: what a restarted process reads
    receipt = LoopManager(SID).correction_receipt("intent-1")  # readable on the new loop after a replace too
    assert (receipt["state"], receipt["reason"]) == (outcome, reason)


def test_an_exact_retry_replays_its_receipt_and_a_conflicting_one_is_refused(home):
    mgr = _loop()
    first = _queue(mgr)
    assert LoopManager(SID).queue_correction(intent_id="intent-1", text="use the staging URL",
                                             loop_revision="stale", fence={}) == first
    LoopManager(SID).fire_fenced_tick(None)
    LoopManager(SID).inject_wake_correction(_claim(), None)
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


def test_resume_of_an_active_idle_loop_keeps_a_pending_correction(home):
    _queue(_loop())
    LoopManager(SID).resume()
    assert LoopManager(SID).correction_receipt("intent-1")["state"] == "pending"


@pytest.mark.parametrize("control, outcome", [
    (lambda mgr: mgr.pause(), ("withdrawn", "loop_paused")),
    (lambda mgr: mgr.clear(), ("withdrawn", "loop_stopped")),
    (_replace, ("withdrawn", "loop_replaced")),
    (lambda mgr: mgr.resume(), ("pending", "")),
])
def test_a_control_from_a_manager_that_read_the_row_before_a_correction_never_erases_it(home, control, outcome):
    stale = _loop()  # read before the correction existed
    _queue(LoopManager(SID))
    control(stale)
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"]) == outcome


@pytest.mark.parametrize("control", [
    lambda mgr: mgr.pause(), lambda mgr: mgr.clear(), _replace, lambda mgr: mgr.resume()])
def test_a_control_from_a_manager_that_read_the_row_mid_wake_never_regresses_a_consumed_receipt(home, control):
    _queue(_loop())
    LoopManager(SID).fire_fenced_tick(None)
    stale = LoopManager(SID)  # read while the correction was delivering
    LoopManager(SID).inject_wake_correction(_claim(), None)
    LoopManager(SID).complete_tick("checked")
    control(stale)
    receipt = LoopManager(SID).correction_receipt("intent-1")
    assert (receipt["state"], receipt["reason"]) == ("consumed", "wake_completed")


def test_a_delayed_retry_of_an_intent_settled_before_later_ones_replays_it(home):
    _loop()
    for intent in ("intent-a", "intent-b"):
        _queue(LoopManager(SID), intent=intent, text=f"text for {intent}")
        LoopManager(SID).withdraw_correction(intent)
    retry = _queue(LoopManager(SID), intent="intent-a", text="text for intent-a")
    assert (retry["state"], retry["reason"]) == ("withdrawn", "caller_withdrew")
    assert LoopManager(SID).state.correction["intent_id"] == "intent-b"  # nothing re-armed
    assert LoopManager(SID).withdraw_correction("intent-a")["state"] == "withdrawn"
    with pytest.raises(LoopCorrectionRefusal, match="intent_conflict"):
        _queue(LoopManager(SID), intent="intent-a", text="different text")


def test_an_intent_forgotten_past_the_receipt_bound_is_never_queued_again(home):
    from hermes_cli.loops import CORRECTION_TOMBSTONES
    _loop()
    first_revision = LoopManager(SID).state.revision()
    _queue(LoopManager(SID), intent="old", text="old text", revision=first_revision)
    assert LoopManager(SID).state.revision() != first_revision  # a queued intent moves the correction fence
    LoopManager(SID).withdraw_correction("old")
    for n in range(CORRECTION_TOMBSTONES + 1):
        _queue(LoopManager(SID), intent=f"later-{n}", text=f"text {n}")
        LoopManager(SID).withdraw_correction(f"later-{n}")
    with pytest.raises(LoopCorrectionRefusal, match="not_found"):
        LoopManager(SID).correction_receipt("old")  # forgotten: unknown, never a made-up outcome
    for text in ("old text", "different text"):  # the delayed exact retry, and the same id with other text
        with pytest.raises(LoopCorrectionRefusal, match="loop_revision_mismatch"):
            _queue(LoopManager(SID), intent="old", text=text, revision=first_revision)
    assert LoopManager(SID).state.correction["intent_id"] == f"later-{CORRECTION_TOMBSTONES}"


def _stale_active():
    return _loop()


def _stale_paused():
    _loop().pause()
    return LoopManager(SID)


@pytest.mark.parametrize("stale_setup, control, new_status", [
    (_stale_active, lambda mgr: mgr.pause(), "active"),
    (_stale_active, lambda mgr: mgr.clear(), "active"),
    (_stale_paused, lambda mgr: mgr.resume(), "paused"),
])
def test_a_control_from_a_manager_that_read_a_replaced_loop_never_acts_on_the_new_one(
        home, stale_setup, control, new_status):
    stale = stale_setup()  # read the first loop
    _replace(LoopManager(SID))
    if new_status == "active":
        _queue(LoopManager(SID))
    else:
        LoopManager(SID).pause()
    assert not control(stale)
    state = LoopManager(SID).state
    assert (state.prompt, state.status) == ("another task", new_status)
    assert new_status == "paused" or state.correction["state"] == "pending"


def test_a_first_creation_racing_another_creator_never_overwrites_its_loop_or_correction(home):
    """Two managers read the row as missing; the other one creates the loop and queues a correction first."""
    first = LoopManager(SID)
    real_refresh, raced = first.refresh, []

    def refresh():
        real_refresh()
        if not raced:  # right after this manager read the row as missing
            raced.append(True)
            _queue(_loop())
    first.refresh = refresh
    dispatch_loop_command(first, "5m another task", route=ROUTE)
    state = LoopManager(SID).state
    assert state.prompt == "another task"
    receipt = LoopManager(SID).correction_receipt("intent-1")  # replaced, never erased
    assert (receipt["state"], receipt["reason"]) == ("withdrawn", "loop_replaced")


def test_a_replace_in_the_same_clock_tick_is_still_a_new_loop(home, monkeypatch):
    from types import SimpleNamespace
    from hermes_cli import loops
    monkeypatch.setattr(loops, "time", SimpleNamespace(time=lambda: 1_800_000_000.0))
    stale = _loop()
    observed = stale.state.revision()
    _loop()  # the same loop text, set again within the same timestamp
    assert LoopManager(SID).state.created_at == stale.state.created_at
    assert stale.pause() is None  # a control of the replaced loop never lands on the new one
    assert LoopManager(SID).state.status == "active"
    with pytest.raises(LoopCorrectionRefusal, match="loop_revision_mismatch"):
        _queue(LoopManager(SID), revision=observed)


def test_withdraw_settles_only_a_pending_correction(home):
    _queue(_loop())
    receipt = LoopManager(SID).withdraw_correction("intent-1")
    assert (receipt["state"], receipt["reason"]) == ("withdrawn", "caller_withdrew")
    assert LoopManager(SID).withdraw_correction("intent-1") == receipt  # a retry replays
    _queue(LoopManager(SID), intent="intent-2")
    LoopManager(SID).fire_fenced_tick(None)
    with pytest.raises(LoopCorrectionRefusal, match="correction_delivering"):
        LoopManager(SID).withdraw_correction("intent-2")
    replay = LoopManager(SID).withdraw_correction("intent-1")  # still remembered after intent-2
    assert (replay["state"], replay["reason"]) == ("withdrawn", "caller_withdrew")
    with pytest.raises(LoopCorrectionRefusal, match="not_found"):
        LoopManager(SID).withdraw_correction("intent-3")
