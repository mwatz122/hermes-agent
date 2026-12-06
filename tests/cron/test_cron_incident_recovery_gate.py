"""no_agent ``incidentRecovery`` script-result metadata: a successful report that is not recovery.

A ``no_agent`` script's success used to resolve every open incident of its job, so a watchdog that
still saw the loss but had a useful report to deliver (or skipped observing it this tick) read as a
recovery, and the next equivalent failure re-alerted at once instead of honoring the reminder
cooldown. The script can now end a successful run's stdout with the exact line
``{"incidentRecovery": false}``: native strips it, delivers the rest on the success route, and
leaves the job's incidents untouched. Native advertises support only to the ``no_agent`` script
process (``HERMES_CRON_INCIDENT_RECOVERY=1``). Anything else is ordinary output and resolves as
before.
"""

from __future__ import annotations

import sys

import pytest

MARKER = '{"incidentRecovery": false}'
FAILURE = (False, "Script exited with code 1\nstdout:\nHEALTH: loss L1 still open")


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    for sub in ("scripts", "cron"):
        (home / sub).mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    import importlib

    import cron.jobs
    importlib.reload(cron.jobs)
    import cron.scheduler
    importlib.reload(cron.scheduler)
    from cron import incidents
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return home


def _job(env, name="watchdog.py"):
    from cron.jobs import create_job

    (env / "scripts" / name).write_text("print('unused')\n", encoding="utf-8")
    return create_job(prompt=None, schedule="every 5m", script=name, no_agent=True, deliver="local",
                      interpreter=sys.executable)


def _fire(monkeypatch, job, result, *, interrupted=False):
    """One run through the real no_agent → save/compose/deliver path with a scripted result; a
    delivered failure is marked alerted the way the bookkeeping tail does."""
    from cron import scheduler
    from cron import scheduler_script

    monkeypatch.setattr(scheduler_script, "_run_job_script", lambda *_a, **_k: result)
    sent: list[str] = []
    monkeypatch.setattr(scheduler, "_deliver_result",
                        lambda _job, content, **_kw: sent.append(content) or None)
    monkeypatch.setattr(scheduler, "_is_interrupted", lambda *_a, **_k: interrupted)
    success, doc, final_response, error = scheduler.run_job(job)
    d = scheduler._RunDelivery(job=job, success=success, error=error)
    scheduler._save_compose_deliver(
        d, scheduler._FireOwnership(job), final_response, doc,
        adapters=None, loop=None, verbose=False, execution_token=None)
    if d.should_deliver and not d.success:
        scheduler._mark_incident_alerted(d.failure_incident_id)
    return d, sent, doc


def _open(job_id):
    from cron import incidents

    return [i for i in incidents.list_incidents() if i["job_id"] == job_id
            and i["state"] in ("detected", "alerted")]


# ── the parser: exact final singleton, strict False, everything else is ordinary output ──────

@pytest.mark.parametrize(("output", "expected"), [
    (f"report line\n{MARKER}", ("report line", False)),
    (f"report line\n{MARKER}\n\n   ", ("report line", False)),
    (f"  {MARKER}  ", ("", False)),
    ('report\n{ "incidentRecovery" : false }', ("report", False)),
    # A recognized singleton with any other value is stripped (no raw metadata in chat) and
    # fails toward today's resolution, never silent retention.
    ('report\n{"incidentRecovery": true}', ("report", True)),
    ('report\n{"incidentRecovery": "false"}', ("report", True)),
    ('report\n{"incidentRecovery": 0}', ("report", True)),
    ('report\n{"incidentRecovery": null}', ("report", True)),
    ('report\n{"incidentRecovery": []}', ("report", True)),
])
def test_recognized_singleton_is_consumed(output, expected):
    from cron.scheduler_prompt import _split_incident_recovery

    assert _split_incident_recovery(output) == expected


@pytest.mark.parametrize("output", [
    "",
    "plain report",
    f"{MARKER}\nreport written after the metadata",           # misplaced
    'report\n{"incidentRecovery": false, "extra": 1}',         # extra key
    'report\n{"incidentRecovery": false',                      # malformed
    f"report\n[{MARKER}]",                                     # not an object
    'report\n{"nested": {"incidentRecovery": false}}',         # foreign
    'report\n{"wakeAgent": false}',                            # the wake gate's own line
    'report\n{"incidentRecovery": false, "incidentRecovery": false}',  # duplicate key
    'report\n{"incidentRecovery": true, "incidentRecovery": false}',   # duplicate silencing a true
    f"report {MARKER}",                                        # not the whole line
])
def test_anything_else_is_ordinary_output_that_counts_as_recovery(output):
    from cron.scheduler_prompt import _split_incident_recovery

    assert _split_incident_recovery(output) == (output, True)


# ── advertisement: only the no_agent script process sees it ───────────────────────────────────

_ENV_PROBE = "import os\nprint(os.environ.get('HERMES_CRON_INCIDENT_RECOVERY', 'absent'))\n"


@pytest.mark.parametrize("inherited", [None, "1", "0"])
def test_only_the_no_agent_script_process_is_advertised(env, monkeypatch, inherited):
    from cron import scheduler
    from cron.scheduler_script import _run_job_script

    if inherited is None:
        monkeypatch.delenv("HERMES_CRON_INCIDENT_RECOVERY", raising=False)
    else:
        monkeypatch.setenv("HERMES_CRON_INCIDENT_RECOVERY", inherited)
    (env / "scripts" / "probe.py").write_text(_ENV_PROBE, encoding="utf-8")
    from cron.jobs import create_job
    job = create_job(prompt=None, schedule="every 5m", script="probe.py", no_agent=True,
                     deliver="local", interpreter=sys.executable)

    success, _doc, final_response, error = scheduler.run_job(job)
    assert (success, error, final_response) == (True, None, "1")

    # An agent job's pre-run script and a monitor script (both the bare primitive) never are,
    # even when the gateway's own environment carries the name.
    agent_job = {"id": "agent-pre-run", "script": "probe.py", "interpreter": sys.executable}
    assert scheduler._run_job_script_with_claim_heartbeat(agent_job, "probe.py") == (True, "absent")
    assert _run_job_script("probe.py", interpreter=sys.executable) == (True, "absent")


# ── F2: a successful report while the loss stays open ─────────────────────────────────────────

def test_successful_report_keeps_the_alerted_incident_and_the_next_failure_is_withheld(
        env, monkeypatch):
    from cron import incidents
    from cron.jobs import _job_output_dir

    job = _job(env)
    first, sent, _ = _fire(monkeypatch, job, FAILURE)
    assert sent and first.failure_incident_id
    incident = incidents.get_incident(first.failure_incident_id)
    assert incident["state"] == "alerted"

    report = "HEALTH: 1 session needs attention\n- session A awaiting approval"
    retained, sent, doc = _fire(monkeypatch, job, (True, f"{report}\n{MARKER}"))
    assert (retained.success, retained.error, retained.should_deliver) == (True, None, True)
    assert sent == [report]                    # delivered, never withheld, metadata consumed
    assert "incidentRecovery" not in doc and report in doc
    saved = "\n".join(p.read_text(encoding="utf-8") for p in _job_output_dir(job["id"]).iterdir())
    assert report in saved and "incidentRecovery" not in saved
    assert incidents.get_incident(first.failure_incident_id) == incident   # untouched
    assert "_incident_recovery" not in job      # run-local: nothing carries into the next run

    again, sent, _ = _fire(monkeypatch, job, FAILURE)
    assert sent == [] and again.incident_acked is True
    assert again.failure_incident_id == first.failure_incident_id
    assert incidents.get_incident(first.failure_incident_id)["alerted_at"] == incident["alerted_at"]


# ── F3: a skipped observation is a silent retained success ─────────────────────────────────────

@pytest.mark.parametrize("stdout", [MARKER, '{"wakeAgent": false}\n' + MARKER])
def test_silent_retained_success_keeps_the_incident(env, monkeypatch, stdout):
    from cron import incidents

    job = _job(env)
    first, _, _ = _fire(monkeypatch, job, FAILURE)
    retained, sent, _ = _fire(monkeypatch, job, (True, stdout))
    assert (retained.success, retained.should_deliver, sent) == (True, False, [])
    assert incidents.get_incident(first.failure_incident_id)["state"] == "alerted"

    again, sent, _ = _fire(monkeypatch, job, FAILURE)
    assert sent == [] and again.failure_incident_id == first.failure_incident_id


# ── controls: genuine recovery, material change, cooldown and acknowledgment are unchanged ─────

@pytest.mark.parametrize("stdout", ["", "all clear", 'report\n{"incidentRecovery": true}'])
def test_success_without_retention_still_resolves_and_the_repeat_alerts(env, monkeypatch, stdout):
    from cron import incidents

    job = _job(env)
    first, _, _ = _fire(monkeypatch, job, FAILURE)
    # A retained run first: its flag must not leak into this run on the same job dict.
    _fire(monkeypatch, job, (True, MARKER))
    recovered, sent, _ = _fire(monkeypatch, job, (True, stdout))
    assert recovered.success is True
    assert "incidentRecovery" not in "".join(sent)
    assert incidents.get_incident(first.failure_incident_id)["state"] == "resolved"

    again, sent, _ = _fire(monkeypatch, job, FAILURE)
    assert sent and again.failure_incident_id == first.failure_incident_id
    assert incidents.get_incident(first.failure_incident_id)["state"] == "alerted"


def test_a_different_error_after_retention_alerts_as_a_new_incident(env, monkeypatch):
    job = _job(env)
    first, _, _ = _fire(monkeypatch, job, FAILURE)
    _fire(monkeypatch, job, (True, f"report\n{MARKER}"))
    changed, sent, _ = _fire(monkeypatch, job, (False, "Script exited with code 2\nstdout:\nnew loss"))
    assert sent and changed.failure_incident_id != first.failure_incident_id
    assert {i["id"] for i in _open(job["id"])} == {first.failure_incident_id, changed.failure_incident_id}


def test_retention_does_not_extend_the_reminder_cooldown(env, monkeypatch):
    from cron import scheduler

    job = _job(env)
    first, _, _ = _fire(monkeypatch, job, FAILURE)
    _fire(monkeypatch, job, (True, f"report\n{MARKER}"))
    monkeypatch.setattr(scheduler, "_failure_repeat_alert_hours", lambda: 1e-9)
    reminder, sent, _ = _fire(monkeypatch, job, FAILURE)
    assert sent and reminder.failure_incident_id == first.failure_incident_id


def test_operator_acknowledgment_is_unaffected(env, monkeypatch):
    from cron import incidents

    job = _job(env)
    first, _, _ = _fire(monkeypatch, job, FAILURE)
    incidents.ack_incident(first.failure_incident_id)
    _, sent, _ = _fire(monkeypatch, job, (True, f"report\n{MARKER}"))
    assert sent == ["report"]
    assert incidents.get_incident(first.failure_incident_id)["state"] == "closed"
    again, sent, _ = _fire(monkeypatch, job, FAILURE)
    assert sent == [] and again.incident_acked is True


# ── failure, timeout and interruption never read the metadata ─────────────────────────────────

@pytest.mark.parametrize("result", [
    (False, f"Script exited with code 1\nstdout:\nreport\n{MARKER}"),
    (False, "Script timed out after 120s: watchdog.py"),
    (False, "Script cancelled: cron fire ownership was lost"),
])
def test_failed_runs_take_the_failure_path(env, monkeypatch, result):
    from cron import incidents

    job = _job(env)
    failed, sent, _ = _fire(monkeypatch, job, result)
    assert failed.success is False and sent
    assert incidents.get_incident(failed.failure_incident_id)["state"] == "alerted"
    assert "_incident_recovery" not in job


def test_an_interrupted_retained_success_is_still_the_honest_failure(env, monkeypatch):
    from cron import incidents

    job = _job(env)
    first, _, _ = _fire(monkeypatch, job, FAILURE)
    interrupted, sent, _ = _fire(monkeypatch, job, (True, f"report\n{MARKER}"), interrupted=True)
    assert interrupted.success is False
    assert interrupted.error.startswith("Interrupted by gateway shutdown")
    assert sent and sent[0].startswith("⚠️ Cron")
    assert "_incident_recovery" not in job
    assert interrupted.failure_incident_id != first.failure_incident_id
    assert incidents.get_incident(interrupted.failure_incident_id)["state"] == "alerted"


@pytest.mark.parametrize("stale_flag", [False, True])
def test_an_agent_reply_ending_with_the_line_is_ordinary_and_resolves(env, monkeypatch, stale_flag):
    """Agent-backed jobs never parse the metadata: the reply is delivered verbatim and resolves."""
    from cron import incidents
    from cron import scheduler

    agent_job = {"id": "agent-job", "name": "brief"}
    if stale_flag:
        agent_job["_incident_recovery"] = False
    incident_id, _ = incidents.upsert_incident("agent-job", "provider 503")
    reply = f"Daily brief\n{MARKER}"
    content, *_ = scheduler._compose_run_delivery(
        agent_job, success=True, error=None, final_response=reply, output_file=None)
    assert content == reply
    assert incidents.get_incident(incident_id)["state"] == "resolved"
    assert "_incident_recovery" not in agent_job
