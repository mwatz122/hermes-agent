"""User-facing cron failure notices: plain words, the real output path, and the exact `hermes cron`
command to act on. Contract tests, not snapshots (root AGENTS.md).

The classifier is `agent.error_classifier.classify_api_error`; these tests pin what the copy table
does with its verdict, not the verdict itself.
"""

import re

from cron import scheduler
from cron.scheduler import _compose_run_delivery, _summarize_cron_failure_for_delivery

JOB = {"name": "Morning brief", "id": "ab12cd34"}
_HTTP_LEAD = re.compile(r"failed: (HTTP|Error code:|provider )")


def _no_chain(monkeypatch):
    monkeypatch.setattr(scheduler, "load_config", dict)
    monkeypatch.setattr(scheduler, "get_fallback_chain", lambda cfg: [])






def test_auth_failure_names_the_pinned_provider_and_the_failing_profile(monkeypatch, tmp_path):
    """A profile's credentials are its own (93889b770da): the notice must send the operator to
    THIS profile's sign-in for the job's pinned provider, never a bare placeholder (#114012)."""
    _no_chain(monkeypatch)
    profile_home = tmp_path / ".hermes" / "profiles" / "ops"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    msg = _summarize_cron_failure_for_delivery(
        {**JOB, "provider": "openai-codex"}, "Error code: 401 - Unauthorized")
    assert "`hermes -p ops auth add openai-codex --type oauth`" in msg, msg
    assert "<provider>" not in msg
    unpinned = _summarize_cron_failure_for_delivery(JOB, "Error code: 401 - Unauthorized")
    assert "`hermes -p ops auth add <provider>`" in unpinned, unpinned


def test_rate_and_usage_limit_phrases_still_yield_a_provider_notice(monkeypatch):
    """The old cron regex ladder matched these substrings; the shared classifier must too, or a
    Nous Portal limit turns into a raw generic notice."""
    _no_chain(monkeypatch)
    for text in (
        "Nous Portal rate limit active until 15:00",
        "RuntimeError: usage limit reached for this key",
        "You have hit your weekly usage limit",
        "insufficient quota",
    ):
        msg = _summarize_cron_failure_for_delivery(JOB, text)
        assert "limit" in msg.lower(), msg
        assert not _HTTP_LEAD.search(msg), msg
        assert "`hermes cron run ab12cd34`" in msg or "`hermes cron edit ab12cd34" in msg, msg


def test_cron_cause_gloss_is_the_shared_table():
    """Cron, subagent and chat notices read one reason->cause table (agent/turn_failure_copy.py)."""
    from agent.turn_failure_copy import FAILURE_CAUSE_GLOSS
    from cron.scheduler_failure_copy import provider_failure_notice

    for reason in FAILURE_CAUSE_GLOSS:
        notice = provider_failure_notice("Morning brief", "ab12cd34", reason, backup_provider_phrase="x.")
        assert notice is not None and "`hermes cron" in notice, reason
    assert provider_failure_notice("Morning brief", "ab12cd34", "unknown", backup_provider_phrase="x.") is None






def test_blocked_config_notice_says_it_did_not_run_and_will_self_heal():
    text, blocked, *_ = _compose_run_delivery(
        JOB, success=False, error="[blocked_config] provider credential missing: no key",
        final_response="", output_file=None)
    assert blocked is True
    assert "provider credential missing: no key" in text


# ── no_agent script failures deliver the composed alert ────────────────────

_SCRIPT_JOB = {"name": "Watchdog", "id": "wd01", "no_agent": True, "deliver": "local",
               "schedule": {"kind": "interval", "minutes": 5}}
_SCRIPT_ERROR = (
    "Script exited with code 1\n"
    "stderr:\n"
    "warning: could not replace jobs.json.4242.tmp: " + "bookkeeping " * 20 + "\n"
    "stdout:\n"
    "HEALTH: 2 sessions need attention\n"
    "- session A stalled\n"
    "- session B awaiting approval"
)


def _incident_db(monkeypatch, tmp_path):
    from cron import incidents
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return incidents


def _alert(error=_SCRIPT_ERROR):
    # The exact shape _run_no_agent_job returns as final_response for a failed script.
    return f"⚠ Cron watchdog 'Watchdog' script failed\n\n{error}\n\nTime: 2026-12-06 08:00:00"


def test_no_agent_failure_delivers_the_whole_composed_alert(monkeypatch, tmp_path):
    """Non-empty stderr used to spend the 180-character summary; the multi-line report and the
    streak nudge must both reach the operator, and the failure is still recorded."""
    inc = _incident_db(monkeypatch, tmp_path)
    monkeypatch.setattr(scheduler, "load_config", dict)
    job = dict(_SCRIPT_JOB, failure_streak=2)
    text, blocked, silent, acked, incident_id = _compose_run_delivery(
        job, success=False, error=_SCRIPT_ERROR, final_response=_alert(), output_file=None)
    assert text.startswith("⚠ Cron watchdog 'Watchdog' script failed")
    assert "- session B awaiting approval" in text and "Time: 2026-12-06" in text
    assert "failed 3 runs in a row" in text
    assert (blocked, silent, acked) == (False, False, False)
    assert incident_id and inc.get_incident(incident_id)["state"] == "detected"


def test_no_agent_identical_failure_is_withheld_while_alerted(monkeypatch, tmp_path):
    _incident_db(monkeypatch, tmp_path)
    first = _compose_run_delivery(
        _SCRIPT_JOB, success=False, error=_SCRIPT_ERROR, final_response=_alert(), output_file=None)
    scheduler._mark_incident_alerted(first[4])
    text, _, _, acked, incident_id = _compose_run_delivery(
        _SCRIPT_JOB, success=False, error=_SCRIPT_ERROR, final_response=_alert(), output_file=None)
    assert (text, acked, incident_id) == ("", True, first[4])


def test_no_agent_quiet_recovery_resolves_the_incident(monkeypatch, tmp_path):
    inc = _incident_db(monkeypatch, tmp_path)
    _, _, _, _, incident_id = _compose_run_delivery(
        _SCRIPT_JOB, success=False, error=_SCRIPT_ERROR, final_response=_alert(), output_file=None)
    text, *_ = _compose_run_delivery(
        _SCRIPT_JOB, success=True, error=None, final_response=scheduler.SILENT_MARKER,
        output_file=None)
    assert text == scheduler.SILENT_MARKER  # silence suppression happens after composition
    assert inc.get_incident(incident_id)["state"] == "resolved"


def test_no_agent_non_alert_failures_keep_the_summary(monkeypatch, tmp_path):
    """A shutdown-interrupted run carries ordinary stdout, not an alert around its error; a
    script timeout keeps its dedicated notice."""
    _incident_db(monkeypatch, tmp_path)
    interrupted, *_ = _compose_run_delivery(
        _SCRIPT_JOB, success=False,
        error="Interrupted by gateway shutdown before the run finished",
        final_response="a plausible stdout report", output_file=None)
    assert "plausible stdout" not in interrupted
    assert interrupted.startswith("⚠️ Cron 'Watchdog' failed: Interrupted by gateway shutdown")
    timeout_error = "Script timed out after 120s: /scripts/w.sh"
    timed_out, *_ = _compose_run_delivery(
        _SCRIPT_JOB, success=False, error=timeout_error,
        final_response=_alert(timeout_error), output_file=None)
    assert "its script timed out" in timed_out and "Cron watchdog" not in timed_out


def test_no_agent_crash_without_alert_keeps_the_summary(monkeypatch, tmp_path):
    _incident_db(monkeypatch, tmp_path)
    sent = []
    monkeypatch.setattr(scheduler, "_deliver_result",
                        lambda job, content, **kw: sent.append((content, kw)) or None)
    monkeypatch.setattr(scheduler, "_origin_unresolved", lambda *a, **k: False)
    scheduler._deliver_crash_failure(_SCRIPT_JOB, "RuntimeError: boom", adapters=None, loop=None)
    assert sent and sent[0][0].startswith("⚠️ Cron 'Watchdog' failed: boom")
    assert sent[0][1]["for_failure"] is True
