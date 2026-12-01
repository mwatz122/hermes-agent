"""On Windows the session snapshot keeps the secrets a command's env carries off disk.

Git Bash has no secret channel (``LocalEnvironment._secret_dump_args``, #62336 is POSIX-only), so
``hermes-snap-*.sh`` used to hold every credential the Hermes process inherited, in plaintext,
for as long as the file lived. Those values never needed the file: the command's own env brings
them back each time. These run the real local backend and real Git Bash, and read the files.
"""

from __future__ import annotations

import glob
from pathlib import Path

import pytest

from terminal_backends.environment import shell_state_scope
from terminal_backends.local import LocalEnvironment

pytestmark = pytest.mark.platforms("windows")


def _snapshot_text(env: LocalEnvironment) -> str:
    return "".join(Path(path).read_text(encoding="utf-8-sig") for path in glob.glob(env._snapshot_path[:-3] + "*.sh"))


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("ODD_CUSTOM_NAME=SYNTH-dotenv-custom" + chr(10), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ODD_CUSTOM_NAME", "SYNTH-dotenv-custom")
    monkeypatch.setenv("OTHER_PROFILE_CLAUDE_CODE_OAUTH_TOKEN", "SYNTH-inherited")
    monkeypatch.setenv("UPSTREAM_DB_URL", "postgres://u:SYNTH-pw@db/app")
    monkeypatch.setenv("KEEP_ME", "ordinary")
    environment = LocalEnvironment(cwd=str(tmp_path), timeout=60, env={"CONFIGURED_API_KEY": "SYNTH-configured", "lower_api_key": "SYNTH-lower"})
    yield environment
    environment.cleanup()


def test_carried_secrets_never_reach_the_snapshot_file_and_every_command_sees_them(env):
    env.execute("export SESSION_SETTING=kept")
    # A secret the command's env carries comes from that env, not from an in-session overwrite.
    env.execute("export OTHER_PROFILE_CLAUDE_CODE_OAUTH_TOKEN=SYNTH-overwritten")
    with shell_state_scope(("child",)):
        env.execute("export CHILD_SETTING=kept")

    out = env.execute('echo "[$OTHER_PROFILE_CLAUDE_CODE_OAUTH_TOKEN][$ODD_CUSTOM_NAME][$UPSTREAM_DB_URL]'
                      '[$CONFIGURED_API_KEY][$lower_api_key][$SESSION_SETTING]"')["output"].strip()
    assert out == "[SYNTH-inherited][SYNTH-dotenv-custom][postgres://u:SYNTH-pw@db/app][SYNTH-configured][SYNTH-lower][kept]"

    snapshot = _snapshot_text(env)
    assert "SYNTH" not in snapshot
    assert "KEEP_ME" in snapshot and "SESSION_SETTING" in snapshot and "CHILD_SETTING" in snapshot
