"""The `signal-bot` command, in a throwaway HOME with a fake systemctl."""
import json
import os
import subprocess
import sys
from pathlib import Path

COMMAND = Path(__file__).resolve().parents[1] / "signal-bot"


def run(tmp_path, *args):
    fake = tmp_path / "bin" / "systemctl"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text("#!/bin/sh\necho inactive\n")
    fake.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run([sys.executable, str(COMMAND), *args], capture_output=True, text=True, env=env)


def test_install_writes_once_and_config_hides_secrets(tmp_path):
    assert run(tmp_path, "install").returncode == 0
    path = Path(run(tmp_path, "config", "--path").stdout.strip())
    assert path == tmp_path / ".config/signal-bot/bot.env" and path.stat().st_mode & 0o777 == 0o600
    path.write_text("PHONE_NUMBER=+33611111111\nCHAT_API_KEY=sk-secret\nBOT_NAME=Jarvis\n")
    assert run(tmp_path, "install").returncode == 0
    assert "sk-secret" in path.read_text()
    shown = run(tmp_path, "config").stdout
    assert "sk-secret" not in shown and "+33611111111" not in shown and "BOT_NAME=Jarvis" in shown


def test_doctor_and_status_answer_in_json(tmp_path):
    assert json.loads(run(tmp_path, "doctor", "--json").stdout)
    run(tmp_path, "install")
    done = run(tmp_path, "doctor", "--json")
    assert done.returncode == 1  # the example names no model and no engine
    assert {"status", "name", "detail"} <= set(json.loads(done.stdout)[0])
    assert json.loads(run(tmp_path, "status", "--json").stdout)["tool"] == "signal-bot"


def test_uninstall_keeps_the_config(tmp_path):
    run(tmp_path, "install")
    assert run(tmp_path, "uninstall").returncode == 0
    assert (tmp_path / ".config/signal-bot/bot.env").exists()
