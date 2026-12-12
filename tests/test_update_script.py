"""Ticket #30 : deploy/local/update.sh rejoué sur un vrai dépôt git, avec de faux podman, systemctl et journalctl."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "local" / "update.sh"
UNIT = "deploy/local/signal-bot.container"
pytestmark = pytest.mark.skipif(not shutil.which("flock"), reason="flock missing")

# Le faux systemd ne lit l'unité installée qu'au daemon-reload, comme le vrai, et le bot ne démarre que si le fichier
# de réglages de l'unité chargée existe et que le commit en place n'est pas cassé.
SYSTEMCTL = r"""#!/bin/bash
echo "systemctl $2" >> "$HOME/calls"
case "$2" in
  daemon-reload) cp "$HOME/.config/containers/systemd/signal-bot.container" "$HOME/loaded" ;;
  restart)
    f=$(sed -n 's/^EnvironmentFile=//p' "$HOME/loaded" | sed "s|%h|$HOME|")
    if [ -r "$f" ] && ! [ -e "$SIGNAL_BOT_SRC/broken" ]; then echo active; else echo failed; fi > "$HOME/state" ;;
  is-active) cat "$HOME/state" ;;
  show) echo 0 ;;
esac
"""


class Deployment:
    def __init__(self, tmp):
        self.home, self.work, self.src = tmp / "home", tmp / "work", tmp / "src"
        bin_ = tmp / "bin"
        for d in (self.home / ".config/containers/systemd", self.work, bin_):
            d.mkdir(parents=True)
        for name, body in {"systemctl": SYSTEMCTL,
                           "podman": '#!/bin/bash\necho "podman $1" >> "$HOME/calls"\n',
                           "journalctl": "#!/bin/bash\necho unit-journal\n"}.items():
            (bin_ / name).write_text(body)
            (bin_ / name).chmod(0o755)
        self.env = {"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(self.home), "SIGNAL_BOT_SRC": str(self.src),
                    "SIGNAL_BOT_LOCK": str(tmp / "lock"), "SIGNAL_BOT_WAIT": "0", "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                    "GIT_COMMITTER_EMAIL": "t@t"}
        self.git("init", "-q", "-b", "main")
        (self.home / "old.env").write_text("A=1")
        self.first = self.commit("old.env")
        self.git("clone", "-q", str(self.work), str(self.src))
        self.installed = self.home / ".config/containers/systemd/signal-bot.container"
        self.installed.symlink_to(self.src / UNIT)
        shutil.copy(self.installed, self.home / "loaded")
        (self.home / "state").write_text("active\n")

    def git(self, *args, cwd=None):
        return subprocess.run(["git", *args], cwd=cwd or self.work, env=self.env, check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, env_file, broken=False):
        (self.work / UNIT).parent.mkdir(parents=True, exist_ok=True)
        (self.work / UNIT).write_text(f"[Container]\nEnvironmentFile=%h/{env_file}\n")
        if broken:
            (self.work / "broken").write_text("x")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "c")
        return self.git("rev-parse", "HEAD")

    def update(self):
        (self.home / "calls").write_text("")
        r = subprocess.run(["bash", str(SCRIPT)], env=self.env, capture_output=True, text=True, timeout=30)
        return r.returncode, r.stdout + r.stderr, (self.home / "calls").read_text().split("\n")

    @property
    def head(self):
        return self.git("rev-parse", "HEAD", cwd=self.src)

    @property
    def state(self):
        return (self.home / "state").read_text().strip()


@pytest.fixture
def dep(tmp_path):
    return Deployment(tmp_path)


def test_normal_deploy_loads_the_new_unit(dep):
    (dep.home / "new.env").write_text("A=1")
    new = dep.commit("new.env")
    code, out, calls = dep.update()
    assert code == 0 and out.strip().endswith("ok")
    assert dep.head == new and dep.state == "active"
    assert "new.env" in (dep.home / "loaded").read_text()
    assert calls.index("systemctl daemon-reload") < calls.index("systemctl restart")


def test_missing_settings_file_leaves_the_bot_alone_then_deploys_once_moved(dep):
    new = dep.commit("conf/new.env")
    for _ in range(2):      # chaque passage réessaie : ni merge ni .failed
        code, out, calls = dep.update()
        assert code == 1 and "settings file missing" in out
        assert dep.head == dep.first and not (dep.src / ".failed").exists()
        assert not {"podman build", "systemctl restart", "systemctl daemon-reload"} & set(calls)
        assert dep.state == "active"
    # les commandes affichées suffisent, telles quelles
    for line in out.splitlines():
        if line.startswith("Run: "):
            subprocess.run(["bash", "-c", line[5:]], check=True, env=dep.env)
    code, out, _ = dep.update()
    assert code == 0 and dep.head == new and dep.state == "active"
    assert (dep.home / "old.env").read_text() == "A=1"


def test_installed_copy_is_the_one_checked(dep):
    dep.installed.unlink()
    shutil.copy(dep.src / UNIT, dep.installed)
    new = dep.commit("conf/new.env")    # la copie installée lit toujours old.env
    assert dep.update()[0] == 0 and dep.head == new


def test_broken_version_rolls_back(dep):
    (dep.home / "new.env").write_text("A=1")
    new = dep.commit("new.env", broken=True)
    code, out, calls = dep.update()
    assert code == 1 and "does not stay up, back to" in out and "| unit-journal" in out
    assert "rollback ok" in out.strip().splitlines()[-1]
    assert dep.head == dep.first and dep.state == "active"
    assert "old.env" in (dep.home / "loaded").read_text()
    assert (dep.src / ".failed").read_text().strip() == new
    assert calls.count("systemctl daemon-reload") == 2


def test_failed_rollback_is_said_last(dep):
    (dep.home / "new.env").write_text("A=1")
    dep.commit("new.env", broken=True)
    (dep.home / "old.env").unlink()
    code, out, _ = dep.update()
    assert code == 1 and dep.state == "failed"
    assert "THE BOT IS DOWN" in out.strip().splitlines()[-1]
