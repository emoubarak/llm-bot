"""Ticket #16 : l'unité lit le fichier de réglages à un emplacement générique.

Vérifie : le chemin générique dans la Quadlet, la fin de l'exception du pre-push, et la doc du README
(nouvel emplacement + migration).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_LINE = "EnvironmentFile=%h/.config/signal-bot/bot.env"


def test_container_uses_generic_env_path():
    text = (ROOT / "deploy" / "local" / "signal-bot.container").read_text(encoding="utf-8")
    env_lines = [l for l in text.splitlines() if l.startswith("EnvironmentFile=")]
    assert env_lines == [ENV_LINE]


def test_public_allow_no_longer_excepts_that_line():
    text = (ROOT / ".public-allow").read_text(encoding="utf-8")
    exceptions = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    assert not any("EnvironmentFile" in l for l in exceptions)


def test_readme_documents_new_location_and_migration():
    text = (ROOT / "deploy" / "local" / "README.md").read_text(encoding="utf-8")
    assert "~/.config/signal-bot/bot.env" in text
    assert "journalctl" in text  # la migration se vérifie après un passage du minuteur
