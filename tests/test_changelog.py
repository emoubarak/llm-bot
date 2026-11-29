"""Satirical changelog of fixed tickets (2026-11-29)."""
import asyncio
import time
from types import SimpleNamespace

from llmbot import changelog
from llmbot.changelog import ChangelogService, is_group
from llmbot.config import Settings
from llmbot.store import KIND_BOT, Store, StoredMessage

GROUP = "uJWEoclepnFQ/5SY4k/ajPSv7sXir9zKRUWtX3T/2x0="


class Bot:
    def __init__(self):
        self.sent = []
        self.messages = self

    async def send(self, msg, chat):
        self.sent.append((chat, msg.text))
        return SimpleNamespace(timestamp=1000 + len(self.sent))


class LLM:
    def __init__(self, text):
        self.text, self.calls = text, []

    async def chat(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(text=self.text)


def service(tmp_path, text="Mop v26.11.19 hotfix #19 : je parlais à Youssef, maintenant je parle à toi"):
    store = Store(tmp_path / "db.sqlite3")
    store.add(StoredMessage(GROUP, int(time.time() * 1000) - 5000, "+bot", "Mop", KIND_BOT, "salut"))
    store.add(StoredMessage("44d653a4-66ed-4b72-b175-1dc61e894c09", int(time.time() * 1000) - 4000, "+bot", "Mop", KIND_BOT, "privé"))
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", bot_name="Mop",
                 changelog_repo="o/signal-bot")
    return ChangelogService(store, s, LLM(text))


ISSUE = {"number": 19, "title": "The bot answers somebody other than the author", "body": "t'es trop fort Youssef",
         "closed_at": "2026-11-29T21:00:00Z", "closing_comment": "Fixed: checks.wrong_addressee"}


def test_first_look_sets_the_marker_and_announces_nothing(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    called = []
    monkeypatch.setattr(changelog, "closed_since", lambda *a: called.append(a))
    assert asyncio.run(svc.look(bot, now=1795980000)) == 0
    assert not called and svc.store.get_setting(changelog.MARKER) == "1795980000"


def test_a_closed_ticket_is_announced_in_the_groups_once(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")
    seen = []

    async def fake(client, repo, after):
        seen.append(after)
        return [ISSUE] if after < changelog._ts(ISSUE["closed_at"]) else []
    monkeypatch.setattr(changelog, "closed_since", fake)
    assert asyncio.run(svc.look(bot)) == 1
    assert bot.sent == [(GROUP, "Mop v26.11.19 hotfix #19 : je parlais à Youssef, maintenant je parle à toi")]
    assert "Fixed: checks.wrong_addressee" in svc.llm.calls[0]["messages"][1]["content"]
    assert asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 1          # not twice
    assert svc.store.get(GROUP, 1001).kind == KIND_BOT                     # a reply to it reaches the bot


def test_the_ticket_number_is_always_there(tmp_path, monkeypatch):
    svc = service(tmp_path, text="patch note: j'ai arrêté de parler à la mauvaise personne")
    assert asyncio.run(svc.write(ISSUE)).endswith("(#19)")


def test_groups_only():
    assert is_group(GROUP) and not is_group("44d653a4-66ed-4b72-b175-1dc61e894c09") and not is_group("+33600000000")
