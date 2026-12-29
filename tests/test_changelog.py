"""Satirical changelog of fixed tickets (2026-11-29)."""
import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

from llmbot import changelog, deploys
from llmbot.changelog import ChangelogService, is_group
from llmbot.config import Settings
from llmbot.store import KIND_BOT, Store, StoredMessage

GROUP = "aGVsbG9ncm91cGlkZm9ydGVzdHM/AAAAAAAAAAAAAA="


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


def service(tmp_path, text="Mop v26.11.19 hotfix #19 : je parlais à Victor, maintenant je parle à toi"):
    store = Store(tmp_path / "db.sqlite3")
    store.add(StoredMessage(GROUP, int(time.time() * 1000) - 5000, "+bot", "Mop", KIND_BOT, "salut"))
    store.add(StoredMessage("00000000-1111-4222-8333-444444444444", int(time.time() * 1000) - 4000, "+bot", "Mop", KIND_BOT, "privé"))
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", bot_name="Mop",
                 changelog_repo="o/llm-bot")
    return ChangelogService(store, s, LLM(text))


ISSUE = {"number": 19, "title": "The bot answers somebody other than the author", "body": "t'es trop fort Victor",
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
    assert bot.sent == [(GROUP, "Mop v26.11.19 hotfix #19 : je parlais à Victor, maintenant je parle à toi\n"
                                 "https://github.com/o/llm-bot/issues/19")]
    assert "Fixed: checks.wrong_addressee" in svc.llm.calls[0]["messages"][1]["content"]
    assert asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 1          # not twice
    assert svc.store.get(GROUP, 1001).kind == KIND_BOT                     # a reply to it reaches the bot


def test_the_ticket_number_is_always_there(tmp_path, monkeypatch):
    svc = service(tmp_path, text="patch note: j'ai arrêté de parler à la mauvaise personne")
    assert asyncio.run(svc.write(ISSUE)).endswith("(#19)\nhttps://github.com/o/llm-bot/issues/19")


def test_the_closed_ticket_link_is_in_the_message(tmp_path, monkeypatch):
    svc = service(tmp_path, text="hotfix #19 : je parle enfin à la bonne personne")
    # the API's html_url wins (it survives a repository rename)
    renamed = {**ISSUE, "html_url": "https://github.com/mahdidaemon/llm-bot/issues/19"}
    assert asyncio.run(svc.write(renamed)).endswith("\nhttps://github.com/mahdidaemon/llm-bot/issues/19")
    # a model that already wrote the link does not get it twice
    svc.llm.text = "hotfix #19 : voir https://github.com/o/llm-bot/issues/19"
    assert asyncio.run(svc.write(ISSUE)).count("https://github.com/o/llm-bot/issues/19") == 1


def test_groups_only():
    assert is_group(GROUP) and not is_group("00000000-1111-4222-8333-444444444444") and not is_group("+33600000000")


def test_a_ticket_the_model_could_not_write_is_tried_again(tmp_path, monkeypatch):
    svc, bot = service(tmp_path, text=""), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")

    async def fake(client, repo, after):
        return [ISSUE] if after < changelog._ts(ISSUE["closed_at"]) else []
    monkeypatch.setattr(changelog, "closed_since", fake)
    assert asyncio.run(svc.look(bot)) == 0 and svc.store.get_setting(changelog.MARKER) == "1795980000"
    svc.llm.text = "hotfix #19 : je parle enfin à la bonne personne"
    assert asyncio.run(svc.look(bot)) == 1


def tickets(monkeypatch, *issues):
    async def fake(client, repo, after):
        return [i for i in issues if changelog._ts(i["closed_at"]) > after]
    monkeypatch.setattr(changelog, "closed_since", fake)


def test_failed_delivery_is_retried_before_later_tickets(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")
    tickets(monkeypatch, ISSUE, {**ISSUE, "number": 20, "closed_at": "2026-11-29T21:00:01Z"})

    async def offline(msg, chat):
        raise ConnectionError("Signal offline")

    with monkeypatch.context() as outage:
        outage.setattr(bot, "send", offline)
        assert asyncio.run(svc.look(bot)) == 0
    assert svc.store.get_setting(changelog.MARKER) == "1795980000"
    assert not svc.store.get_setting(changelog.ANNOUNCED)
    assert len(svc.llm.calls) == 1
    assert asyncio.run(svc.look(bot)) == 2
    assert svc.store.get_setting(changelog.ANNOUNCED) == "19 20"
    assert asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 2


def test_a_failed_ticket_with_the_same_close_time_is_still_retried(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")
    tickets(monkeypatch, ISSUE, {**ISSUE, "number": 20})

    async def fail_second(msg, chat):
        if "#20" in msg.text:
            raise ConnectionError("Signal offline")
        return await Bot.send(bot, msg, chat)

    with monkeypatch.context() as outage:
        outage.setattr(bot, "send", fail_second)
        assert asyncio.run(svc.look(bot)) == 1
    assert svc.store.get_setting(changelog.ANNOUNCED) == "19"
    assert asyncio.run(svc.look(bot)) == 1
    assert len(bot.sent) == 2 and "#20" in bot.sent[-1][1]


def test_partial_delivery_does_not_repeat_a_successful_post(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.settings = replace(svc.settings, changelog_chats=[GROUP, "other"])
    svc.store.set_setting(changelog.MARKER, "1795980000")
    tickets(monkeypatch, ISSUE)

    async def partial(msg, chat):
        if chat == "other":
            raise ConnectionError("unreachable group")
        return await Bot.send(bot, msg, chat)

    monkeypatch.setattr(bot, "send", partial)
    assert asyncio.run(svc.look(bot)) == 1
    assert asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 1


def test_no_groups_does_not_count_a_post_or_build_a_backlog(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")
    tickets(monkeypatch, ISSUE)
    deploys.note_waiting(svc.store, "changelog:#19")
    with monkeypatch.context() as empty:
        empty.setattr(svc, "targets", lambda groups: [])
        assert asyncio.run(svc.look(bot)) == 0
    assert not svc.llm.calls and not svc.store.get_setting(changelog.ANNOUNCED)
    assert not deploys.pending_notes(svc.store)
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent


def test_a_renamed_repository_redirect_is_followed(tmp_path, monkeypatch):
    """GitHub answers 301 for the old repo name after a rename (#35): the look must follow it, not fail."""
    import httpx

    svc, bot = service(tmp_path), Bot()
    svc.settings = replace(svc.settings, changelog_repo="emoubarak/signal-bot")   # old owner and old repo name
    svc.store.set_setting(changelog.MARKER, "1795980000")
    seen = []

    def handler(request):
        seen.append(str(request.url.path))
        if request.url.path == "/repos/emoubarak/signal-bot/issues":
            return httpx.Response(301, headers={"Location": "https://api.github.com/repos/mahdidaemon/llm-bot/issues"})
        assert request.url.path == "/repos/mahdidaemon/llm-bot/issues"
        return httpx.Response(200, json=[])

    real = httpx.AsyncClient

    def factory(**kw):
        return real(transport=httpx.MockTransport(handler), **kw)
    monkeypatch.setattr(httpx, "AsyncClient", factory)
    assert asyncio.run(svc.look(bot)) == 0
    assert seen == ["/repos/emoubarak/signal-bot/issues", "/repos/mahdidaemon/llm-bot/issues"]


def test_a_ticket_waits_while_the_gpu_is_busy_without_calling_the_model(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")

    async def fake(client, repo, after):
        return [ISSUE] if after < changelog._ts(ISSUE["closed_at"]) else []
    monkeypatch.setattr(changelog, "closed_since", fake)
    svc.gpu_pause = SimpleNamespace(paused=True)
    assert asyncio.run(svc.look(bot)) == 0 and svc.llm.calls == []          # no local model call at all
    assert svc.store.get_setting(changelog.MARKER) == "1795980000"          # retried at the next look
    assert [n["note"] for n in deploys.pending_notes(svc.store)] == ["changelog:#19"]
    svc.gpu_pause.paused = False
    assert asyncio.run(svc.look(bot)) == 1 and deploys.pending_notes(svc.store) == []


def test_a_ticket_closed_twice_is_told_once(tmp_path, monkeypatch):
    svc, bot = service(tmp_path), Bot()
    svc.store.set_setting(changelog.MARKER, "1795980000")
    again = {**ISSUE, "closed_at": "2026-11-29T22:00:00Z"}
    batches = [[ISSUE], [again], []]

    async def fake(client, repo, after):
        return batches.pop(0)
    monkeypatch.setattr(changelog, "closed_since", fake)
    assert asyncio.run(svc.look(bot)) == 1 and asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 1
