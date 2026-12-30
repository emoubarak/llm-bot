"""WhatsApp project chats: the bot reads the (whatsapp) feeds, answers when called and keeps the group's repo tools."""
import asyncio
import time

from llmbot import deploys, whatsapp
from llmbot.config import Settings
from llmbot.handler import LLMHandler
from llmbot.personas import Registry
from llmbot.store import Store
from llmbot.whatsapp_chat import WhatsAppChats
from tests.conftest import FakeLLM

WA_CHAT = "Crew"
WA_CHAT_ID = deploys.WA_PREFIX + WA_CHAT
BOT = "+33745154734"
OWNER = "+33628508830"


def raw_msg(ident, *, t, text, author_id="22222222222222@lid", author_name="Paul",
            phone="33628508830", from_me=False, mention_bot=False):
    return {
        "id": ident, "t": t, "ts": t * 1000 + 1, "from_me": from_me, "type": "chat",
        "text": text, "author_id": author_id, "author_name": author_name, "author_phone": phone,
        "mentions": [], "mention_bot": mention_bot, "quote": None,
    }


def make(tmp_path, monkeypatch):
    settings = Settings(
        signal_service="s", phone_number=BOT, openrouter_api_key="k", bot_name="Mop",
        data_dir=tmp_path, chat_model="test/chat", owner_number=OWNER,
        deploy_feeds="Crew: crewco/market (whatsapp)",
    )
    store = Store(":memory:")
    llm = FakeLLM(answer="C'est fait.")
    handler = LLMHandler(settings, store, llm, Registry.load(None))
    svc = WhatsAppChats(store, settings, handler)
    sent = []

    async def fake_send(chat, text, cdp, account=""):
        sent.append((chat, text))

    monkeypatch.setattr(whatsapp, "send", fake_send)
    return settings, store, llm, handler, svc, sent


def test_a_whatsapp_feed_chat_is_a_project_chat():
    settings = Settings(
        signal_service="s", phone_number=BOT, openrouter_api_key="k", bot_name="Mop",
        deploy_feeds="Crew: crewco/market (whatsapp)\nTeam: acme/app",
    )
    assert deploys.repos_for_chat(None, settings, WA_CHAT_ID, WA_CHAT) == ["crewco/market"]
    assert deploys.repos_for_chat(None, settings, WA_CHAT_ID, "Team") == ["crewco/market"]
    assert deploys.repos_for_chat(None, settings, "other", "Team") == ["acme/app"]


def test_first_look_imports_history_and_answers_no_old_request(tmp_path, monkeypatch):
    _settings, store, llm, handler, svc, sent = make(tmp_path, monkeypatch)
    now = int(time.time())
    history = [
        raw_msg("W1", t=now - 80, text="Bug en arabe quand j'enregistre le profil",
                author_id="11111111111111@lid", author_name="Lea", phone="33611111111"),
        raw_msg("M1", t=now - 70, text="@bot crée le ticket", mention_bot=True),
    ]

    async def fake_recent(chat, count=30, cdp="", account=""):
        return history

    monkeypatch.setattr(whatsapp, "recent", fake_recent)

    async def go():
        await svc.poll()
        await handler.drain()

    asyncio.run(go())
    assert sent == []                                     # old request not answered
    assert store.get(WA_CHAT_ID, history[0]["ts"]).text.startswith("Bug en arabe")
    assert store.get(WA_CHAT_ID, history[1]["ts"]).author_name == "Paul"


def test_a_new_message_calling_the_bot_gets_an_answer_in_whatsapp(tmp_path, monkeypatch):
    _settings, store, llm, handler, svc, sent = make(tmp_path, monkeypatch)
    now = int(time.time())
    history = [
        raw_msg("W1", t=now - 80, text="Bug en arabe quand j'enregistre le profil",
                author_id="11111111111111@lid", author_name="Lea", phone="33611111111"),
    ]
    state = {"msgs": history}

    async def fake_recent(chat, count=30, cdp="", account=""):
        return state["msgs"]

    monkeypatch.setattr(whatsapp, "recent", fake_recent)

    async def go(msgs):
        state["msgs"] = msgs
        await svc.poll()
        await handler.drain()

    asyncio.run(go(history))
    assert sent == []

    state["msgs"] = [*history, raw_msg("M1", t=now - 10, text="@bot crée le ticket", mention_bot=True)]
    # the new message is from the owner: ticks the owner flag, knows the group's repo
    asyncio.run(go(state["msgs"]))
    assert sent == [(WA_CHAT, "C'est fait.")]
    system = llm.chat_calls[-1]["messages"][0]["content"]
    assert "crewco/market" in system and "create_issue" in system
    assert any(m.author_name == "Mop" and m.kind == "bot" for m in store.recent(WA_CHAT_ID, 10))


def test_a_message_not_calling_the_bot_is_stored_but_not_answered(tmp_path, monkeypatch):
    _settings, store, llm, handler, svc, sent = make(tmp_path, monkeypatch)
    now = int(time.time())
    history = []
    state = {"msgs": history}

    async def fake_recent(chat, count=30, cdp="", account=""):
        return state["msgs"]

    monkeypatch.setattr(whatsapp, "recent", fake_recent)

    async def go(msgs):
        state["msgs"] = msgs
        await svc.poll()
        await handler.drain()

    asyncio.run(go([]))
    msg = raw_msg("W2", t=now - 5, text="Holà petit bug", author_id="11111111111111@lid",
                  author_name="Lea", phone="33611111111")
    asyncio.run(go([msg]))
    assert sent == [] and not llm.chat_calls
    assert store.get(WA_CHAT_ID, msg["ts"]).text == "Holà petit bug"
