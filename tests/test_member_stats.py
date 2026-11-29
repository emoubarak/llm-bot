"""Counting who says what in code, searching by author, and the opening tics dropped (2026-11-29)."""
import asyncio
from zoneinfo import ZoneInfo

from llmbot.agent import Agent, AgentRequest, drop_tics, length_class
from llmbot.config import Settings
from llmbot.stats import laughs_in, words_in
from llmbot.store import KIND_BOT, KIND_TEXT, Store, StoredMessage

TZ = ZoneInfo("Europe/Paris")


def settings(**overrides) -> Settings:
    base = {"signal_service": "s", "phone_number": "+33700000000", "openrouter_api_key": "k", "bot_name": "Mop",
            "people": "OT = Tronji = Othman"}
    return Settings(**{**base, **overrides})


def msg(ts, text, author="Karim", name=None, kind=KIND_TEXT):
    return StoredMessage(chat_id="g", ts=ts, author_id=author, author_name=name or author, kind=kind, text=text)


def setup(tmp_path):
    store = Store(tmp_path / "db.sqlite3")
    for i, (author, text) in enumerate([
        ("OT", "patatedinne le retour mdr"), ("OT", "patatedinne encore 🤣🤣"), ("OT", "le mot de la fin"),
        ("Sam Gel", "balle perdue wsh"), ("Sam Gel", "encore une balle perdue"), ("Sam Gel", "balle perdue ptdrrr"),
        ("Sam Gel", "Mop tu fais quoi https://example.com/x"),
    ]):
        store.add(msg(1000 + i, text, author=author))
    store.add(msg(2000, "mdr patatedinne patatedinne", author="+33700000000", name="Mop", kind=KIND_BOT))
    last = msg(3000, "Mop les mots de chacun")
    store.add(last)
    agent = Agent(settings(), store=store, llm=None, registry=None, tz=TZ)
    req = AgentRequest(chat_id="g", chat_name="g", user_id="Karim", thread=[last], window=[], quoted=None,
                       images_remaining=3)
    return agent, req


def run(agent, req, name, args):
    return asyncio.run(agent._run_tool(name, args, req, {}, None))


def test_member_stats_counts_real_words_per_member(tmp_path):
    agent, req = setup(tmp_path)
    out = run(agent, req, "member_stats", {})
    ot = next(l for l in out.splitlines() if l.startswith("OT"))
    sam = next(l for l in out.splitlines() if l.startswith("Sam Gel"))
    assert "patatedinne (2)" in ot and "Laughs:" in ot and "mdr (1)" in ot and "🤣 (2)" in ot
    assert "balle (3)" in sam and "perdue (3)" in sam and '"balle perdue" (3)' in sam and "ptdr (1)" in sam
    assert "4 messages" in sam
    assert "mop" not in out.lower().split("counted")[1].replace("mop les", "")  # the bot's name is no word
    assert "example" not in out and "https" not in out


def test_member_stats_for_one_member_by_nickname(tmp_path):
    agent, req = setup(tmp_path)
    out = run(agent, req, "member_stats", {"member": "tronji"})
    assert "OT:" in out and "Sam Gel" not in out
    assert "No member" in run(agent, req, "member_stats", {"member": "Gérard"})


def test_search_by_author_and_at_word_start(tmp_path):
    agent, req = setup(tmp_path)
    out = run(agent, req, "search_messages", {"query": "", "author": "Sam"})
    assert "balle perdue wsh" in out and "patatedinne" not in out
    # "ot" no longer finds "mot"
    assert run(agent, req, "search_messages", {"query": "ot"}) == "No message matches those words."
    assert "le mot de la fin" in run(agent, req, "search_messages", {"query": "mot"})


def test_words_and_laughs():
    assert words_in("Mop wsh la balle perdue [image: A man smiling]", {"mop"}) == ["wsh", "balle", "perdue"]
    assert laughs_in("mdrrr ptdr hahaha 😂")["mdr"] == 1 and laughs_in("hahaha")["haha"] == 1


def test_drop_tics():
    prev = ["mdr le balcon de merde", "wallah oui"]
    assert drop_tics("mdr ok version condensée", prev) == "ok version condensée"
    assert drop_tics("Mehdiurge, sans conteste : 637 messages", prev) == "Mehdiurge, sans conteste : 637 messages"
    assert drop_tics("Mehdiurge: Mehdiurge: simo (15)", prev) == "Mehdiurge: simo (15)"
    assert drop_tics("wsh c'est cher", prev) == "wsh c'est cher"   # not one of the last openers
    assert drop_tics("Bon appétit", prev + ["bon ok"]) == "Bon appétit"
    assert drop_tics("mdr", prev) == "mdr" and drop_tics("Mdr ?", prev) == "Mdr ?"   # never leaves no word
    assert drop_tics("mdrrr t'es grave", prev) == "t'es grave"
    assert drop_tics("mdr mdr j'étais là", prev) == "j'étais là"


def test_search_finds_a_name_written_in_one_word(tmp_path):
    agent, req = setup(tmp_path)
    agent.store.add(msg(1500, "samgel il est où"))
    assert "samgel il est où" in run(agent, req, "search_messages", {"query": "Sam Gel"})


def test_image_description_with_brackets_is_not_counted():
    assert words_in("vu [image: A logo [BRAND/brand] on a shirt]", set()) == []


def test_question_about_each_member_may_be_long():
    assert length_class("Mop quels sont les mots les plus cité par chaque membre du groupe") == "long"
