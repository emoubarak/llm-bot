"""Regression tests from the 2026-12-15 audit: backbone against insults, identity/alias unification,
history continuity during reply chains, reply quote snippets, StopTypingError safety, and text-only models."""
from __future__ import annotations

from dataclasses import replace

import httpx
import pytest
from signalbot.test_utils.chat_testing import _new_timestamp

from llmbot import checks
from llmbot.openrouter import OpenRouter
from tests.conftest import (
    CHAT_ID, LEA, PAUL, Harness, bot_quote, group_message, image_attachment, quote_of,
)


# ── backbone / anti-submission ───────────────────────────────────────────────

def test_backed_down_catches_real_submissions_and_leaves_normal_replies_alone():
    assert checks.backed_down("ok désolé jme contrôle", "Je t’ai pas parlé jarvis calme toi")
    assert checks.backed_down("ok d'accord j'économise ma gueule", "Ferme ta grande gueule")
    assert checks.backed_down("wsh t'es dur avec moi", "NUUUUUUUUUUL")
    assert checks.backed_down("désolé j'ai pas le bouton", "Fdp tu sers à quoi fdp")
    assert not checks.backed_down("t'as qu'à apprendre à utiliser Signal frr", "Je t’ai pas parlé jarvis calme toi")
    assert not checks.backed_down("désolé j'ai raté ça", "jarvis tu peux résumer hier ?")
    assert not checks.backed_down("désolé, le serveur a crash", "Useless bot")
    assert not checks.backed_down("sorry, error on server", "Useless bot")
    assert not checks.backed_down("désolé pour toi frr, c'est pas grave",
                                  "Jarvis le film d'hier est claqué et le match était nul")


async def test_backed_down_reply_is_sent_back_once_to_clap_back(harness: Harness):
    harness.llm.script = ["ok désolé jme contrôle", "tu réponds à mon message et tu me dis calme toi, réveille-toi"]
    await harness.run(group_message(PAUL, "Je t'ai pas parlé jarvis calme toi"))
    assert harness.sent_texts() == ["tu réponds à mon message et tu me dis calme toi, réveille-toi"]
    assert "apologized or backed down" in harness.llm.chat_calls[-1]["messages"][-1]["content"]


# ── identity & canonical names ───────────────────────────────────────────────

def test_self_as_third_person_catches_author_alias_in_third_person():
    mine = {"El Patron", "Arthurge", "Arthur", "Artie"}
    assert checks.self_as_third_person("jtaime aussi mais j'vas pas dire ça à arthur en face", mine,
                                       "Jarvis jtaime trop") == "Arthur"
    assert checks.self_as_third_person("Arthurge a raison sur ce point", mine, "Pas besoin frr") == "Arthurge"
    # allowed when asking for a ranking or summary, or when the request already names them
    assert checks.self_as_third_person("1. Arthur: trop chaud", mine, "Jarvis classement du groupe") is None
    assert checks.self_as_third_person("Tout commence avec Arthurge qui dit ça", mine,
                                       "Jarvis résume l'histoire depuis le début") is None
    assert checks.self_as_third_person("voilà pour Arthur", mine, "Jarvis dessine Arthur") is None
    # imperative "Arthur va dormir" is 2nd person, not 3rd person
    assert checks.self_as_third_person("Arthur va dormir frr", mine, "Jarvis j'ai sommeil") is None


async def test_self_as_third_person_is_sent_back_and_aliases_appear_in_speaker_note(harness: Harness):
    old_paul = (PAUL[0], PAUL[1], "Arthurge")
    new_paul = (PAUL[0], PAUL[1], "El Patron")
    await harness.run(group_message(old_paul, "salut les gars"))
    harness.handler.agent.settings = replace(
        harness.handler.agent.settings,
        people="El Patron = Arthurge = Arthur = Artie",
    )
    harness.llm.script = [
        "wallah jtaime aussi mais j'vas pas dire ça à arthur en face",
        "wallah jtaime aussi gros, arrête de faire ton sensible",
    ]
    await harness.run(group_message(new_paul, "jarvis jtaime trop"))
    assert harness.sent_texts() == ["wallah jtaime aussi gros, arrête de faire ton sensible"]
    system = harness.llm.chat_calls[0]["messages"][0]["content"]
    # old message from Arthurge is shown under the member's current canonical name
    assert "El Patron: salut les gars" in system
    assert "Arthurge: salut les gars" not in system
    # unified who-is-who line merges earlier display names and aliases
    assert "El Patron (earlier display names: Arthurge; also called: Arthur, Artie)" in system
    # speaker note names the author's aliases directly
    first_user = harness.llm.chat_calls[0]["messages"][1]["content"][0]["text"]
    assert "Written by El Patron (same person as:" in first_user and "Arthur" in first_user


# ── history continuity & reply snippets ──────────────────────────────────────

async def test_window_keeps_group_messages_posted_during_a_reply_chain(harness: Harness):
    harness.llm.answer = "première réponse"
    await harness.run(group_message(PAUL, "jarvis commence"))
    bot_ts = harness.bot_timestamps(CHAT_ID)[-1]
    # Lea posts in the group while Paul is in a reply chain with the bot
    await harness.run(group_message(LEA, "entre temps j'ai ramené les pizzas"))
    harness.llm.answer = "vu les pizzas"
    await harness.run(group_message(PAUL, "et maintenant ?", quote=bot_quote(bot_ts, "première réponse")))
    system = harness.llm.last_system()
    assert "Lea: entre temps j'ai ramené les pizzas" in system


async def test_non_adjacent_reply_in_window_includes_quoted_snippet(harness: Harness):
    ts1 = _new_timestamp()
    await harness.run(
        group_message(PAUL, "j'ai mal au crâne avec ses romans", ts=ts1),
        group_message(LEA, "on mange quoi ce soir ?"),
        group_message(LEA, "guéris le stp", quote=quote_of(PAUL, ts1, "j'ai mal au crâne avec ses romans")),
        group_message(PAUL, "jarvis tu suis ?"),
    )
    system = harness.llm.last_system()
    assert 'Lea (replying to Paul: "j\'ai mal au crâne avec ses romans"): guéris le stp' in system


async def test_fake_generated_image_text_is_rejected_and_nudged(harness: Harness):
    harness.llm.script = [
        "[generated image] voilà ton chat",
        {"name": "generate_image", "arguments": {"prompt": "a funny cat"}},
        "voilà ton chat",
    ]
    await harness.run(group_message(PAUL, "jarvis fais un dessin de chat"))
    assert len(harness.llm.image_calls) == 1
    assert harness.sent_texts() == ["voilà ton chat"]


# ── production stability fixes ───────────────────────────────────────────────

async def test_stop_typing_error_does_not_drop_the_reply(harness: Harness, mocker):
    mocker.patch.object(harness.bot.messages, "stop_typing", side_effect=RuntimeError("400 Bad Request"))
    mocker.patch.object(harness.bot.messages, "start_typing", side_effect=RuntimeError("400 Bad Request"))
    harness.llm.answer = "toujours debout"
    await harness.run(group_message(PAUL, "jarvis t'es là ?"))
    assert harness.sent_texts() == ["toujours debout"]


async def test_model_supports_vision_reads_local_llama_swap_modalities():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "local-model", "meta": {"llamaswap": {"type": "selector", "targets": ["qwen4-text", "qwen4-vl"]}}},
                {"id": "qwen4-text", "architecture": {"input_modalities": ["text"]},
                 "meta": {"llamaswap": {"type": "model", "upstream": "llama-server"}}, "status": {"value": "loaded"}},
                {"id": "qwen4-vl", "architecture": {"input_modalities": ["text", "image"]}, "status": {"value": "unloaded"}},
                # llama-swap's defaultProber reports ["text"] for openai-compatible backends (e.g. Strata) without probing vision
                {"id": "strata-unconfigured", "architecture": {"input_modalities": ["text"]},
                 "meta": {"llamaswap": {"type": "model", "upstream": "openai-compatible"}}, "status": {"value": "loaded"}},
            ]})
        return httpx.Response(404)

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8089/v1", transport=httpx.MockTransport(handler))
    llm = OpenRouter("", base_url="http://127.0.0.1:8089/v1", local=True, client=client)
    assert await llm.model_supports_vision("local-model") is False
    assert await llm.model_supports_vision("qwen4-vl") is True
    assert await llm.model_supports_vision("strata-unconfigured") is True
    assert await llm.model_supports_vision("unknown-model") is True
    await llm.close()


async def test_reply_ref_never_leaks_a_message_from_before_clear(mocker, tmp_path):
    h = Harness(mocker, tmp_path, owner_number=PAUL[0])
    secret_ts = _new_timestamp()
    await h.run(group_message(PAUL, "SECRET_BEFORE_CLEAR_42", ts=secret_ts))
    await h.run(group_message(PAUL, "/clear"))
    await h.run(group_message(LEA, "jarvis tu vois quoi ?", quote=quote_of(PAUL, secret_ts, "SECRET_BEFORE_CLEAR_42")))
    payload = str(h.llm.chat_calls[-1]["messages"])
    assert "SECRET_BEFORE_CLEAR_42" not in payload


async def test_text_only_model_skips_image_parts_and_describe(mocker, tmp_path):
    h = Harness(mocker, tmp_path, local_base_url="http://127.0.0.1:8089/v1", chat_model="local-model",
                describe_images=True)
    h.llm.model_loaded = mocker.AsyncMock(return_value=True)
    h.llm.model_supports_vision = mocker.AsyncMock(return_value=False)
    h.llm.answer = "vu"
    await h.run(group_message(PAUL, "jarvis regarde", attachments=[image_attachment()]))
    # only one chat call (no describe call, no 400 retry) and no image_url part sent
    assert len(h.llm.chat_calls) == 1
    parts = h.llm.chat_calls[0]["messages"][-1]["content"]
    assert all(p.get("type") != "image_url" for p in parts)
