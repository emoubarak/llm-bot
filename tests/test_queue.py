"""Several people calling the bot at once on a local model that answers one call at a time."""
import asyncio
import json

import httpx

from llmbot.openrouter import BAND_ANSWER, BAND_BACKGROUND, OpenRouter, Turns, turn_priority

from tests.conftest import CHAT_ID, LEA, PAUL, Harness, bot_quote, group_message

LOCAL_URL = "http://local:8089/v1"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "model": "m"}


async def _take(turns: Turns, priority, log: list, name: str) -> None:
    turn_priority.set(priority)
    async with turns:
        log.append(name)
        await asyncio.sleep(0)


async def test_turns_go_to_the_earliest_request_and_background_last():
    turns, log = Turns(), []
    async with turns:  # someone is being answered: the others wait
        tasks = [asyncio.create_task(_take(turns, p, log, n)) for p, n in [
            ((BAND_BACKGROUND, 0), "photo"), ((BAND_ANSWER, 9), "late request"), ((BAND_ANSWER, 2), "early request")]]
        await asyncio.sleep(0.01)
        assert log == []
    await asyncio.gather(*tasks)
    assert log == ["early request", "late request", "photo"]


async def test_a_cancelled_wait_does_not_block_the_line():
    turns, log = Turns(), []
    async with turns:
        gone = asyncio.create_task(_take(turns, (BAND_ANSWER, 1), log, "gone"))
        stays = asyncio.create_task(_take(turns, (BAND_ANSWER, 2), log, "stays"))
        await asyncio.sleep(0.01)
        gone.cancel()
    await asyncio.wait_for(stays, 1)
    assert log == ["stays"]
    async with turns:  # free again
        pass


async def test_the_local_client_serves_the_earliest_request_first():
    """Among the calls waiting, the one of the earliest request goes first, whatever the order they queued in.
    (Between two steps of a request, while its tool runs, a call already waiting can still take the turn.)"""
    gate, seen = asyncio.Event(), []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"][0]["content"])
        if len(seen) == 1:
            await gate.wait()
        return httpx.Response(200, json=REPLY)

    llm = OpenRouter("", base_url=LOCAL_URL, local=True,
                     client=httpx.AsyncClient(base_url=LOCAL_URL, transport=httpx.MockTransport(handler)))

    async def ask(text, priority):
        turn_priority.set(priority)
        await llm.chat(model="m", messages=[{"role": "user", "content": text}])

    first = asyncio.create_task(ask("first", (BAND_ANSWER, 1)))
    await asyncio.sleep(0.01)
    rest = [asyncio.create_task(ask(t, p)) for t, p in [
        ("photo", (BAND_BACKGROUND, 0)), ("newer", (BAND_ANSWER, 7)), ("older, second step", (BAND_ANSWER, 3))]]
    await asyncio.sleep(0.01)
    gate.set()
    await asyncio.gather(first, *rest)
    assert seen == ["first", "older, second step", "newer", "photo"]


async def test_a_person_who_asks_again_while_waiting_gets_one_answer_to_the_last(mocker, tmp_path):
    h = Harness(mocker, tmp_path)
    h.llm.chat_gate = asyncio.Event()
    await h.run(group_message(PAUL, "Jarvis first question"), drain=False)
    await asyncio.sleep(0.01)  # being answered
    await h.run(group_message(PAUL, "Jarvis second"), group_message(PAUL, "Jarvis third, the real one"), drain=False)
    await asyncio.sleep(0.01)
    h.llm.chat_gate.set()
    await h.handler.drain()

    asked = [[m for m in c["messages"] if m["role"] == "user"][-1]["content"] for c in h.llm.chat_calls]
    asked = [a if isinstance(a, str) else " ".join(p.get("text", "") for p in a) for a in asked]
    assert len(h.llm.chat_calls) == 2
    assert "first question" in asked[0] and "third, the real one" in asked[1]
    every_text = json.dumps(h.llm.chat_calls[1]["messages"], ensure_ascii=False)
    assert "Jarvis second" in every_text  # replaced, not lost
    assert h.sent_texts().count("model reply") == 2


async def test_a_request_far_down_the_line_hears_it_at_once(mocker, tmp_path):
    h = Harness(mocker, tmp_path, local_base_url=LOCAL_URL)
    h.llm.chat_gate = asyncio.Event()
    people = [PAUL, LEA, ("+33633333333", "33333333-3333-3333-3333-333333333333", "Sam"),
              ("+33644444444", "44444444-4444-4444-4444-444444444444", "Ines")]
    for p in people:
        await h.run(group_message(p, f"Jarvis a question from {p[2]}"), drain=False)
    await asyncio.sleep(0.01)
    assert h.sent_texts() == ["3 requests before this one."]  # only the fourth one, before any answer
    h.llm.chat_gate.set()
    await h.handler.drain()
    assert h.sent_texts().count("model reply") == 4


async def test_no_line_notice_on_openrouter(mocker, tmp_path):
    h = Harness(mocker, tmp_path)
    h.llm.chat_gate = asyncio.Event()
    for i, p in enumerate([PAUL, LEA, ("+33633333333", "33333333-3333-3333-3333-333333333333", "Sam"),
                           ("+33644444444", "44444444-4444-4444-4444-444444444444", "Ines")]):
        await h.run(group_message(p, f"Jarvis question {i}"), drain=False)
    await asyncio.sleep(0.01)
    h.llm.chat_gate.set()
    await h.handler.drain()
    assert not any("before this one" in t for t in h.sent_texts())


async def test_requests_replaced_are_not_counted_in_the_line(mocker, tmp_path):
    h = Harness(mocker, tmp_path, local_base_url=LOCAL_URL)
    h.llm.chat_gate = asyncio.Event()
    await h.run(group_message(PAUL, "Jarvis one"), drain=False)
    await asyncio.sleep(0.01)
    await h.run(*[group_message(PAUL, f"Jarvis again {i}") for i in range(4)], drain=False)
    await h.run(group_message(LEA, "Jarvis my turn"), drain=False)
    await asyncio.sleep(0.01)
    assert h.sent_texts() == []  # before Lea: Paul's answer and his one waiting request, under the threshold
    h.llm.chat_gate.set()
    await h.handler.drain()
    assert len(h.llm.chat_calls) == 3


async def test_a_replaced_request_reaches_the_model_even_when_the_last_one_quotes_the_bot(mocker, tmp_path):
    h = Harness(mocker, tmp_path)
    await h.run(group_message(PAUL, "Jarvis hello"))
    bot_ts = h.bot_timestamps(CHAT_ID)[-1]
    h.llm.chat_gate = asyncio.Event()
    await h.run(group_message(PAUL, "Jarvis are you busy?"), drain=False)
    await asyncio.sleep(0.01)  # being answered
    await h.run(group_message(PAUL, "Jarvis capital of Peru"), drain=False)
    await h.run(group_message(PAUL, "and this", quote=bot_quote(bot_ts, "model reply")), drain=False)
    await asyncio.sleep(0.01)
    h.llm.chat_gate.set()
    await h.handler.drain()
    assert len(h.llm.chat_calls) == 3  # hello, busy, then the last one with the replaced one
    assert "capital of Peru" in json.dumps(h.llm.chat_calls[-1]["messages"], ensure_ascii=False)
