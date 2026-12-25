"""Pause while the GPU serves something other than a model."""
import httpx

from llmbot.gpu_pause import CONFIRM_READS, GpuPause
from llmbot.runtime_config import FIELDS

from tests.conftest import LEA, PAUL, Harness, group_message

URL = "http://gpu/api/gpu-busy"


class FakeBot:
    def __init__(self):
        self.sent = []
        self.messages = self

    async def send(self, msg, chat_id):
        self.sent.append((msg.text, chat_id))


def client(state: dict) -> httpx.AsyncClient:
    def handler(request):
        if state.get("down"):
            return httpx.Response(503, json={"error": "x"})
        return httpx.Response(200, json={"busy": state["busy"]})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def ticks(p, bot, c, n):
    for _ in range(n):
        await p.tick(bot, c)


async def test_paused_bot_says_the_pause_message_and_does_not_call_the_model(mocker, tmp_path):
    h = Harness(mocker, tmp_path, gpu_busy_url=URL)
    h.handler.pause.paused = True
    await h.run(group_message(PAUL, "Jarvis t'es la ?"), group_message(LEA, "salut tout le monde"))
    assert h.sent_texts() == ["On a smoke break, back in a bit"]  # only the one addressed to it
    assert h.llm.chat_calls == []


async def test_not_paused_answers_as_usual(mocker, tmp_path):
    h = Harness(mocker, tmp_path, gpu_busy_url=URL)
    await h.run(group_message(PAUL, "Jarvis t'es la ?"))
    assert h.sent_texts() == ["model reply"]


async def test_off_or_without_address_never_pauses(mocker, tmp_path):
    for extra in ({"gpu_pause": False, "gpu_busy_url": URL}, {"gpu_busy_url": ""}):
        h = Harness(mocker, tmp_path, **extra)
        h.handler.pause.paused = True
        await h.run(group_message(PAUL, "Jarvis t'es la ?"))
        assert h.sent_texts() == ["model reply"]


async def test_pause_then_back_message_only_where_it_paused(mocker, tmp_path):
    h = Harness(mocker, tmp_path, gpu_busy_url=URL, gpu_pause=True)
    p, bot, state = h.handler.pause, FakeBot(), {"busy": True}
    c = client(state)
    await ticks(p, bot, c, CONFIRM_READS - 1)
    assert not p.paused  # one read is not enough
    await p.tick(bot, c)
    assert p.paused
    await h.run(group_message(PAUL, "Jarvis ?"))
    state["busy"] = False
    await ticks(p, bot, c, CONFIRM_READS)
    assert not p.paused
    assert [t for t, _ in bot.sent] == ["Ah, that felt good. I am back"] and len(bot.sent) == 1
    await ticks(p, bot, c, 3)
    assert len(bot.sent) == 1  # said once


async def test_nobody_asked_during_the_pause_nothing_said_when_back(mocker, tmp_path):
    h = Harness(mocker, tmp_path, gpu_busy_url=URL)
    p, bot, state = h.handler.pause, FakeBot(), {"busy": True}
    c = client(state)
    await ticks(p, bot, c, CONFIRM_READS)
    state["busy"] = False
    await ticks(p, bot, c, CONFIRM_READS)
    assert not p.paused and bot.sent == []


async def test_a_server_that_does_not_answer_keeps_the_state(mocker, tmp_path):
    h = Harness(mocker, tmp_path, gpu_busy_url=URL)
    p, bot, state = h.handler.pause, FakeBot(), {"busy": True}
    c = client(state)
    await ticks(p, bot, c, CONFIRM_READS)
    state["down"] = True
    await ticks(p, bot, c, 5)
    assert p.paused


async def test_a_short_loan_does_not_flap(mocker, tmp_path):
    h = Harness(mocker, tmp_path, gpu_busy_url=URL)
    p, bot, state = h.handler.pause, FakeBot(), {"busy": True}
    c = client(state)
    await p.tick(bot, c)
    state["busy"] = False
    await ticks(p, bot, c, 3)
    assert not p.paused and bot.sent == []


def test_settings_are_editable_from_the_admin_page():
    assert {"gpu_pause", "gpu_busy_url", "msg_gpu_pause", "msg_gpu_back",
            "msg_gpu_pause_project", "msg_gpu_back_project"} <= set(FIELDS)


async def test_project_group_uses_neutral_gpu_pause_and_system_messages(mocker, tmp_path):
    from tests.conftest import CHAT_ID

    h = Harness(
        mocker, tmp_path,
        gpu_busy_url=URL, gpu_pause=True, deploy_feeds=f"{CHAT_ID}: acme/app",
        msg_gpu_pause="fun slang pause", msg_gpu_back="fun slang back",
        msg_loading="slang loading", msg_rate_limit="slang limit {limit}",
        rate_limit_per_hour=1,
    )
    p, bot, state = h.handler.pause, FakeBot(), {"busy": True}
    c = client(state)
    await ticks(p, bot, c, CONFIRM_READS)
    assert p.paused

    await h.run(group_message(PAUL, "Jarvis t'es la ?"))
    assert h.sent_texts() == ["GPU busy on another task right now, I will post here once I am back."]

    state["busy"] = False
    await ticks(p, bot, c, CONFIRM_READS)
    assert [t for t, _ in bot.sent] == ["GPU is free again, back online (please resend your request if needed)."]

    # Also verify rate-limit in project chat ignores fun slang override
    await h.run(group_message(PAUL, "Jarvis ticket 1"))
    await h.run(group_message(PAUL, "Jarvis ticket 2"))
    assert "Slow down: 1 requests per hour limit reached." in h.sent_texts()[-1]
