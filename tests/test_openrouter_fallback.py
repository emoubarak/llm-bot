"""OpenRouter fallback when the local chat model is unavailable (GPU paused or server down)."""
from __future__ import annotations

import json
from zoneinfo import ZoneInfo

import httpx
import pytest

from llmbot.admin import AdminService
from llmbot.agent import Agent, AgentRequest
from llmbot.config import LiveSettings, Settings
from llmbot.gpu_pause import CONFIRM_READS
from llmbot.openrouter import BASE_URL, OpenRouter, OpenRouterError
from llmbot.personas import Registry
from llmbot.store import KIND_TEXT, Store, StoredMessage
from tests.conftest import CHAT_ID, LEA, PAUL, Harness, group_message
from tests.test_admin import TOKEN
from tests.test_gpu_pause import FakeBot, client as gpu_client, ticks

LOCAL_URL = "http://127.0.0.1:8089/v1"


def test_settings_fallback_flag_and_client_arguments():
    off = Settings.from_env({"SIGNAL_SERVICE": "s", "PHONE_NUMBER": "+1", "LOCAL_BASE_URL": LOCAL_URL,
                             "OPENROUTER_API_KEY": "k", "CHAT_MODEL": "local-model"})
    assert not off.fallback_enabled
    assert "fallback_model" not in off.client_arguments()

    on = Settings.from_env({
        "SIGNAL_SERVICE": "s", "PHONE_NUMBER": "+1", "LOCAL_BASE_URL": LOCAL_URL,
        "OPENROUTER_API_KEY": "k", "CHAT_MODEL": "local-model",
        "OPENROUTER_FALLBACK": "true", "FALLBACK_MODEL": "meta/muse-ember-1.1",
    })
    assert on.fallback_enabled
    assert on.client_arguments()["fallback_model"] == "meta/muse-ember-1.1"


async def test_local_unavailable_falls_back_in_agent_only_and_handles_truncation():
    local_calls: list[dict] = []
    fb_calls: list[dict] = []

    async def local_handler(request: httpx.Request) -> httpx.Response:
        local_calls.append(json.loads(request.content))
        return httpx.Response(500, json={"error": {"message": "server crashed"}})

    async def fb_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        fb_calls.append(body)
        finish = "length" if len(fb_calls) == 1 else "stop"
        return httpx.Response(200, json={
            "model": "meta/muse-ember-1.1",
            "choices": [{"message": {"role": "assistant", "content": "answer"}, "finish_reason": finish}],
            "usage": {"cost": 0.0002},
        })

    llm = OpenRouter(
        "or-key", base_url=LOCAL_URL, local=True, fallback_model="meta/muse-ember-1.1",
        client=httpx.AsyncClient(base_url=LOCAL_URL, transport=httpx.MockTransport(local_handler)),
        fallback_client=httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(fb_handler)),
    )

    # Background callers (chat_fallback unset) do not silently spend OpenRouter
    with pytest.raises(OpenRouterError):
        await llm.chat(model="local-model", messages=[{"role": "user", "content": "bg"}])
    assert len(local_calls) == 1 and fb_calls == []

    # Interactive Agent turn falls back seamlessly, uses OpenRouter fields, and retries truncation on fallback
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="or-key",
                 local_base_url=LOCAL_URL, chat_model="local-model",
                 openrouter_fallback=True, fallback_model="meta/muse-ember-1.1")
    agent = Agent(s, None, llm, Registry.load(None), ZoneInfo("Europe/Paris"))
    req = AgentRequest(
        chat_id=CHAT_ID, chat_name="Team", user_id=PAUL[1],
        thread=[StoredMessage(CHAT_ID, 2000, PAUL[1], "Paul", KIND_TEXT, "Jarvis ping")],
        window=[], quoted=None, images_remaining=5, deploy_repos=["acme/app"],
    )
    res = await agent.run(req, chat_model="local-model")
    assert res.text == "answer"
    assert res.chat_model == "meta/muse-ember-1.1"
    assert res.chat_cost == pytest.approx(0.0004)
    assert len(fb_calls) == 2
    assert fb_calls[0]["model"] == "meta/muse-ember-1.1"
    assert fb_calls[0]["provider"] == {"sort": "price"}
    assert "chat_template_kwargs" not in fb_calls[0]
    assert fb_calls[1]["max_tokens"] > fb_calls[0]["max_tokens"]


async def test_agent_sticks_to_fallback_for_next_tool_rounds_after_failover():
    local_calls = 0
    fb_calls = 0

    async def local_handler(request: httpx.Request) -> httpx.Response:
        nonlocal local_calls
        local_calls += 1
        raise httpx.ConnectError("connection refused")

    async def fb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal fb_calls
        fb_calls += 1
        if fb_calls == 1:
            return httpx.Response(200, json={
                "model": "meta/muse-ember-1.1",
                "choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "pick_random", "arguments": "{\"choices\":[\"A\",\"B\"]}"}}],
                }, "finish_reason": "tool_calls"}],
                "usage": {"cost": 0.0001},
            })
        return httpx.Response(200, json={
            "model": "meta/muse-ember-1.1",
            "choices": [{"message": {"role": "assistant", "content": "Choice is A."}, "finish_reason": "stop"}],
            "usage": {"cost": 0.0001},
        })

    llm = OpenRouter(
        "or-key", base_url=LOCAL_URL, local=True, fallback_model="meta/muse-ember-1.1",
        client=httpx.AsyncClient(base_url=LOCAL_URL, transport=httpx.MockTransport(local_handler)),
        fallback_client=httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(fb_handler)),
    )
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="or-key",
                 local_base_url=LOCAL_URL, chat_model="local-model",
                 openrouter_fallback=True, fallback_model="meta/muse-ember-1.1")
    agent = Agent(s, None, llm, Registry.load(None), ZoneInfo("Europe/Paris"))
    req = AgentRequest(
        chat_id=CHAT_ID, chat_name="Fun", user_id=PAUL[1],
        thread=[StoredMessage(CHAT_ID, 2000, PAUL[1], "Paul", KIND_TEXT, "Jarvis choose A or B")],
        window=[], quoted=None, images_remaining=5,
    )
    res = await agent.run(req, chat_model="local-model")
    assert res.text == "Choice is A."
    assert local_calls == 1   # failed once, did not retry dead local server on round 2
    assert fb_calls == 2


async def test_gpu_pause_uses_openrouter_fallback_across_fun_and_project_groups(mocker, tmp_path):
    for deploy_feeds in ("", f"{CHAT_ID}: acme/app"):
        h = Harness(
            mocker, tmp_path / ("proj" if deploy_feeds else "fun"),
            local_base_url=LOCAL_URL, chat_model="local-model", openrouter_api_key="or-key",
            gpu_busy_url="http://gpu/api/gpu-busy", gpu_pause=True,
            openrouter_fallback=True, fallback_model="meta/muse-ember-1.1",
            deploy_feeds=deploy_feeds,
        )
        p, bot, state = h.handler.pause, FakeBot(), {"busy": True}
        c = gpu_client(state)
        await ticks(p, bot, c, CONFIRM_READS)
        assert p.paused

        await h.run(group_message(PAUL, "Jarvis ça va ?"))
        assert h.sent_texts() == ["model reply"]
        assert h.llm.chat_calls[-1]["model"] == "meta/muse-ember-1.1"
        state["busy"] = False
        await ticks(p, bot, c, CONFIRM_READS)
        assert bot.sent == []  # never paused, so never sends a bogus "back" message

    # DM works too when GPU is paused
    h_dm = Harness(
        mocker, tmp_path / "dm",
        local_base_url=LOCAL_URL, chat_model="local-model", openrouter_api_key="or-key",
        gpu_busy_url="http://gpu/api/gpu-busy", gpu_pause=True,
        openrouter_fallback=True, fallback_model="meta/muse-ember-1.1",
        owner_number=LEA[0],
    )
    h_dm.handler.pause.paused = True
    await h_dm.run(group_message(LEA, "salut", private=True))
    assert h_dm.llm.chat_calls[-1]["model"] == "meta/muse-ember-1.1"


def test_admin_validates_and_reconfigures_openrouter_fallback(tmp_path):
    env = Settings(
        signal_service="127.0.0.1:1", phone_number="+33612345678", openrouter_api_key="sk-or-secret-0123",
        local_base_url=LOCAL_URL, chat_model="local-model",
        admin_token=TOKEN, admin_host="127.0.0.1", admin_port=0, data_dir=tmp_path,
    )
    live = LiveSettings(env)
    llm = OpenRouter(**env.client_arguments())
    svc = AdminService(live, env, Store(), llm, type("H", (), {"refresh": lambda self: None})())
    server = svc.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        cl = httpx.Client(base_url=base, headers={"X-Admin": "1"})
        cl.post("/api/login", json={"token": TOKEN}).raise_for_status()

        bad = cl.put("/api/config", json={"changes": {"openrouter_fallback": True}})
        assert bad.status_code == 400 and "fallback model" in bad.json()["error"].lower()

        ok = cl.put("/api/config", json={"changes": {
            "openrouter_fallback": True, "fallback_model": "meta/muse-ember-1.1",
        }})
        assert ok.status_code == 200
        assert ok.json()["state"]["status"]["fallback_model"] == "meta/muse-ember-1.1"
        assert llm.fallback_model == "meta/muse-ember-1.1"
        assert llm._fallback is not None
    finally:
        svc.stop()


async def test_mandatory_reasoning_model_switches_from_disabled_to_minimal_and_caches():
    seen: list[dict] = []

    async def local_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "upstream exited"}})

    async def fb_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body.get("reasoning") == {"enabled": False}:
            return httpx.Response(400, json={
                "error": {"message": "Reasoning is mandatory for this endpoint and cannot be disabled."}
            })
        return httpx.Response(200, json={
            "model": "meta/muse-ember-1.1",
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"cost": 0.0001},
        })

    llm = OpenRouter(
        "or-key", base_url=LOCAL_URL, local=True, fallback_model="meta/muse-ember-1.1",
        client=httpx.AsyncClient(base_url=LOCAL_URL, transport=httpx.MockTransport(local_handler)),
        fallback_client=httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(fb_handler)),
    )
    res1 = await llm.chat(model="meta/muse-ember-1.1", messages=[{"role": "user", "content": "hi"}], max_tokens=300)
    assert res1.text == "ok"
    assert seen[0]["reasoning"] == {"enabled": False}
    assert seen[1]["reasoning"] == {"effort": "minimal"}
    assert seen[1]["max_tokens"] == 800

    # Second call uses cached minimal reasoning straight away with zero 400 round-trip
    res2 = await llm.chat(model="meta/muse-ember-1.1", messages=[{"role": "user", "content": "hi2"}], max_tokens=300)
    assert res2.text == "ok"
    assert len(seen) == 3
    assert seen[2]["reasoning"] == {"effort": "minimal"}
    assert seen[2]["max_tokens"] == 800


async def test_mandatory_reasoning_falls_through_minimal_to_low_and_keeps_non_reasoning_400():
    seen: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body.get("reasoning") == {"enabled": False}:
            return httpx.Response(400, json={"error": {"message": "Reasoning is mandatory and cannot be disabled."}})
        if body.get("reasoning") == {"effort": "minimal"}:
            return httpx.Response(400, json={"error": {"message": "reasoning effort 'minimal' unsupported"}})
        return httpx.Response(200, json={
            "model": "some/model",
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        })

    llm = OpenRouter("or-key", client=httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(handler)))
    res = await llm.chat(model="some/model", messages=[{"role": "user", "content": "hi"}], max_tokens=200)
    assert res.text == "ok"
    assert [s.get("reasoning") for s in seen] == [{"enabled": False}, {"effort": "minimal"}, {"effort": "low"}]

    async def bad_image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "image could not be decoded"}})

    llm2 = OpenRouter(
        "or-key", client=httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(bad_image_handler)),
    )
    with pytest.raises(OpenRouterError, match="image could not be decoded"):
        await llm2.chat(model="other/model", messages=[{"role": "user", "content": "hi"}])


async def test_slow_local_fails_over_fast_and_cooldown_skips_local_until_expiry(monkeypatch):
    import asyncio
    from llmbot import openrouter

    monkeypatch.setattr(openrouter, "LOCAL_FALLBACK_DEADLINE", 0.05)
    monkeypatch.setattr(openrouter, "LOCAL_COOLDOWN_SECONDS", 60.0)
    now = [1000.0]
    monkeypatch.setattr(openrouter.time, "monotonic", lambda: now[0])

    local_calls = 0
    local_healthy = False
    fb_calls = 0

    async def local_handler(request: httpx.Request) -> httpx.Response:
        nonlocal local_calls
        local_calls += 1
        if not local_healthy:
            await asyncio.sleep(1.0)
        return httpx.Response(200, json={
            "model": "local-model",
            "choices": [{"message": {"role": "assistant", "content": "local ok"}, "finish_reason": "stop"}],
        })

    async def fb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal fb_calls
        fb_calls += 1
        return httpx.Response(200, json={
            "model": "meta/muse-ember-1.1",
            "choices": [{"message": {"role": "assistant", "content": "fb ok"}, "finish_reason": "stop"}],
            "usage": {"cost": 0.0001},
        })

    llm = OpenRouter(
        "or-key", base_url=LOCAL_URL, local=True, fallback_model="meta/muse-ember-1.1",
        client=httpx.AsyncClient(base_url=LOCAL_URL, transport=httpx.MockTransport(local_handler)),
        fallback_client=httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(fb_handler)),
    )
    tok = openrouter.chat_fallback.set(True)
    try:
        # 1st call: stalls past LOCAL_FALLBACK_DEADLINE, falls back and trips cooldown
        r1 = await llm.chat(model="local-model", messages=[{"role": "user", "content": "1"}])
        assert r1.text == "fb ok" and r1.fallback is True
        assert local_calls == 1 and fb_calls == 1
        assert llm.local_in_cooldown is True

        # 2nd call during cooldown: goes straight to OpenRouter without touching local
        now[0] += 10.0
        r2 = await llm.chat(model="local-model", messages=[{"role": "user", "content": "2"}])
        assert r2.text == "fb ok" and r2.fallback is True
        assert local_calls == 1 and fb_calls == 2

        # After cooldown expires and local recovers: resumes local automatically
        now[0] += 60.0
        local_healthy = True
        assert llm.local_in_cooldown is False
        r3 = await llm.chat(model="local-model", messages=[{"role": "user", "content": "3"}])
        assert r3.text == "local ok" and r3.fallback is False
        assert local_calls == 2 and fb_calls == 2
    finally:
        openrouter.chat_fallback.reset(tok)


async def test_handler_suppresses_loading_notice_when_fallback_enabled_and_uses_cooldown(mocker, tmp_path, monkeypatch):
    import asyncio
    from llmbot import handler as handler_mod

    monkeypatch.setattr(handler_mod, "LOADING_NOTICE_SECONDS", 0.02)
    h = Harness(
        mocker, tmp_path,
        local_base_url=LOCAL_URL, chat_model="local-model", openrouter_api_key="or-key",
        openrouter_fallback=True, fallback_model="meta/muse-ember-1.1",
    )
    orig_chat = h.llm.chat

    async def slow_chat(*args, **kwargs):
        await asyncio.sleep(0.06)
        return await orig_chat(*args, **kwargs)

    h.llm.chat = slow_chat
    await h.run(group_message(PAUL, "Jarvis crée le ticket"))
    assert h.sent_texts() == ["model reply"]

    # When llm reports cooldown, handler routes straight to fallback_model
    h.llm.local_in_cooldown = True
    await h.run(group_message(PAUL, "Jarvis un autre ticket"))
    assert h.llm.chat_calls[-1]["model"] == "meta/muse-ember-1.1"
    assert h.sent_texts() == ["model reply", "model reply"]
