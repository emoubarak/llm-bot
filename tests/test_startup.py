"""The restart announcement: which model it names, and where it goes."""
from llmbot.config import Settings
from llmbot.openrouter import ChatResult, OpenRouterError
from llmbot.startup import StartupAnnouncer


def settings(**overrides) -> Settings:
    base = {"signal_service": "127.0.0.1:8080", "phone_number": "+33700000000",
            "bot_name": "Mop", "image_model": "", "transcribe_model": ""}
    return Settings(**{**base, **overrides})


class ProbeLLM:
    """Answers the startup probe with whatever model the server reports."""

    def __init__(self, served: str = "qwen3.8-flash-next-q2_0", fail: bool = False) -> None:
        self.served = served
        self.fail = fail
        self.calls = []

    async def chat(self, *, model, messages, **kwargs):
        self.calls.append({"model": model, "max_tokens": kwargs.get("max_tokens")})
        if self.fail:
            raise OpenRouterError("connection refused")
        return ChatResult(text="", finish_reason="stop", model=self.served)

    async def running_for(self, model):
        return []


class FakeBot:
    def __init__(self, fail_for: set[str] | None = None) -> None:
        self.fail_for = fail_for or set()
        self.messages = self
        self.sent: list[tuple[str, str]] = []

    async def send(self, message, recipient):
        if recipient in self.fail_for:
            raise RuntimeError("unreachable")
        self.sent.append((recipient, message.text))
        return None


class FakeContext:
    def __init__(self, bot) -> None:
        self.bot = bot


async def test_local_model_is_announced_without_loading_it():
    """No probe on llama-swap: a one-token request would load the model at every boot."""
    llm = ProbeLLM(served="qwen3.8-flash-next-q2_0")
    announcer = StartupAnnouncer(settings(local_base_url="http://x:8089/v1", chat_model="qwen3.5-4b-uncensored",
                                            owner_number="+33700000001"), llm)
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert llm.calls == []
    text = bot.sent[0][1]
    assert "qwen3.5-4b-uncensored" in text
    assert "locally" in text


async def test_openrouter_announcement_names_the_model_actually_served():
    llm = ProbeLLM(served="deepseek/deepseek-v4.1-flash-20261001")
    announcer = StartupAnnouncer(settings(openrouter_api_key="k", chat_model="deepseek/deepseek-v4.1-flash",
                                          owner_number="+33700000001"), llm)
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert llm.calls[0]["model"] == "deepseek/deepseek-v4.1-flash"  # asked under its configured name
    assert llm.calls[0]["max_tokens"] == 1  # the probe is a cheap one-token call
    assert "deepseek/deepseek-v4.1-flash-20261001" in bot.sent[0][1]


async def test_announcement_says_openrouter_when_chat_is_not_local():
    announcer = StartupAnnouncer(settings(openrouter_api_key="k", chat_model="deepseek/deepseek-v4.1-flash",
                                          owner_number="+33700000001"),
                                 ProbeLLM(served="deepseek/deepseek-v4.1-flash"))
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert "on OpenRouter" in bot.sent[0][1]
    assert "locally" not in bot.sent[0][1]


async def test_probe_failure_still_announces_the_configured_name():
    """A model that is slow to load must not silence the announcement."""
    announcer = StartupAnnouncer(settings(openrouter_api_key="k", chat_model="deepseek/deepseek-v4.1-flash",
                                           owner_number="+33700000001"),
                                 ProbeLLM(fail=True))
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert "deepseek/deepseek-v4.1-flash" in bot.sent[0][1]


async def test_announcement_goes_to_owner_only_never_to_groups():
    announcer = StartupAnnouncer(
        settings(allowed_groups=["Book Club", "Family"], owner_number="+33700000001",
                 local_base_url="http://x:8089/v1"),
        ProbeLLM())
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert [r for r, _ in bot.sent] == ["+33700000001"]


async def test_owner_only_when_no_group_is_configured():
    announcer = StartupAnnouncer(
        settings(owner_number="+33700000001", local_base_url="http://x:8089/v1"), ProbeLLM())
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert [r for r, _ in bot.sent] == ["+33700000001"]


async def test_unreachable_owner_sends_nothing_and_does_not_raise():
    announcer = StartupAnnouncer(
        settings(allowed_groups=["Family", "Dead"], owner_number="+33700000001",
                 local_base_url="http://x:8089/v1"),
        ProbeLLM())
    bot = FakeBot(fail_for={"+33700000001"})

    await announcer.handle_ready(FakeContext(bot))

    assert bot.sent == []


async def test_nothing_is_sent_without_an_owner():
    announcer = StartupAnnouncer(
        settings(allowed_groups=["Family"], local_base_url="http://x:8089/v1"), ProbeLLM())
    bot = FakeBot()

    await announcer.handle_ready(FakeContext(bot))

    assert bot.sent == []


def test_startup_announcement_can_be_switched_off():
    env = {"SIGNAL_SERVICE": "s", "PHONE_NUMBER": "p", "OPENROUTER_API_KEY": "k"}
    assert Settings.from_env(env).announce_startup is True
    assert Settings.from_env({**env, "ANNOUNCE_STARTUP": "false"}).announce_startup is False


def test_owner_number_is_read_and_trimmed():
    env = {"SIGNAL_SERVICE": "s", "PHONE_NUMBER": "p", "OPENROUTER_API_KEY": "k"}
    assert Settings.from_env({**env, "OWNER_NUMBER": " +33700000001 "}).owner_number == "+33700000001"
    assert Settings.from_env(env).owner_number == ""


async def test_a_gguf_path_is_announced_by_its_model_name():
    from types import SimpleNamespace
    from llmbot.startup import StartupAnnouncer

    class LLM:
        async def chat(self, **kw):
            return SimpleNamespace(model="/home/user/local-inference/models/Qwen3.5-4B-Q4_K_M.gguf")

    announcer = StartupAnnouncer(SimpleNamespace(chat_model="qwen3.5-4b-llm", local_chat=False), LLM())
    assert await announcer._served_model() == "Qwen3.5-4B-Q4_K_M"


def test_local_announces_the_model_a_selector_runs():
    """A local selector (`local-model`) is announced with the model llama-swap really runs for it (23/11/2026)."""
    import asyncio

    class Local(ProbeLLM):
        async def running_for(self, model):
            return ["inkling-2-mini-ablit"]
    from llmbot.startup import StartupAnnouncer
    a = StartupAnnouncer.__new__(StartupAnnouncer)
    a.settings = type("S", (), {"local_chat": True, "chat_model": "local-model"})()
    a.llm = Local()
    assert asyncio.run(a._served_model()) == "local-model (inkling-2-mini-ablit)"
    assert a.llm.calls == []   # no probe: it would load a model
