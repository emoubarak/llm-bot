import asyncio
import logging
import threading
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from signalbot import SignalBot

from llmbot.admin import AdminService, auth_off
from llmbot.config import LiveSettings, Settings
from llmbot.handler import LLMHandler
from llmbot.media import cleanup_attachments, ffmpeg_available
from llmbot.openrouter import OpenRouter
from llmbot.personas import Registry
from llmbot.changelog import ChangelogService
from llmbot.deploys import DeployService
from llmbot.reminders import ReminderService
from llmbot import runtime_config
from llmbot.startup import StartupAnnouncer
from llmbot.store import Store
from llmbot.whatsapp_chat import WhatsAppChats

ROOT = Path(__file__).parent


def heartbeat(push_url: str, signal_service: str) -> None:
    """Push "up" to Uptime Kuma every minute while signal-cli answers, "down" when it does not."""
    log = logging.getLogger("llmbot.heartbeat")
    while True:
        time.sleep(60)  # first push after signal-cli has had time to start
        try:
            ok = httpx.get(f"http://{signal_service}/v1/health", timeout=10).is_success
        except httpx.HTTPError:
            ok = False
        try:
            httpx.get(push_url, params={"status": "up" if ok else "down", "msg": "OK" if ok else "signal-cli unreachable"}, timeout=10)
        except httpx.HTTPError as exc:
            log.warning("kuma push failed: %s", exc)


def main() -> None:
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log = logging.getLogger("llmbot")

    settings = Settings.from_env()
    data_dir = settings.data_dir if settings.data_dir.is_absolute() else ROOT / settings.data_dir
    settings = Settings(**{**settings.__dict__, "data_dir": data_dir})

    store = Store(data_dir / "bot.sqlite3")
    env_settings = settings  # the .env alone: the admin page shows where each value comes from
    saved = runtime_config.load(store)
    if saved:
        settings = runtime_config.apply(env_settings, saved)
        log.info("settings saved from the admin page applied: %s", ", ".join(sorted(saved)))
    live = LiveSettings(settings)
    settings = live  # everything below reads the live view, so a change from the page applies at once
    store.prune()
    removed = cleanup_attachments(data_dir, settings.attachment_retention_days)
    if removed:
        log.info("removed %d old attachments", removed)
    if not ffmpeg_available() and settings.transcription_enabled:
        log.warning("ffmpeg not found: voice notes are sent raw to the model (may fail on some formats)")

    if not settings.chat_model:
        raise SystemExit("CHAT_MODEL is not set: name the model your chat engine serves (there is no default)")
    llm = OpenRouter(**settings.client_arguments(), also_when_loaded=settings.local_also_models)
    registry = Registry.load(ROOT / "prompts_custom.py")
    source = settings.chat_endpoint
    log.info("chat=%s (%s) image=%s transcribe=%s", settings.chat_model, source,
             settings.image_model or "off",
             " then ".join(x for x in (settings.transcribe_base_url, settings.transcribe_model) if x) or "off")
    if settings.local_chat:
        log.info("local chat endpoint: %s", settings.local_base_url)
    if not settings.images_enabled:
        log.info("image generation is off (IMAGE_MODEL empty)")
    if not settings.transcription_enabled:
        log.info("voice note transcription is off (TRANSCRIBE_MODEL and TRANSCRIBE_BASE_URL empty)")
    if settings.describe_images and not settings.chat_url:
        log.warning("DESCRIBE_IMAGES needs a chat engine: LOCAL_BASE_URL, CHAT_BASE_URL or OPENROUTER_API_KEY")

    bot = SignalBot({
        "signal_service": settings.signal_service,
        "phone_number": settings.phone_number,
        "storage": {"type": "in-memory"},
        "logging_level": logging.WARNING,  # INFO writes every received message, text and numbers, to the journal
    })
    logging.getLogger("signalbot").propagate = False  # signalbot installs its own handler
    handler = LLMHandler(settings, store, llm, registry)
    if live.admin_token or auth_off():
        try:
            AdminService(live, env_settings, store, llm, handler).start()
        except OSError as e:  # a busy port must not keep the bot from answering
            log.error("admin page could not start on %s:%s (%s)", live.admin_host, live.admin_port, e)
    else:
        log.info("admin page is off (set ADMIN_TOKEN, or ADMIN_AUTH=off on a private network, to turn it on)")
    bot.register(
        handler,
        # the owner is always let in: the handler decides who else (_may_talk)
        contacts=[*settings.allowed_numbers, settings.owner_number] if settings.allowed_numbers and settings.owner_number
        else (settings.allowed_numbers or True),
        groups=settings.allowed_groups or True,
    )
    bot.register(handler.pause)  # pauses the answers while the GPU serves something other than a model
    bot.register(ReminderService(store, settings))  # posts the reminders that come due, also after a restart
    bot.register(ChangelogService(store, live, llm, gpu_pause=handler.pause))  # announces the bot's fixed tickets
    bot.register(DeployService(store, live, llm, gpu_pause=handler.pause))  # tells the groups what each deploy changed
    bot.register(WhatsAppChats(store, live, handler))  # reads the (whatsapp) project chats and feeds the handler
    if settings.announce_startup:
        # handle_ready runs once, after the groups are resolved: the announcement
        # can then name the model that actually serves it
        bot.register(StartupAnnouncer(settings, llm))
    # On SIGTERM (a deploy), finish the answers in progress before signalbot cancels every task
    stop = bot.request_stop

    def request_stop() -> None:
        async def drain_then_stop() -> None:
            if handler.busy:
                log.info("stopping: waiting for %d answer(s) in progress", handler.busy)
                try:
                    await asyncio.wait_for(handler.drain(), 60)
                except TimeoutError:
                    log.warning("stopping: answers still in progress after 60 s, dropped")
            stop()
        bot.shutdown_drain = asyncio.get_running_loop().create_task(drain_then_stop())

    bot.request_stop = request_stop
    if settings.kuma_push_url:
        threading.Thread(target=heartbeat, args=(settings.kuma_push_url, settings.signal_service), daemon=True).start()
    bot.start()


if __name__ == "__main__":
    main()
