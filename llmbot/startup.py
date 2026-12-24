"""Announce at startup, once the bot is connected: where it runs and on which model.

On OpenRouter the model actually serving the request is asked, not the configured
name. A local model is announced by its configured name without asking: any request,
even one token, makes llama-swap load the model at boot, and it should only load on
the first real message.
"""
from __future__ import annotations

import logging
from pathlib import PurePath

from signalbot import ReadyHandler, SendMessage

from llmbot.config import Settings, message
from llmbot.openrouter import OpenRouter, OpenRouterError

logger = logging.getLogger("llmbot.startup")

# One token is enough to learn which model answered; the request itself is thrown away.
PROBE = "ping"


class StartupAnnouncer(ReadyHandler):
    """Says hello in private to the owner."""

    def __init__(self, settings: Settings, llm: OpenRouter) -> None:
        self.settings = settings
        self.llm = llm

    async def _served_model(self) -> str:
        """The model that really answers, or the configured name if it will not say."""
        if self.settings.local_chat:   # no probe (it would load a model): the one llama-swap runs for this name
            loaded = await self.llm.running_for(self.settings.chat_model)
            return f"{self.settings.chat_model} ({loaded[0]})" if loaded else self.settings.chat_model
        try:
            reply = await self.llm.chat(
                model=self.settings.chat_model,
                messages=[{"role": "user", "content": PROBE}],
                temperature=0.0, max_tokens=1, retry_on_truncation=False,
            )
        except OpenRouterError as e:
            logger.warning("startup probe failed (%s), announcing the configured name", e)
            return self.settings.chat_model
        served = reply.model or self.settings.chat_model
        # llama-server names a model by its file path: announce "Qwen3.5-4B-Q4_K_M", not the whole path
        return PurePath(served).stem if served.endswith(".gguf") else served

    async def _announcement(self) -> str:
        model = await self._served_model()
        where = {"local": "locally", "openrouter": "on OpenRouter"}.get(self.settings.provider, "on a hosted model")
        return message(self.settings, "msg_restarted", model=model, where=where)

    async def handle_ready(self, context) -> None:
        # The owner's private chat only: no group announcement, so restarts
        # stay silent in groups.
        if not self.settings.owner_number:
            logger.info("no startup announcement: no OWNER_NUMBER configured")
            return
        text = await self._announcement()
        try:
            await context.bot.messages.send(SendMessage(text=text), self.settings.owner_number)
        except Exception as e:
            logger.warning("startup announcement to %s failed: %s", self.settings.owner_number, e)
            return
        logger.info("startup announcement sent to %s: %s", self.settings.owner_number, text)
