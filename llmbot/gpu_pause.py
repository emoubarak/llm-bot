"""Pause while the GPU serves something other than a language model.

A program that borrows the RTX (a face swap, an image or video render, a reservation of the arbiter) makes the local
model leave: asking it anything would only wait, or fail. The bot polls `gpu_busy_url` (the Local inference page of the
machine, `/api/gpu-busy` -> {"busy": bool}), and while the GPU is busy it answers the messages addressed to it with
`msg_gpu_pause` instead of calling the model. When the GPU is free again it says `msg_gpu_back` once, in the chats where
it had said the pause message. A server that does not answer keeps the state it had: no flapping on a network blip."""
from __future__ import annotations

import asyncio
import logging
import os

import httpx
from signalbot import ReadyHandler, SendMessage

from llmbot import deploys, whatsapp
from llmbot.config import message

logger = logging.getLogger("llmbot.gpu_pause")

POLL_SECONDS = 10
CONFIRM_READS = 2   # same answer this many times in a row before the state changes: a short loan does not flap


class GpuPause(ReadyHandler):
    def __init__(self, settings, store=None) -> None:
        self.settings = settings
        self.store = store
        self.paused = False
        self.told: dict[str, bool] = {}   # chat_id -> whether the chat is a project group
        self._streak = 0

    @property
    def enabled(self) -> bool:
        return bool(self.settings.gpu_pause and self.settings.gpu_busy_url)

    async def handle_ready(self, context) -> None:
        asyncio.create_task(self._loop(context.bot))

    async def _loop(self, bot) -> None:
        async with httpx.AsyncClient(timeout=5) as client:
            while True:
                try:
                    await self.tick(bot, client)
                except Exception:
                    logger.exception("gpu pause check failed")
                await asyncio.sleep(POLL_SECONDS)

    async def _busy(self, client) -> bool | None:
        try:
            r = await client.get(self.settings.gpu_busy_url)
            return bool(r.json()["busy"]) if r.is_success else None
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    async def tick(self, bot, client) -> None:
        """One check. Switched off from the admin page: a pause in progress ends at once."""
        busy = await self._busy(client) if self.enabled else False
        if busy is None:
            return
        self._streak = self._streak + 1 if busy != self.paused else 0
        if self._streak < CONFIRM_READS and self.enabled:
            return
        if busy == self.paused:
            return
        self._streak = 0
        self.paused = busy
        if busy:
            logger.info("GPU taken by something other than a model: bot paused")
            return
        logger.info("GPU free again: bot back, telling %d chat(s)", len(self.told))
        for chat_id, is_proj in sorted(self.told.items()):
            proj = is_proj or (
                self.store is not None and bool(deploys.repos_for_chat(self.store, self.settings, chat_id))
            )
            text = message(self.settings, "msg_gpu_back", project=proj)
            try:
                if chat_id.startswith(deploys.WA_PREFIX):
                    await whatsapp.send(chat_id[len(deploys.WA_PREFIX):], text,
                                        os.environ.get("WHATSAPP_CDP") or "http://127.0.0.1:9222",
                                        os.environ.get("WHATSAPP_ACCOUNT", ""))
                else:
                    await bot.messages.send(SendMessage(text=text), chat_id)
            except Exception as e:
                logger.warning("back message to %s failed: %s", chat_id[:12], type(e).__name__)
        self.told.clear()
