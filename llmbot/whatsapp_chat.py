"""Two-way WhatsApp project chats: reads the chats listed as `(whatsapp)` in `deploy_feeds` through ZapZap
(WhatsApp Web) and feeds new messages to the same handler as Signal, so the bot answers there when called
(`@bot`, its name, a mention or a reply to its message) and has the group's GitHub tools.

The bot account is driven through CDP (llmbot/whatsapp.py). Outgoing messages from the account are skipped
(they are the deploy notes and the bot's own replies); the first look imports the recent history as context
without answering old requests. ZapZap closed or logged out: the look waits for a later poll."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from signalbot import ReadyHandler

from llmbot import deploys, whatsapp
from llmbot.store import KIND_BOT, KIND_TEXT, Store, StoredMessage

logger = logging.getLogger("llmbot.whatsapp_chat")

POLL_SECONDS = 5
READ_COUNT = 30            # messages read per look (and imported on the first look)
SEEN_KEEP = 500
ERROR_LOG_SECONDS = 60


@dataclass
class WhatsAppMessage:
    chat_id: str
    timestamp: int
    source_number: str | None
    source_uuid: str
    source_name: str
    text: str
    mentions: list = field(default_factory=list)
    quote: object | None = None
    group_info: object | None = None
    attachments: list = field(default_factory=list)
    server_received_timestamp: int | None = None
    view_once: bool = False

    def is_private(self) -> bool:
        return False

    def is_group(self) -> bool:
        return True

    def source_or_group_id(self) -> str:
        return self.chat_id


class WhatsAppContext:
    """What the handler expects from a message context, backed by WhatsApp Web through ZapZap."""

    def __init__(self, chat: str, chat_id: str, msg: WhatsAppMessage, cdp: str, account: str) -> None:
        self.chat, self.chat_id, self.message = chat, chat_id, msg
        self.cdp, self.account = cdp, account
        self.bot = SimpleNamespace(groups=[])

    async def reply(self, send):
        text = getattr(send, "text", "") or ""
        if getattr(send, "base64_attachments", None):
            logger.warning("WhatsApp '%s': attachments are not sent, text only", self.chat)
        if not text.strip():
            raise whatsapp.WhatsAppError("nothing to send in WhatsApp")
        await whatsapp.send(self.chat, text, self.cdp, self.account)
        return SimpleNamespace(timestamp=max(int(time.time() * 1000), self.message.timestamp + 1))

    async def start_typing(self) -> None:
        pass

    async def stop_typing(self) -> None:
        pass


def _phone(phone: str) -> str | None:
    d = whatsapp.digits(phone)
    return "+" + d if d else None


def _quote(raw: dict, settings) -> object | None:
    q = raw.get("quote")
    if not q or not q.get("id"):
        return None
    author_phone = _phone(q.get("author_phone") or "")
    return SimpleNamespace(
        id=int(q.get("ts") or 0),
        author=q.get("author_name") or "",
        author_number=settings.phone_number if q.get("from_me") else author_phone,
        author_uuid=q.get("author_id") or "",
        text=q.get("text") or "",
        mentions=[],
    )


def _message(chat_id: str, chat: str, raw: dict, settings) -> WhatsAppMessage:
    """The handler's view of one incoming WhatsApp message."""
    text = (raw.get("text") or "").strip()
    mentions = []
    if raw.get("mention_bot") or re.search(r"(?<!\w)@bot(?!\w)", text, re.IGNORECASE):
        # the handler only checks the mention's number; start=-1 makes its Signal text replacement skip it
        mentions.append(SimpleNamespace(number=settings.phone_number, uuid=None, name=None, start=-1, length=0))
    return WhatsAppMessage(
        chat_id=chat_id, timestamp=int(raw["ts"]),
        source_number=_phone(raw.get("author_phone") or ""),
        source_uuid=raw.get("author_id") or "",
        source_name=raw.get("author_name") or "Unknown",
        text=text, mentions=mentions, quote=_quote(raw, settings),
        group_info=SimpleNamespace(group_name=chat),
        server_received_timestamp=int(raw["ts"]),
    )


def _stored(chat_id: str, raw: dict, settings) -> StoredMessage | None:
    text = (raw.get("text") or "").strip()
    if not text:
        return None
    if raw.get("from_me"):
        author_id, author_name, kind = settings.phone_number, settings.bot_name, KIND_BOT
    else:
        author_id = raw.get("author_id") or ("wa:" + (raw.get("author_name") or "?"))
        author_name, kind = raw.get("author_name") or "Unknown", KIND_TEXT
    quote = raw.get("quote") or {}
    return StoredMessage(
        chat_id=chat_id, ts=int(raw["ts"]), author_id=author_id, author_name=author_name,
        kind=kind, text=text, reply_to_ts=quote.get("ts") or None,
    )


class WhatsAppChats(ReadyHandler):
    """Polls the `(whatsapp)` project chats and gives new messages to the handler."""

    def __init__(self, store: Store, settings, handler) -> None:
        self.store, self.settings, self.handler = store, settings, handler
        self._last_error: dict[str, float] = {}

    async def handle_ready(self, context) -> None:
        asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            try:
                await self.poll()
            except Exception:
                logger.exception("WhatsApp chat poll failed")
            await asyncio.sleep(POLL_SECONDS)

    def chats(self) -> list[str]:
        feeds = deploys.parse_feeds(getattr(self.settings, "deploy_feeds", ""))
        return list(dict.fromkeys(f.chat for f in feeds if f.channel == "whatsapp"))

    async def poll(self) -> int:
        """One look at every WhatsApp project chat. Returns how many new messages were given to the handler."""
        done = 0
        cdp = os.environ.get("WHATSAPP_CDP") or "http://127.0.0.1:9222"
        account = os.environ.get("WHATSAPP_ACCOUNT", "")
        for chat in self.chats():
            try:
                msgs = await whatsapp.recent(chat, count=READ_COUNT, cdp=cdp, account=account)
            except Exception as e:
                now = time.monotonic()
                if now - self._last_error.get(chat, 0) >= ERROR_LOG_SECONDS:
                    self._last_error[chat] = now
                    logger.warning("WhatsApp '%s' not read (%s)", chat, e)
                continue
            self._last_error.pop(chat, None)
            done += await self.ingest(chat, msgs, cdp, account)
        return done

    async def ingest(self, chat: str, msgs: list[dict], cdp: str = "", account: str = "") -> int:
        chat_id = deploys.WA_PREFIX + chat
        key = f"wa_seen:{chat_id}"
        raw_seen = self.store.get_setting(key)
        ids = [m["id"] for m in msgs]
        if raw_seen is None:
            # First look: keep the recent conversation as context (the user's request may refer to a bug report
            # posted just before), never answer requests made before the bot started watching.
            imported = 0
            for m in sorted(msgs, key=lambda x: x["ts"]):
                if stored := _stored(chat_id, m, self.settings):
                    self.store.add(stored)
                    imported += 1
            self.store.set_setting(key, json.dumps(ids[-SEEN_KEEP:]))
            logger.info("WhatsApp '%s': history imported (%d messages), old requests not answered", chat, imported)
            return 0
        try:
            previous = json.loads(raw_seen)
            seen_list = previous if isinstance(previous, list) else []
        except (ValueError, TypeError):
            seen_list = []
        seen = set(seen_list)
        fresh = sorted((m for m in msgs if m["id"] not in seen), key=lambda x: x["ts"])
        handled = 0
        for raw in fresh:
            if raw.get("from_me") or not (raw.get("text") or "").strip():
                continue
            ctx = WhatsAppContext(chat, chat_id, _message(chat_id, chat, raw, self.settings), cdp, account)
            try:
                await self.handler.handle_data_message(ctx)
            except Exception:
                logger.exception("WhatsApp '%s': message %s failed", chat, raw.get("id"))
            handled += 1
        if fresh:
            ordered = list(dict.fromkeys([*seen_list, *ids]))
            self.store.set_setting(key, json.dumps(ordered[-SEEN_KEEP:]))
        return handled
