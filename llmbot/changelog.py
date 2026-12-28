"""Satirical changelog: when a ticket of the bot's repository is closed as done, the bot announces the fix in its
groups, as a shitpost patch note in its own voice (owner, 2026-11-29: "à chaque fois qu'un ticket est fixé le bot
doit envoyer un message drôle pour expliquer ce qui a été fixé, en mode changelog satirique shitpost").

Reads the public GitHub API (no key: 60 calls an hour, one every POLL_SECONDS here). The first look only sets the
marker, so an old backlog is never announced."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timezone

import httpx
from signalbot import ReadyHandler, SendMessage

from llmbot import prompts
from llmbot.deploys import internal_id, note_chat, note_done, note_waiting, parse_feeds, resolve, signal_groups
from llmbot.store import KIND_BOT, Store, StoredMessage

logger = logging.getLogger("llmbot.changelog")

POLL_SECONDS = 600
FIRST_LOOK_SECONDS = 90          # after a start: a deploy usually closes its tickets right after
MARKER = "changelog_closed_after"
ANNOUNCED = "changelog_announced"   # ticket numbers already told
ACTIVE_DAYS = 30                 # default targets: the groups where the bot spoke this recently
MAX_PER_LOOK = 5                 # never a flood: the rest waits for the next look
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

WRITER = """{personality}

You write a patch note for the group: one of your own bugs was just fixed. Satirical changelog, shitpost style,
in French like the group (their slang), about yourself: what you used to do wrong, said as a ridiculous confession
or a fake corporate release note, and what you do now, said the way the group would say it: no technical word
(no "model", "code", "retry", "replay", "tool", "prompt", "check", "test", no scores like 3/3). Start with a fake version tag ("Mop v{version}", "patch
note", "hotfix"...), quote the ticket number (#{number}). 2 to 4 short lines, at most 50 words, plain text for
Signal, no Markdown, no em dash, no URL (the ticket link is added after your message). Only the message, nothing else."""


def is_group(chat_id: str) -> bool:
    return not (_UUID.match(chat_id) or chat_id.startswith("+"))


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts(iso: str) -> float:
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


async def closed_since(client: httpx.AsyncClient, repo: str, after: float) -> list[dict]:
    """Issues (not pull requests) of `repo` closed as done after `after`, oldest first, with their last comment
    (the closing one, that says what changed)."""
    r = await client.get(f"https://api.github.com/repos/{repo}/issues",
                         params={"state": "closed", "since": _iso(after), "per_page": 50, "sort": "updated"})
    r.raise_for_status()
    found = [i for i in r.json() if "pull_request" not in i and i.get("closed_at")
             and _ts(i["closed_at"]) > after and i.get("state_reason") in (None, "completed")]
    found.sort(key=lambda i: i["closed_at"])
    for issue in found[:MAX_PER_LOOK]:
        issue["closing_comment"] = ""
        if issue.get("comments"):
            c = await client.get(issue["comments_url"], params={"per_page": 100})
            if c.is_success and c.json():
                issue["closing_comment"] = c.json()[-1].get("body") or ""
    return found[:MAX_PER_LOOK]


class ChangelogService(ReadyHandler):
    def __init__(self, store: Store, settings, llm, gpu_pause=None) -> None:
        self.store = store
        self.settings = settings
        self.llm = llm
        self.gpu_pause = gpu_pause   # shared with the handler: no local model call while the GPU is paused

    @property
    def _gpu_paused(self) -> bool:
        return bool(self.gpu_pause and getattr(self.gpu_pause, "paused", False))

    async def handle_ready(self, context) -> None:
        if self.settings.changelog_repo:
            asyncio.create_task(self._loop(context.bot))

    async def _loop(self, bot) -> None:
        await asyncio.sleep(FIRST_LOOK_SECONDS)
        while True:
            try:
                await self.look(bot)
            except Exception:
                logger.exception("changelog look failed")
            await asyncio.sleep(POLL_SECONDS)

    def targets(self, groups: dict[str, str] | None = None) -> list[str]:
        if self.settings.changelog_chats:
            return list(self.settings.changelog_chats)
        since = int((time.time() - ACTIVE_DAYS * 86400) * 1000)
        # a group that follows deploys is a work group: the bot's own shitpost patch notes stay out of it
        work = set()
        for f in parse_feeds(getattr(self.settings, "deploy_feeds", "")):
            work |= {internal_id(f.chat), f.chat, resolve(groups or {}, f.chat)}
        return [c for c in self.store.chats_with_bot_since(since) if is_group(c) and c not in work]

    async def work_groups(self) -> dict[str, str]:
        """Group names → ids, so a work group written by its name is recognised too."""
        if not parse_feeds(getattr(self.settings, "deploy_feeds", "")):
            return {}
        try:
            return await signal_groups(self.settings)
        except Exception as e:   # signal-cli down: the names cannot be checked, so no patch note this time
            raise RuntimeError(f"group names not resolved ({e})") from e

    async def look(self, bot, now: float | None = None) -> int:
        """Announce the tickets closed since the last look. Returns how many were announced."""
        now = now if now is not None else time.time()
        marker = self.store.get_setting(MARKER)
        if marker is None:   # first look ever: from now on, not the backlog
            self.store.set_setting(MARKER, str(now))
            return 0
        # follow_redirects: after a repository rename GitHub answers 301 to the new name (#35)
        async with httpx.AsyncClient(timeout=20, headers={"Accept": "application/vnd.github+json",
                                                          "User-Agent": "signal-llm-bot"},
                                     follow_redirects=True) as client:
            issues = await closed_since(client, self.settings.changelog_repo, float(marker))
        groups = await self.work_groups()
        done = 0
        announced = set((self.store.get_setting(ANNOUNCED) or "").split())
        for issue in issues:
            if str(issue["number"]) in announced:   # reopened then closed again: told once
                continue
            targets = self.targets(groups)
            if not targets:   # no backlog for groups that become active later
                note_done(self.store, f"changelog:#{issue['number']}")
                logger.info("changelog #%s skipped: no eligible groups", issue["number"])
                continue
            text = await self.write(issue)
            if not text:
                logger.warning("changelog #%s left for the next look", issue["number"])
                return done
            posted_any = False
            for chat in targets:
                try:
                    posted = await bot.messages.send(SendMessage(text=text), chat)
                except Exception as e:
                    logger.warning("changelog #%s not posted in a chat (%s)", issue["number"], type(e).__name__)
                    continue
                posted_any = True
                if getattr(posted, "timestamp", None):
                    self.store.add(StoredMessage(chat_id=chat, ts=int(posted.timestamp),
                                                 author_id=self.settings.phone_number,
                                                 author_name=self.settings.bot_name, kind=KIND_BOT, text=text))
            if not posted_any:
                logger.warning("changelog #%s left for the next look: all sends failed", issue["number"])
                return done
            logger.info("changelog #%s announced: %s", issue["number"], text[:80])
            announced.add(str(issue["number"]))
            self.store.set_setting(ANNOUNCED, " ".join(sorted(announced, key=int)[-200:]))
            done += 1
        # Two tickets can close in the same second. Advance past them only once the batch is complete.
        if issues:
            self.store.set_setting(MARKER, str(_ts(issues[-1]["closed_at"])))
        return done

    async def write(self, issue: dict) -> str:
        # what the group sees, not the plumbing: the first patch notes copied "3/3 sur le replay", "reply envoyé en back"
        fix = re.sub(r"`[^`]*`|\b[0-9a-f]{7,40}\b|\([^)]*\.py[^)]*\)", "", issue.get("closing_comment", ""))
        fix = "\n".join(l for l in fix.splitlines()
                        if not re.match(r"\s*(?:Replayed|Known limit|Fixed in|Tests?\b)", l, re.I))
        what = (f"Ticket #{issue['number']}: {issue['title']}\n\nWhat was wrong:\n{(issue.get('body') or '')[:1200]}"
                f"\n\nWhat changed:\n{fix.strip()[:1200]}")
        system = WRITER.format(personality=(self.settings.personality or prompts.PERSONALITY).strip(),
                               version=f"{datetime.now().strftime('%y.%m')}.{issue['number']}",
                               number=issue["number"])
        key = f"changelog:#{issue['number']}"
        try:
            reply = await note_chat(self.llm, self.settings, self._gpu_paused,
                                    model=self.settings.chat_model, temperature=0.9, max_tokens=300,
                                    messages=[{"role": "system", "content": system},
                                              {"role": "user", "content": what}])
        except Exception as e:
            logger.warning("changelog #%s not written (%s)", issue["number"], e)
            note_waiting(self.store, key)
            return ""
        if reply is None:   # GPU busy and no fallback: the local model was not called at all
            waited = note_waiting(self.store, key)
            logger.info("changelog #%s waits for the GPU (waiting %.0f min)", issue["number"], waited)
            return ""
        text = (reply.text or "").strip().strip('"')
        if not text:
            note_waiting(self.store, key)
            return ""
        note_done(self.store, key)
        text = re.sub(r"[ \t]*—[ \t]*", ", ", text)
        if f"#{issue['number']}" not in text:
            text = f"{text} (#{issue['number']})"
        # the link is added here, never left to the model: owner asked for the closed ticket's link in the message
        url = issue.get("html_url") or f"https://github.com/{self.settings.changelog_repo}/issues/{issue['number']}"
        return text if url in text else f"{text}\n{url}"
