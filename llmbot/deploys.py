"""Deploy changelog: when a project is deployed (a successful run of its `deploy*` GitHub workflow), the bot tells
the groups that follow it what changed, in plain words (owner, 2026-11-30: "ajouter le bot au groupe [du projet] pour
qu'il nous fasse des update de changelog dès qu'un truc est modifié sur [le projet] test ou prod").

The feeds come from the `deploy_feeds` setting, one group per line:

    Team: acme/app, acme/site
    Agency: acme/agency-site, acme/client-sites (satire)

The group is its Signal name or id. "(satire)" writes the note in the bot's own voice, as a shitpost; the default is
a plain note. "(whatsapp)" posts it in the WhatsApp chat of that exact name instead (llmbot/whatsapp.py), for a team
that talks there. The branch says where it went: main = prod, develop = test; other branches (previews) are not told.
A workflow whose file name says staging, test or preview deploys the test version whatever its branch (a project whose
main goes to staging first, and to production by hand).

What changed is the commits between the previous deploy of that branch and this one, read from the GitHub API with
`GITHUB_TOKEN` (the repositories are private). Polling, not a webhook: the bot is only reachable on the tailnet, and
the projects' workflows stay untouched. The first look at a branch only sets the marker, so no backlog is told."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import re
import urllib.parse
from dataclasses import dataclass, field

import httpx
from signalbot import ReadyHandler, SendMessage

from llmbot import prompts, whatsapp
from llmbot.store import KIND_BOT, Store, StoredMessage

logger = logging.getLogger("llmbot.deploys")

POLL_SECONDS = 180
FIRST_LOOK_SECONDS = 60
WORKFLOWS_TTL = 3600
MAX_COMMITS = 40
SEEN_KEEP = 400
WA_PREFIX = "wa:"
PENDING_KEEP = 10
NOTHING = "RIEN"
ENV_OF_BRANCH = {"main": "prod", "master": "prod", "production": "prod", "prod": "prod",
                 "develop": "test", "dev": "test", "staging": "test", "test": "test"}
HEADER = {"prod": "🚀", "test": "🧪"}
# Changes nobody using the product sees: a deploy made only of these is not told
INVISIBLE = re.compile(r"(^|/)(docs?|tests?|__tests__|e2e|\.github|\.claude|\.vscode|\.agents|graphify-out)/|\.(md|txt)$|\.(test|spec)\.\w+$"
                       r"|(^|/)(\.gitignore|\.editorconfig|LICENSE|CLAUDE\.md|AGENTS\.md)$", re.I)
_NOISE = re.compile(r"^(Merge (remote-tracking )?branch\b|Merge (pull request|branch) .* into |Co-Authored-By:|"
                    r"Signed-off-by:|🤖 Generated)", re.I)

PLAIN = """You tell a small Signal group what was just put online on {project} ({where}). The people in the group run
the project and use it every day; tell them what changes for them, in French, plain and short.
- One line per change that a user or a client would notice, starting with "• ". At most 6 lines, about 80 words.
- Group the small fixes into one line. Leave out what nobody sees (tests, refactoring, CI, docs, dependencies,
  and the developers' own tooling: AI assistant skills and instructions, scripts, config comments).
- Everyday words: no "commit", "merge", "refactor", "migration", "edge function", "endpoint", "CI", no file names,
  no ticket numbers, no model or library names unless a person picks them on screen.
- Plain text for Signal: no Markdown, no em dash, no title (the header is added for you).
{promoted}If nothing in it changes anything a person would notice, answer exactly {nothing}."""

SATIRE = """{personality}

You tell the group what was just put online on {project} ({where}), as a satirical patch note in your own voice,
shitpost style, in French like the group. What changed for the people who use it, never a technical word (no
commit, merge, code, migration, CI). 2 to 5 short lines, at most 60 words, plain text for Signal, no Markdown,
no em dash, no title (the header is added for you).
{promoted}If nothing in it changes anything a person would notice, answer exactly {nothing}."""

PROMOTED = ("These changes were already announced when they reached the test version: say in one or two lines that "
            "they are now live for everyone, naming the main ones only.\n")


@dataclass
class Feed:
    chat: str                  # as written: a group name or id
    repos: list[str] = field(default_factory=list)
    tone: str = "plain"        # plain | satire
    channel: str = "signal"    # signal | whatsapp


def parse_feeds(text: str) -> list[Feed]:
    """`Group: owner/repo, owner/repo (satire)` per line (or separated by ";" in the .env). Bad lines are skipped."""
    feeds = []
    for line in re.split(r"[\n;]", text or ""):
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        chat, rest = line.split(":", 1)
        tone = "satire" if re.search(r"\(\s*satire\s*\)", rest, re.I) else "plain"
        channel = "whatsapp" if re.search(r"\(\s*whatsapp\s*\)", rest, re.I) else "signal"
        rest = re.sub(r"\([^)]*\)", "", rest)
        repos = [r for r in re.split(r"[,\s]+", rest) if re.match(r"^[\w.-]+/[\w.-]+$", r)]
        if chat.strip() and repos:
            feeds.append(Feed(chat.strip(), repos, tone, channel))
    return feeds


def feed_errors(text: str) -> list[str]:
    """The lines of `deploy_feeds` that would be ignored, for the admin page."""
    bad = []
    for line in re.split(r"[\n;]", text or ""):
        if line.strip() and not line.strip().startswith("#") and not parse_feeds(line):
            bad.append(line.strip())
    return bad


def internal_id(group_id: str) -> str:
    """signal-cli's "group.<base64>" id → the internal id messages carry (what the store keys chats by)."""
    if not group_id.startswith("group."):
        return group_id
    raw = group_id[len("group."):]
    try:
        return base64.b64decode(raw + "=" * (-len(raw) % 4)).decode()
    except (ValueError, UnicodeDecodeError):
        return group_id


async def signal_groups(settings) -> dict[str, str]:
    """Signal group name (lowercase) and both ids → the internal id, from signal-cli."""
    number = urllib.parse.quote(settings.phone_number)
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.get(f"http://{settings.signal_service}/v1/groups/{number}")
        r.raise_for_status()
    out = {}
    for g in r.json():
        iid = g.get("internal_id") or internal_id(g["id"])
        out[g["id"]] = out[iid] = iid
        if g.get("name"):
            out[g["name"].strip().lower()] = iid
    return out


def resolve(groups: dict[str, str], chat: str) -> str | None:
    return groups.get(chat) or groups.get(chat.lower()) or (internal_id(chat) if chat.startswith("group.") else None)


def change_lines(commits: list[dict]) -> list[str]:
    """What each commit says, without the merge plumbing: a pull request's merge keeps its title."""
    out = []
    for c in commits:
        msg = (c.get("commit") or {}).get("message") or ""
        lines = [l.rstrip() for l in msg.splitlines()]
        if not lines:
            continue
        head = lines[0]
        body = [l for l in lines[1:] if l.strip() and not _NOISE.match(l.strip())]
        if m := re.match(r"Merge pull request #\d+ from \S+", head):
            if not body:
                continue
            head, body = body[0], body[1:]
        elif m := re.match(r"Merge (?:branch )?'?\w+'? into \w+:\s*(.+)", head):
            head = m.group(1)
        elif _NOISE.match(head):
            continue
        text = head + (("\n  " + " ".join(body))[:400] if body else "")
        if text not in out:
            out.append(text)
    return out[-MAX_COMMITS:]


def env_of(workflow_path: str, branch: str) -> str | None:
    """test or prod for a deploy run: the workflow's file name when it says so, else the branch."""
    name = workflow_path.rsplit("/", 1)[-1].lower()
    if re.search(r"staging|preview|test", name):
        return "test"
    if re.search(r"prod", name):
        return "prod"
    return ENV_OF_BRANCH.get(branch)


def only_invisible(files: list[dict]) -> bool:
    return bool(files) and len(files) < 300 and all(INVISIBLE.search(f.get("filename", "")) for f in files)


class DeployService(ReadyHandler):
    def __init__(self, store: Store, settings, llm) -> None:
        self.store = store
        self.settings = settings
        self.llm = llm
        self._workflows: dict[str, tuple[float, list[tuple[int, str]]]] = {}

    async def handle_ready(self, context) -> None:
        asyncio.create_task(self._loop(context.bot))

    async def _loop(self, bot) -> None:
        await asyncio.sleep(FIRST_LOOK_SECONDS)
        while True:
            if parse_feeds(self.settings.deploy_feeds):   # read every time: the admin page can add a feed live
                try:
                    await self.look(bot)
                except Exception:
                    logger.exception("deploy look failed")
            await asyncio.sleep(POLL_SECONDS)

    # ── GitHub ──────────────────────────────────────────────────────────────

    def token_for(self, repo: str) -> str:
        """GITHUB_TOKEN is one token, or "owner=token,owner=token" (a fine-grained token covers a single owner)."""
        raw = self.settings.github_token or ""
        if "=" not in raw:
            return raw
        tokens = dict(p.split("=", 1) for p in re.split(r"[,\s]+", raw) if "=" in p)
        owner = repo.split("/", 1)[0]
        return next((t for o, t in tokens.items() if o.lower() == owner.lower()), tokens.get("*", ""))

    def _client(self, repo: str = "") -> httpx.AsyncClient:
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "signal-llm-bot",
                   "X-GitHub-Api-Version": "2022-11-28"}
        if token := self.token_for(repo):
            headers["Authorization"] = f"Bearer {token}"
        return httpx.AsyncClient(base_url="https://api.github.com", timeout=20, headers=headers)

    async def deploy_workflows(self, gh, repo: str, now: float) -> list[tuple[int, str]]:
        cached = self._workflows.get(repo)
        if cached and now - cached[0] < WORKFLOWS_TTL:
            return cached[1]
        r = await gh.get(f"/repos/{repo}/actions/workflows", params={"per_page": 100})
        r.raise_for_status()
        ids = [(w["id"], w.get("path", "")) for w in r.json().get("workflows", [])
               if w.get("state") == "active" and w.get("path", "").rsplit("/", 1)[-1].lower().startswith("deploy")]
        self._workflows[repo] = (now, ids)
        if not ids:
            logger.warning("deploys: %s has no deploy* workflow", repo)
        return ids

    async def latest_deploys(self, gh, repo: str, now: float) -> dict[str, dict]:
        """Branch → its newest successful deploy run, for the branches that are an environment. A branch deployed to
        an environment other than its usual one (main to staging) is keyed "branch:env", with run["env"] set."""
        latest: dict[str, dict] = {}
        for wid, path in await self.deploy_workflows(gh, repo, now):
            r = await gh.get(f"/repos/{repo}/actions/workflows/{wid}/runs", params={"status": "success", "per_page": 20})
            r.raise_for_status()
            for run in r.json().get("workflow_runs", []):
                b = run.get("head_branch") or ""
                if run.get("event") not in ("push", "workflow_dispatch"):   # a pull request run only plans
                    continue
                env = env_of(path, b)
                if env is None:
                    continue
                label = b if env == ENV_OF_BRANCH.get(b) else f"{b}:{env}"
                if label not in latest or run["created_at"] > latest[label]["created_at"]:
                    latest[label] = {**run, "env": env}
        return latest

    async def visible_commits(self, gh, repo: str, commits: list[dict]) -> list[dict]:
        """The commits that touch something a person could see: one made only of docs, tests or the developers'
        tooling is left out, so the model is not tempted to tell it as news. Merges are kept (they carry titles)."""
        out = []
        for c in commits[-MAX_COMMITS:]:
            if len(c.get("parents") or []) > 1:
                out.append(c)
                continue
            r = await gh.get(f"/repos/{repo}/commits/{c['sha']}")
            files = r.json().get("files") if r.status_code == 200 else None
            if not files or not only_invisible(files):
                out.append(c)
        return out if any(len(c.get("parents") or []) < 2 for c in out) else []

    # ── the look ────────────────────────────────────────────────────────────

    async def groups(self) -> dict[str, str]:
        return await signal_groups(self.settings)

    def _resolve(self, groups: dict[str, str], chat: str) -> str | None:
        return resolve(groups, chat)

    async def look(self, bot, now: float | None = None) -> int:
        """Tell every deploy since the last look. Returns how many notes were posted (one per repo and branch)."""
        now = now if now is not None else time.time()
        feeds = parse_feeds(self.settings.deploy_feeds)
        await self.flush_whatsapp()
        groups = await self.groups() if any(f.channel == "signal" for f in feeds) else {}
        subscribers: dict[str, list[tuple[str, str]]] = {}   # repo → [(chat internal id or "wa:<name>", tone)]
        for f in feeds:
            chat = WA_PREFIX + f.chat if f.channel == "whatsapp" else self._resolve(groups, f.chat)
            if not chat:
                logger.warning("deploys: the bot is not in a group called %r", f.chat)
                continue
            for repo in f.repos:
                subscribers.setdefault(repo, []).append((chat, f.tone))
        done = 0
        for repo, chats in subscribers.items():
            async with self._client(repo) as gh:
                try:
                    latest = await self.latest_deploys(gh, repo, now)
                except httpx.HTTPError as e:
                    logger.warning("deploys: %s not read (%s)", repo, e)
                    continue
                for branch in sorted(latest, key=lambda b: latest[b]["env"] != "test"):   # test before prod
                    done += await self._branch(bot, gh, repo, branch, latest[branch], chats)
        return done

    async def _branch(self, bot, gh, repo: str, branch: str, run: dict, chats: list[tuple[str, str]]) -> int:
        key = f"deploy:{repo}:{branch}"
        sha, before = run["head_sha"], self.store.get_setting(key)
        if before is None:   # first look at this branch: from now on, not the backlog
            self.store.set_setting(key, sha)
            return 0
        if before == sha:
            return 0
        env = run.get("env") or ENV_OF_BRANCH[branch.split(":")[0]]
        r = await gh.get(f"/repos/{repo}/compare/{before}...{sha}")
        if r.status_code == 404:   # the old commit is gone (force push): start again from this deploy
            self.store.set_setting(key, sha)
            return 0
        r.raise_for_status()
        cmp = r.json()
        name = repo.split("/", 1)[1]
        if cmp.get("status") == "behind":
            # an older run seen as the newest: a re-run of an old deploy, or the newest one being re-run right
            # now (it leaves the successful list meanwhile). Telling a rollback would be wrong in both cases.
            return 0
        if cmp.get("status") == "identical" or only_invisible(cmp.get("files") or []):
            self.store.set_setting(key, sha)
            return 0
        else:
            commits = await self.visible_commits(gh, repo, cmp.get("commits") or [])
            seen = set((self.store.get_setting(f"deploy_seen:{repo}") or "").split())
            own = [c for c in commits if len(c.get("parents") or []) < 2]   # merges into main were never on test
            promoted = env == "prod" and bool(own) and all(c["sha"] in seen for c in own)
            changes = change_lines(commits)
            if not changes:
                self.store.set_setting(key, sha)
                return 0
            notes = {}
            for tone in {t for _, t in chats}:
                text = await self.write(name, env, changes, tone, promoted)
                if text is None:   # the model did not answer: the marker stays, the next look tries again
                    logger.warning("deploys: %s %s left for the next look", repo, branch)
                    return 0
                notes[tone] = text
            if env == "test":
                seen.update(c["sha"] for c in commits)
                self.store.set_setting(f"deploy_seen:{repo}", " ".join(list(seen)[-SEEN_KEEP:]))
        posted_any = 0
        for chat, tone in chats:
            text = notes.get(tone)
            if not text:   # nothing a person would notice
                continue
            if chat.startswith(WA_PREFIX):
                posted_any |= await self.post_whatsapp(chat[len(WA_PREFIX):], text)
                continue
            try:
                posted = await bot.messages.send(SendMessage(text=text), chat)
            except Exception as e:
                logger.warning("deploys: %s %s not posted in a chat (%s)", repo, branch, type(e).__name__)
                continue
            posted_any = 1
            if getattr(posted, "timestamp", None):
                self.store.add(StoredMessage(chat_id=chat, ts=int(posted.timestamp), author_id=self.settings.phone_number,
                                             author_name=self.settings.bot_name, kind=KIND_BOT, text=text))
        logger.info("deploys: %s %s %s -> %s %s", repo, branch, before[:7], sha[:7], "told" if posted_any else "nothing told")
        self.store.set_setting(key, sha)
        return posted_any

    # ── WhatsApp ────────────────────────────────────────────────────────────

    async def post_whatsapp(self, chat: str, text: str) -> int:
        """1 when posted. ZapZap closed or logged out: the note waits in `deploy_wa_pending` for the next looks."""
        try:
            await whatsapp.send(chat, text, os.environ.get("WHATSAPP_CDP") or "http://127.0.0.1:9222",
                                    os.environ.get("WHATSAPP_ACCOUNT", ""))
            return 1
        except Exception as e:
            retry = getattr(e, "retry", True)
            logger.warning("deploys: not posted in WhatsApp %r (%s)%s", chat, e, ", kept for later" if retry else "")
            if retry:
                pending = self._pending()
                pending.append({"chat": chat, "text": text})
                self.store.set_setting("deploy_wa_pending", json.dumps(pending[-PENDING_KEEP:], ensure_ascii=False))
            return 0

    def _pending(self) -> list[dict]:
        try:
            return json.loads(self.store.get_setting("deploy_wa_pending") or "[]")
        except ValueError:
            return []

    async def flush_whatsapp(self) -> None:
        """Send the notes that waited for ZapZap, oldest first; stop at the first that still cannot go."""
        pending = self._pending()
        while pending:
            note = pending[0]
            try:
                await whatsapp.send(note["chat"], note["text"], os.environ.get("WHATSAPP_CDP") or "http://127.0.0.1:9222",
                                    os.environ.get("WHATSAPP_ACCOUNT", ""))
            except Exception as e:
                if getattr(e, "retry", True):
                    break
                logger.warning("deploys: pending WhatsApp note maybe posted, dropped (%s)", e)
            pending.pop(0)
            self.store.set_setting("deploy_wa_pending", json.dumps(pending, ensure_ascii=False))

    async def write(self, project: str, env: str, changes: list[str], tone: str, promoted: bool) -> str | None:
        """The note with its header; "" when nothing is worth telling, None when the model did not answer."""
        where = "the production version, the one clients use" if env == "prod" else "the test version"
        fill = dict(project=project, where=where, nothing=NOTHING, promoted=PROMOTED if promoted else "",
                    personality=(self.settings.personality or prompts.PERSONALITY).strip())
        system = (SATIRE if tone == "satire" else PLAIN).format(**fill)
        try:
            reply = await self.llm.chat(model=self.settings.chat_model, temperature=0.9 if tone == "satire" else 0.3,
                                        max_tokens=400, messages=[{"role": "system", "content": system},
                                                                  {"role": "user", "content": "\n".join(changes)}])
        except Exception as e:
            logger.warning("deploys: note on %s not written (%s)", project, e)
            return None
        text = (reply.text or "").strip().strip('"')
        if not text:
            return None
        if re.fullmatch(rf"\W*{NOTHING}\W*", text, re.I):   # only the word: "• rien de spécial" is a note
            return ""
        text = re.sub(r"[ \t]*—[ \t]*", ", ", text)
        text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.M)
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        return f"{HEADER[env]} {project} · {env}\n{text}"
