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
the projects' workflows stay untouched. The first look at a branch only sets the marker, so no backlog is told.

A mobile release (a successful run of a `release-android*` or `release-ios*` workflow whose jobs all ran and whose
upload step names the production track or App Review: internal and TestFlight builds only reach testers) is told the
same way, with what changed since the previous release. And in a group
that follows deploys, the model can ask what was put online over a period (the `what_changed` tool, `report`)."""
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
from datetime import datetime, timezone

import httpx
from signalbot import ReadyHandler, SendMessage

from llmbot import openrouter, prompts, whatsapp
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
HEADER = {"prod": "🚀", "test": "🧪", "android": "📱", "ios": "📱"}
LABEL = {"android": "nouvelle version Android", "ios": "nouvelle version iOS"}
WHERE = {"prod": "the production version, the one clients use", "test": "the test version",
         "android": "a new version of the Android app, sent to Google Play (users get it once Google has reviewed it)",
         "ios": "a new version of the iPhone app, sent to the App Store (users get it once Apple has reviewed it)"}
RELEASE = re.compile(r"^release-(android|ios)", re.I)
# The step that sends a build to users ("Upload to the Play production track"); a project whose pushes go to
# "la voie internal" reaches testers only (measured 2026-12-11: 19 internal builds in a week)
TO_USERS = re.compile(r"\b(upload|envoi|send|publish|submit|deliver)\w*\b.*\b(production|app review)\b", re.I)
REPORT_MAX_HOURS = 24 * 90
REPORT_LINES = 150         # changes listed per environment in a report: the newest MAX_COMMITS with their text, then titles
RUN_PAGES = 10             # pages of 100 runs read at most for a report (GitHub serves 1000)
# Changes nobody using the product sees: a deploy made only of these is not told
INVISIBLE = re.compile(r"(^|/)(docs?|tests?|__tests__|e2e|\.github|\.claude|\.vscode|\.agents|graphify-out)/|\.(md|txt)$|\.(test|spec)\.\w+$"
                       r"|(^|/)(\.gitignore|\.editorconfig|LICENSE|CLAUDE\.md|AGENTS\.md)$", re.I)
_NOISE = re.compile(r"^(Merge (remote-tracking )?branch\b|Merge (pull request|branch) .* into |Co-Authored-By:|"
                    r"Signed-off-by:|Claude-Session:|🤖 Generated)", re.I)
# A commit the report leaves out by its title alone (the live notes check its files instead, one call per commit)
_UNSEEN_TITLE = re.compile(r"^(docs?|tests?|ci|chore|style|build)\b[^:]{0,40}:", re.I)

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

# A note that could not be written yet (GPU busy with a render, local model failing): the store keeps when it
# started waiting (`note_pending:<key>`), so the admin page can say so instead of the silence looking like a
# broken bot (ticket #33). Past the alert delay it is logged once and flagged on the page.
PENDING_PREFIX = "note_pending:"
PENDING_ALERT_MINUTES = 30


def pending_notes(store: Store | None, now: float | None = None) -> list[dict]:
    """Notes waiting to be written: label, minutes waited, and whether that is too long."""
    if store is None:
        return []
    now = time.time() if now is None else now
    out = []
    for key, value in store.settings_with_prefix(PENDING_PREFIX):
        if key.endswith(":alerted"):
            continue
        try:
            waited = (now - float(value)) / 60
        except ValueError:
            continue
        out.append({"note": key[len(PENDING_PREFIX):], "waiting_minutes": round(waited),
                    "waiting_too_long": waited >= PENDING_ALERT_MINUTES})
    return sorted(out, key=lambda n: -n["waiting_minutes"])


def note_waiting(store: Store | None, key: str, now: float | None = None) -> float:
    """Mark a note as waiting (first time only). Returns the minutes waited so far."""
    if store is None:
        return 0.0
    now = time.time() if now is None else now
    setting = PENDING_PREFIX + key
    first = store.get_setting(setting)
    if first is None:
        store.set_setting(setting, str(now))
        return 0.0
    waited = (now - float(first)) / 60
    if waited >= PENDING_ALERT_MINUTES and not store.get_setting(setting + ":alerted"):
        store.set_setting(setting + ":alerted", "1")
        logger.warning("note %s waiting %.0f min: still not written", key, waited)
    return waited


def note_done(store: Store | None, key: str) -> None:
    if store is None:
        return
    store.set_setting(PENDING_PREFIX + key, None)
    store.set_setting(PENDING_PREFIX + key + ":alerted", None)


async def note_chat(llm, settings, gpu_paused: bool, **kw):
    """One chat call for a background note (deploy or changelog).

    While the GPU serves something else, the local server must not be asked to load a model it cannot fit
    (ticket #33: one failed start every poll for a whole render): with the OpenRouter fallback on, the note
    goes there straight away; without it, None comes back and the caller leaves the note for the next look.
    Otherwise the call is the usual one, with the fallback-on-error the agent chats already get."""
    if gpu_paused:
        if not getattr(settings, "fallback_enabled", False):
            return None
        kw["model"] = settings.fallback_model
        return await llm.chat(**kw)
    token = openrouter.chat_fallback.set(bool(getattr(settings, "fallback_enabled", False)))
    try:
        return await llm.chat(**kw)
    finally:
        openrouter.chat_fallback.reset(token)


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


def change_lines(commits: list[dict], limit: int | None = MAX_COMMITS) -> list[str]:
    """What each commit says, without the merge plumbing: a pull request's merge keeps its title. The newest `limit`."""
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
    return out[-limit:] if limit else out


def env_of(workflow_path: str, branch: str) -> str | None:
    """test or prod for a deploy run: the workflow's file name when it says so, else the branch."""
    name = workflow_path.rsplit("/", 1)[-1].lower()
    if re.search(r"staging|preview|test", name):
        return "test"
    if re.search(r"prod", name):
        return "prod"
    return ENV_OF_BRANCH.get(branch)


def _file(path: str) -> str:
    return path.rsplit("/", 1)[-1].lower()


def _when(iso: str, tz=None) -> str:
    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return t.astimezone(tz or timezone.utc).strftime("%a %d/%m %H:%M")


def token_for(github_token: str, repo: str) -> str:
    """GITHUB_TOKEN is one token, or "owner=token,owner=token" (a fine-grained token covers a single owner)."""
    raw = github_token or ""
    if "=" not in raw:
        return raw
    tokens = dict(p.split("=", 1) for p in re.split(r"[,\s]+", raw) if "=" in p)
    owner = repo.split("/", 1)[0]
    return next((t for o, t in tokens.items() if o.lower() == owner.lower()), tokens.get("*", ""))


def all_feed_repos(text: str) -> list[str]:
    """Every unique repository followed in `deploy_feeds`, preserving first-seen order."""
    out: list[str] = []
    for f in parse_feeds(text):
        for r in f.repos:
            if r not in out:
                out.append(r)
    return out


def repos_of(store: Store, chat_id: str) -> list[str]:
    """The repositories a Signal chat follows, as the last look resolved them (empty: none)."""
    try:
        return list(json.loads(store.get_setting("deploy_chats") or "{}").get(chat_id) or [])
    except (ValueError, AttributeError):
        return []


def repos_for_chat(store: Store | None, settings, chat_id: str, chat_name: str | None = None) -> list[str]:
    """Repositories linked to a chat: direct match on live `deploy_feeds` first (Signal or WhatsApp), then
    resolved `deploy_chats` filtered by live `deploy_feeds` so removed repos drop immediately."""
    feeds = parse_feeds(getattr(settings, "deploy_feeds", ""))
    name_low = (chat_name or "").strip().lower()
    for f in feeds:
        if f.channel == "whatsapp":
            if chat_id == WA_PREFIX + f.chat or (
                    chat_id.startswith(WA_PREFIX) and name_low and f.chat.strip().lower() == name_low):
                return list(f.repos)
            continue
        if internal_id(f.chat) == chat_id or (name_low and f.chat.strip().lower() == name_low):
            return list(f.repos)
    if store is not None:
        live = set(all_feed_repos(getattr(settings, "deploy_feeds", "")))
        return [r for r in repos_of(store, chat_id) if r in live]
    return []


def only_invisible(files: list[dict]) -> bool:
    return bool(files) and len(files) < 300 and all(INVISIBLE.search(f.get("filename", "")) for f in files)


class DeployService(ReadyHandler):
    def __init__(self, store: Store, settings, llm, gpu_pause=None) -> None:
        self.store = store
        self.settings = settings
        self.llm = llm
        self.gpu_pause = gpu_pause   # the handler's GpuPause, shared: notes must not call the local model while paused
        self._workflows: dict[str, tuple[float, list[tuple[int, str]]]] = {}

    @property
    def _gpu_paused(self) -> bool:
        return bool(self.gpu_pause and getattr(self.gpu_pause, "paused", False))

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
            elif self.store.get_setting("deploy_chats") not in (None, "{}"):   # feeds removed: no more what_changed
                self.store.set_setting("deploy_chats", "{}")
            await asyncio.sleep(POLL_SECONDS)

    # ── GitHub ──────────────────────────────────────────────────────────────

    def token_for(self, repo: str) -> str:
        """GITHUB_TOKEN is one token, or "owner=token,owner=token" (a fine-grained token covers a single owner)."""
        return token_for(self.settings.github_token or "", repo)

    def _client(self, repo: str = "") -> httpx.AsyncClient:
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "signal-llm-bot",
                   "X-GitHub-Api-Version": "2022-11-28"}
        if token := self.token_for(repo):
            headers["Authorization"] = f"Bearer {token}"
        return httpx.AsyncClient(base_url="https://api.github.com", timeout=20, headers=headers,
                                 follow_redirects=True)

    async def workflows(self, gh, repo: str, now: float) -> list[tuple[int, str]]:
        """(id, path) of the repository's active workflows, read once an hour."""
        cached = self._workflows.get(repo)
        if cached and now - cached[0] < WORKFLOWS_TTL:
            return cached[1]
        r = await gh.get(f"/repos/{repo}/actions/workflows", params={"per_page": 100})
        r.raise_for_status()
        ids = [(w["id"], w.get("path", "")) for w in r.json().get("workflows", []) if w.get("state") == "active"]
        self._workflows[repo] = (now, ids)
        if not any(_file(p).startswith("deploy") for _, p in ids):
            logger.info("deploys: %s has no deploy* workflow, following default branch", repo)
        return ids

    async def deploy_workflows(self, gh, repo: str, now: float) -> list[tuple[int, str]]:
        return [(i, p) for i, p in await self.workflows(gh, repo, now) if _file(p).startswith("deploy")]

    async def release_workflows(self, gh, repo: str, now: float) -> list[tuple[int, str]]:
        return [(i, p) for i, p in await self.workflows(gh, repo, now) if RELEASE.match(_file(p))]

    async def _runs(self, gh, repo: str, wid: int, per_page: int, since: str | None = None) -> list[dict]:
        """A workflow's successful runs, newest first; with `since`, as many pages as it takes to go past that date."""
        out: list[dict] = []
        for page in range(1, (RUN_PAGES if since else 1) + 1):
            r = await gh.get(f"/repos/{repo}/actions/workflows/{wid}/runs",
                             params={"status": "success", "per_page": per_page, "page": page})
            r.raise_for_status()
            got = r.json().get("workflow_runs", [])
            out += got
            if len(got) < per_page or (since and min(run["created_at"] for run in got) < since):
                break
        return out

    async def branch_head(self, gh, repo: str) -> dict[str, list[dict]]:
        """Fallback when a repository has no deploy* workflow (e.g. webhook deploy): track main/master head."""
        for branch in ("main", "master"):
            r = await gh.get(f"/repos/{repo}/branches/{branch}")
            if r.status_code == 404:
                continue
            r.raise_for_status()
            c = r.json().get("commit") or {}
            sha = c.get("sha")
            if not sha:
                continue
            when = ((c.get("commit") or {}).get("committer") or {}).get("date") or ""
            return {branch: [{"head_branch": branch, "head_sha": sha, "event": "push",
                              "created_at": when, "env": "prod"}]}
        return {}

    async def deploy_runs(self, gh, repo: str, now: float, since: str | None = None) -> dict[str, list[dict]]:
        """Branch → its successful deploy runs, oldest first, for the branches that are an environment. A branch
        deployed to an environment other than its usual one (main to staging) is keyed "branch:env"; run["env"] is set."""
        wfs = await self.deploy_workflows(gh, repo, now)
        if not wfs:
            return await self.branch_head(gh, repo)
        runs: dict[str, list[dict]] = {}
        for wid, path in wfs:
            for run in await self._runs(gh, repo, wid, 100 if since else 20, since):
                b = run.get("head_branch") or ""
                if run.get("event") not in ("push", "workflow_dispatch"):   # a pull request run only plans
                    continue
                env = env_of(path, b)
                if env is None:
                    continue
                label = b if env == ENV_OF_BRANCH.get(b) else f"{b}:{env}"
                runs.setdefault(label, []).append({**run, "env": env})
        for rs in runs.values():
            rs.sort(key=lambda run: run["created_at"])
        return runs

    async def latest_deploys(self, gh, repo: str, now: float) -> dict[str, dict]:
        """Branch → its newest successful deploy run (see deploy_runs)."""
        return {label: rs[-1] for label, rs in (await self.deploy_runs(gh, repo, now)).items()}

    async def release_runs(self, gh, repo: str, wid: int, since: str | None = None) -> list[dict]:
        """A release workflow's successful runs, oldest first (pull request runs left out)."""
        return sorted((run for run in await self._runs(gh, repo, wid, 100 if since else 10, since)
                       if not str(run.get("event", "")).startswith("pull_request")), key=lambda run: run["id"])

    async def shipped(self, gh, repo: str, run: dict) -> bool:
        """A release run reached users when every job ran and succeeded (a skipped upload job sent nothing) and a
        successful step sends to production (an internal or TestFlight build only reaches testers)."""
        r = await gh.get(f"/repos/{repo}/actions/runs/{run['id']}/jobs", params={"per_page": 50})
        if r.status_code == 404:   # the run was deleted
            return False
        r.raise_for_status()       # GitHub in trouble: the marker stays, the next look tries again
        jobs = r.json().get("jobs") or []
        return (bool(jobs) and all(j.get("conclusion") == "success" for j in jobs)
                and any(st.get("conclusion") == "success" and TO_USERS.search(st.get("name") or "")
                        for j in jobs for st in j.get("steps") or []))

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
        self.save_chats(subscribers)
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
                try:
                    for wid, path in await self.release_workflows(gh, repo, now):
                        done += await self._release(bot, gh, repo, wid, path, chats)
                except httpx.HTTPError as e:
                    logger.warning("deploys: %s releases not read (%s)", repo, e)
        return done

    def save_chats(self, subscribers: dict[str, list[tuple[str, str]]]) -> None:
        """Signal chat → the repositories it follows, for the what_changed tool (only those chats, only those repos)."""
        chats: dict[str, list[str]] = {}
        for repo, subs in subscribers.items():
            for chat, _ in subs:
                if not chat.startswith(WA_PREFIX):
                    chats.setdefault(chat, []).append(repo)
        text = json.dumps(chats, sort_keys=True)
        if self.store.get_setting("deploy_chats") != text:
            self.store.set_setting("deploy_chats", text)

    async def _release(self, bot, gh, repo: str, wid: int, path: str, chats: list[tuple[str, str]]) -> int:
        """Tell a new release of a mobile app. The marker is "<newest run id seen> <commit of the last release>"."""
        key = f"release:{repo}:{path}"
        platform = RELEASE.match(_file(path)).group(1).lower()
        runs = await self.release_runs(gh, repo, wid)
        if not runs:
            return 0
        newest, mark = runs[-1], self.store.get_setting(key)
        if mark is None:   # first look: from now on, not the backlog
            self.store.set_setting(key, f"{newest['id']} {newest['head_sha']}")
            return 0
        last_id, _, last_sha = mark.partition(" ")
        new = [run for run in runs if run["id"] > int(last_id or 0)]
        if not new:
            return 0
        release = None
        for run in reversed(new):
            if await self.shipped(gh, repo, run):
                release = run
                break
        if release is None:   # runs that decided not to ship (no app change): nothing new for users
            self.store.set_setting(key, f"{newest['id']} {last_sha}")
            return 0
        sha = release["head_sha"]
        changes: list[str] = []
        if last_sha and last_sha != sha:
            r = await gh.get(f"/repos/{repo}/compare/{last_sha}...{sha}")
            if r.status_code != 404:   # 404: the old commit is gone (force push), start again from this release
                r.raise_for_status()
            if r.status_code == 200 and r.json().get("status") in ("ahead", "diverged"):
                changes = change_lines(await self.visible_commits(gh, repo, r.json().get("commits") or []))
        if not changes:   # the same code built again, or nothing a person sees
            logger.info("deploys: %s %s release %s, nothing to tell", repo, platform, sha[:7])
            self.store.set_setting(key, f"{newest['id']} {sha}")
            return 0
        name = repo.split("/", 1)[1]
        notes = {}
        for tone in sorted({t for _, t in chats}):
            text = await self.write(name, platform, changes, tone, False, pending_key=key)
            if text is None:   # the model did not answer: the next look tries again
                logger.warning("deploys: %s %s release left for the next look", repo, platform)
                return 0
            notes[tone] = text
        posted = await self._post(bot, repo, platform, chats, notes)
        logger.info("deploys: %s %s release %s -> %s %s", repo, platform, (last_sha or "?")[:7], sha[:7],
                    "told" if posted else "nothing told")
        self.store.set_setting(key, f"{newest['id']} {sha}")
        return posted

    # ── what changed over a period (the what_changed tool) ──────────────────

    async def report(self, repos: list[str], hours: float, env: str = "all", tz=None, now: float | None = None) -> str:
        """What was put online on these repositories over the last `hours`: per environment, the deploys and the
        changes they brought; then the app releases. Text for the model."""
        now = now if now is not None else time.time()
        hours = max(1.0, min(float(hours), REPORT_MAX_HOURS))
        since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - hours * 3600))
        parts = []
        for repo in repos:
            async with self._client(repo) as gh:
                try:
                    parts.extend(await self._report_repo(gh, repo, since, env, tz, now))
                except httpx.HTTPError as e:
                    parts.append(f"{repo}: could not be read ({type(e).__name__})")
        period = f"the last {hours:g} hours" if hours < 48 else f"the last {hours / 24:g} days"
        if not parts:
            return f"Nothing was put online on {', '.join(repos)} in {period}."
        return f"Put online in {period} (dates in group time):\n\n" + "\n\n".join(parts)

    async def _report_repo(self, gh, repo: str, since: str, env: str, tz, now: float) -> list[str]:
        out = []
        runs = await self.deploy_runs(gh, repo, now, since=since)
        for label in sorted(runs, key=lambda b: runs[b][-1]["env"] != "prod"):   # prod first
            rs = runs[label]
            where = rs[-1]["env"]
            if env in ("prod", "test") and where != env:
                continue
            inside = [run for run in rs if run["created_at"] >= since]
            if not inside:
                continue
            head = inside[-1]["head_sha"]
            before = [run for run in rs if run["created_at"] < since]
            commits, unread = None, 0
            if before:
                r = await gh.get(f"/repos/{repo}/compare/{before[-1]['head_sha']}...{head}")
                if r.status_code != 404:
                    r.raise_for_status()
                    commits = r.json().get("commits") or []
                    unread = max(0, (r.json().get("total_commits") or 0) - len(commits))
            if commits is None:   # no deploy before the period in the runs read: the commits of the period
                r = await gh.get(f"/repos/{repo}/commits", params={"sha": head, "since": since, "per_page": 100})
                r.raise_for_status()
                commits = list(reversed(r.json()))
                unread = int(len(commits) >= 100)
            every = [line for line in change_lines(commits, None) if not _UNSEEN_TITLE.match(line)]
            lines = every[-REPORT_LINES:]
            lines = [line.split("\n")[0] for line in lines[:-MAX_COMMITS]] + lines[-MAX_COMMITS:]
            cut = []
            if len(every) > len(lines):
                cut.append(f"{len(every) - len(lines)} older changes are not listed")
            if unread:
                cut.append("GitHub did not give every commit of the period")
            dates = ", ".join(_when(run["created_at"], tz) for run in inside[-5:])
            out.append(f"{repo} · {where} ({label.split(':')[0]}): {len(inside)} deploy(s), on {dates}\n"
                       + ("\n".join(f"- {line}" for line in lines) or "- (no change listed)")
                       + (f"\n(Incomplete list, say so: {'; '.join(cut)}.)" if cut else ""))
        if env in ("all", "prod"):
            try:
                out.extend(await self._report_releases(gh, repo, since, tz, now))
            except httpx.HTTPError as e:   # the deploys read above still stand
                out.append(f"{repo} · mobile app versions: could not be read ({type(e).__name__})")
        return out

    async def _report_releases(self, gh, repo: str, since: str, tz, now: float) -> list[str]:
        out = []
        for wid, path in await self.release_workflows(gh, repo, now):
            platform = RELEASE.match(_file(path)).group(1).lower()
            runs = [run for run in await self.release_runs(gh, repo, wid, since=since) if run["created_at"] >= since]
            shipped = []
            for i in range(0, len(runs), 10):   # ten at a time: a long period has dozens of runs
                ten = runs[i:i + 10]
                ok = await asyncio.gather(*(self.shipped(gh, repo, run) for run in ten))
                shipped += [run for run, yes in zip(ten, ok) if yes]
            if shipped:
                store = "Google Play" if platform == "android" else "the App Store"
                out.append(f"{repo} · {'Android' if platform == 'android' else 'iOS'} app: {len(shipped)} new "
                           f"version(s) sent to {store}, the last on {_when(shipped[-1]['created_at'], tz)}")
        return out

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
                text = await self.write(name, env, changes, tone, promoted, pending_key=key)
                if text is None:   # the model did not answer: the marker stays, the next look tries again
                    logger.warning("deploys: %s %s left for the next look", repo, branch)
                    return 0
                notes[tone] = text
            if env == "test":
                seen.update(c["sha"] for c in commits)
                self.store.set_setting(f"deploy_seen:{repo}", " ".join(list(seen)[-SEEN_KEEP:]))
        posted_any = await self._post(bot, repo, branch, chats, notes)
        logger.info("deploys: %s %s %s -> %s %s", repo, branch, before[:7], sha[:7], "told" if posted_any else "nothing told")
        self.store.set_setting(key, sha)
        return posted_any

    async def _post(self, bot, repo: str, what: str, chats: list[tuple[str, str]], notes: dict[str, str]) -> int:
        """Post each chat its note (by tone). 1 when at least one went out."""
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
                logger.warning("deploys: %s %s not posted in a chat (%s)", repo, what, type(e).__name__)
                continue
            posted_any = 1
            if getattr(posted, "timestamp", None):
                self.store.add(StoredMessage(chat_id=chat, ts=int(posted.timestamp), author_id=self.settings.phone_number,
                                             author_name=self.settings.bot_name, kind=KIND_BOT, text=text))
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

    async def write(self, project: str, env: str, changes: list[str], tone: str, promoted: bool,
                    pending_key: str | None = None) -> str | None:
        """The note with its header; "" when nothing is worth telling, None when the model did not answer
        (the note then waits: marked pending for the admin page, retried at the next look)."""
        fill = dict(project=project, where=WHERE[env], nothing=NOTHING, promoted=PROMOTED if promoted else "",
                    personality=(self.settings.personality or prompts.PERSONALITY).strip())
        system = (SATIRE if tone == "satire" else PLAIN).format(**fill)
        key = pending_key or f"deploy:{project}:{env}"
        try:
            reply = await note_chat(self.llm, self.settings, self._gpu_paused,
                                    model=self.settings.chat_model,
                                    temperature=0.9 if tone == "satire" else 0.3, max_tokens=400,
                                    messages=[{"role": "system", "content": system},
                                              {"role": "user", "content": "\n".join(changes)}])
        except Exception as e:
            logger.warning("deploys: note on %s not written (%s)", project, e)
            note_waiting(self.store, key)
            return None
        if reply is None:   # GPU busy and no fallback: the local model was not called at all
            waited = note_waiting(self.store, key)
            logger.info("deploys: note on %s waits for the GPU (waiting %.0f min)", project, waited)
            return None
        text = (reply.text or "").strip().strip('"')
        if not text:
            note_waiting(self.store, key)
            return None
        note_done(self.store, key)
        if re.fullmatch(rf"\W*{NOTHING}\W*", text, re.I):   # only the word: "• rien de spécial" is a note
            return ""
        text = re.sub(r"[ \t]*—[ \t]*", ", ", text)
        text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.M)
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        return f"{HEADER[env]} {project} · {LABEL.get(env, env)}\n{text}"
