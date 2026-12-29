"""The admin web page: configure the bot without touching the .env.

A small stdlib HTTP server in a thread of its own, started only when ADMIN_TOKEN is set.
It reads and writes the same LiveSettings the bot runs with, so most changes apply at once.
Nothing here ever sends a secret back to the browser: it only says whether one is set."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import io
import json
import logging
import os
import re
import secrets
import signal
import threading
import time
from dataclasses import replace
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.parse
from urllib.parse import parse_qs, urlparse

import httpx

from llmbot import deploys
from llmbot import runtime_config as rc
from llmbot import faces, stats, webtools
from types import SimpleNamespace

from llmbot.agent import tools_for

# what the owner is offered in private, to tell which switched-on tool is really offered
OWNER_IN_PRIVATE = SimpleNamespace(owner=True, private=True, groups={"any": "any"})
from llmbot.config import LiveSettings, Settings
from llmbot.openrouter import BASE_URL, OpenRouter
from llmbot.store import Store

logger = logging.getLogger("llmbot.admin")

PAGE = Path(__file__).parent / "static" / "admin.html"
# What makes the page installable as an app (PWA): public like the page itself, no secret inside.
APP_FILES = {
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/sw.js": ("sw.js", "text/javascript; charset=utf-8"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
    "/icon-maskable-512.png": ("icon-maskable-512.png", "image/png"),
    "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
    "/favicon.ico": ("icon-192.png", "image/png"),
    "/fonts/Geist.woff2": ("fonts/Geist.woff2", "font/woff2"),
    "/fonts/GeistMono.woff2": ("fonts/GeistMono.woff2", "font/woff2"),
}
COOKIE = "signalbot_admin"
SESSION_SECONDS = 7 * 86400
MAX_BODY = 64_000
MAX_PHOTO_BODY = 4_000_000   # a photo sent from the People page (resized in the browser first)
LOGIN_FAILS = 5
LOGIN_LOCK_SECONDS = 60
CATALOG_TTL = 1800

# label, one-line help (English: this page is read by a person), group
TOOL_INFO = {
    "generate_image": ("Create images", "Draws or edits an image on request, on the image engine (a hosted one bills per image).", "Images"),
    "send_gif": ("Send a GIF", "Reacts with an animated GIF found on Klipy. Free.", "Images"),
    "make_meme": ("Make a meme", "Replies with a meme (Drake, Distracted Boyfriend…) captioned on the requested subject, using memegen.link. Free.", "Images"),
    "web_search": ("Search the web", "Finds recent information (scores, prices, news) with DuckDuckGo. Free.", "Internet"),
    "read_page": ("Read a link", "Reads a web page pasted in the group to summarise it. Free.", "Internet"),
    "get_weather": ("Weather", "Weather for today and the next three days for a city, with Open-Meteo. Free.", "Internet"),
    "get_time": ("Time elsewhere", "Tells the time in another city of the world.", "Utilities"),
    "calculate": ("Calculator", "Does the maths exactly: splitting a restaurant bill, percentages, conversions.", "Utilities"),
    "pick_random": ("Pick at random", "Coin flip, dice, a random choice between several options: the model cannot do randomness on its own.", "Utilities"),
    "search_messages": ("Find a message", "Searches by keywords for what someone said earlier in the conversation.", "Conversation"),
    "rank_members": ("Who is the most…", "Answers \u201cwho is the most X\u201d from what each member's messages mean (an embedding model reads them), not from who writes most.", "Conversation"),
    "member_stats": ("Count who says what", "Counts each member's messages, most used words, expressions and laughs, so the bot never guesses them.", "Conversation"),
    "remind": ("Reminders", "Schedules a message in the group at a given time (\u201cremind us at 8 pm\u201d). Reminders survive a restart.", "Conversation"),
    "remember_who": ("Remember who is who", "When someone says who somebody is (\u201cOT is Oscar\u201d), adds it to the People list of the Behavior page.", "Conversation"),
    "remember_face": ("Photos of people", "The owner sends a photo and says who it is: the bot keeps it and uses it for that person's face in images and memes. The photos go to the image model like any edited photo.", "Images"),
    "send_to_group": ("Post in a group from private", "The owner asks in private for a meme or an image about people of a group: the bot posts it in that group and answers in private, so the group does not see it coming.", "Images"),
    "what_changed": ("What changed in prod", "In a group that follows deploys, answers \u201cwhat changed in prod this week?\u201d from the project's deploys and app releases on GitHub.", "Projects"),
    "list_issues": ("List and search issues", "Lists or searches GitHub issues in the repositories of a project group.", "Projects"),
    "project_status": ("Project PR and CI status", "Shows open pull requests, recent failed workflows and top open issues for the group's repositories.", "Projects"),
    "create_issue": ("Create GitHub issue", "Files a GitHub issue from a message or thread after checking for duplicates and validating labels.", "Projects"),
    "comment_issue": ("Comment on GitHub issue", "Appends context or updates from Signal to an existing GitHub issue.", "Projects"),
    "get_spend": ("Bot cost", "Says how much the bot has cost today and over 30 days.", "Utilities"),
}
ALWAYS_ON = ("get_history", "Reread the history", "Finds what was said earlier in the group.", "Utilities")


class _Server(ThreadingHTTPServer):
    request_queue_size = 128   # a burst of requests (icons, thumbnails) overflowed the default backlog of 5: the browser retried each refused connection 1 s later
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        """A browser that closes the tab mid-answer is not an error worth a traceback on stderr."""
        import sys
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            logger.debug("admin: client %s went away (%s)", client_address[0], type(exc).__name__)
        else:
            logger.exception("admin: request from %s failed", client_address[0])


class AdminService:
    def __init__(self, live: LiveSettings, base_env: Settings, store: Store, llm: OpenRouter, handler,
                 started_at: float | None = None) -> None:
        self.live = live
        self.base_env = base_env          # the .env alone, to show where each value comes from
        self.store = store
        self.llm = llm
        self.handler = handler
        self.started_at = started_at or time.time()
        self.started_with = live.snapshot  # what the running process was built with, to tell what waits for a restart
        self._lock = threading.Lock()      # one change at a time; also guards the sessions below
        # sessions: sha256 of the cookie -> expiry, kept in data_dir so a restart of the bot does not sign the page out
        # (the installed phone app asked for the password again after every restart)
        self._sessions: dict[str, float] = self._load_sessions()
        self._fails: dict[str, tuple[int, float]] = {}
        self._catalog: tuple[float, dict] | None = None
        self.server: _Server | None = None

    # ── lifecycle ───────────────────────────────────────────────────────────

    def start(self) -> _Server:
        s = self.live.snapshot
        service = self

        class Handler(_Handler):
            admin = service

        self.server = _Server((s.admin_host, s.admin_port), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, name="admin-page", daemon=True).start()
        logger.info("admin page on http://%s:%s", s.admin_host, self.server.server_address[1])
        return self.server

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    # ── authentication ──────────────────────────────────────────────────────

    def _sessions_file(self) -> Path:
        return Path(self.base_env.data_dir) / "admin_sessions.json"

    def _load_sessions(self) -> dict[str, float]:
        try:
            now = time.time()
            raw = json.loads(self._sessions_file().read_text())
            return {k: float(v) for k, v in raw.items() if isinstance(k, str) and len(k) == 64 and float(v) > now}
        except (OSError, ValueError, AttributeError):
            return {}

    def _save_sessions(self) -> None:
        """Atomic write, owner-only. Hashes only: the file never holds a usable cookie."""
        f = self._sessions_file()
        try:
            if not f.parent.is_dir():
                return
            tmp = f.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as out:
                json.dump(self._sessions, out)
            os.replace(tmp, f)
        except OSError:
            logger.warning("admin: sessions not saved to %s", f)

    @staticmethod
    def _key(sid: str) -> str:
        return hashlib.sha256(sid.encode()).hexdigest()

    def login(self, token: str, ip: str) -> str | None:
        """A new session id when the token is right; None when it is wrong. Five wrong tries lock the address for a minute."""
        now = time.time()
        with self._lock:
            fails, until = self._fails.get(ip, (0, 0.0))
            if until > now:
                raise PermissionError(f"Too many attempts. Try again in {int(until - now) + 1} s.")
            expected = self.live.admin_token.encode()
            if expected and hmac.compare_digest(token.encode(), expected):
                self._fails.pop(ip, None)
                self._sessions = {k: v for k, v in self._sessions.items() if v > now}
                sid = secrets.token_urlsafe(32)
                self._sessions[self._key(sid)] = now + SESSION_SECONDS
                self._save_sessions()
                return sid
            fails += 1
            self._fails[ip] = (0, now + LOGIN_LOCK_SECONDS) if fails >= LOGIN_FAILS else (fails, 0.0)
            return None

    def valid_session(self, sid: str | None) -> bool:
        with self._lock:
            return bool(sid) and self._sessions.get(self._key(sid), 0) > time.time()

    def logout(self, sid: str | None) -> None:
        with self._lock:
            if sid and self._sessions.pop(self._key(sid), None) is not None:
                self._save_sessions()

    # ── state shown on the page ─────────────────────────────────────────────

    def state(self) -> dict:
        s = self.live.snapshot
        overrides = rc.load(self.store)
        saved = rc.apply(self.base_env, overrides)  # what the next start will run with; differs from `s` only for restart fields
        fields = {}
        for key, f in rc.FIELDS.items():
            value = getattr(saved, key)
            entry = {"kind": f.kind, "live": f.live, "source": "page" if key in overrides else "env",
                     "env_value": None if key in rc.SECRETS else getattr(self.base_env, key)}
            if key in rc.SECRETS:
                entry.update(is_set=bool(value), hint=_hint(value),
                             env_set=bool(getattr(self.base_env, key)))
                entry["value"] = None
            else:
                entry["value"] = list(value) if isinstance(value, list) else value
            fields[key] = entry
        pending = [k for k, f in rc.FIELDS.items()
                   if not f.live and getattr(saved, k) != getattr(self.started_with, k)]
        return {
            "status": self._status(s),
            "fields": fields,
            "tools": self._tools(s),
            "restart_pending": pending,
            "auth": not auth_off(),   # false: no sign-in, the page hides « Sign out »
            "tool_switches": rc.TOOL_SWITCHES,
        }

    def _status(self, s: Settings) -> dict:
        db = self.store._db
        day = int((time.time() - 86400) * 1000)
        month = int((time.time() - 30 * 86400) * 1000)
        with self._lock:
            n_messages = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            n_chats = db.execute("SELECT COUNT(DISTINCT chat_id) FROM messages").fetchone()[0]
            last = db.execute("SELECT MAX(ts) FROM messages").fetchone()[0]
            cost_day = self.store.cost_since(day)
            cost_month = self.store.cost_since(month)
        return {
            "bot_name": s.bot_name,
            "uptime_seconds": int(time.time() - self.started_at),
            "provider": s.provider,
            "endpoint": _hide_credentials(s.local_base_url or s.chat_base_url) or "openrouter.ai",
            "chat_model": s.chat_model,
            "fallback_model": s.fallback_model if s.fallback_enabled else "",
            "messages": n_messages, "chats": n_chats, "last_message_ts": last,
            "cost_24h": round(cost_day, 4), "cost_30d": round(cost_month, 4),
            "signal_service": s.signal_service, "phone_number": s.phone_number,
            "pending_notes": deploys.pending_notes(self.store),   # notes waiting on the GPU/model (#33)
        }

    def _tools(self, s: Settings) -> list[dict]:
        repos = deploys.all_feed_repos(s.deploy_feeds)
        req = SimpleNamespace(owner=True, private=True, groups={"any": "any"}, deploy_repos=repos)
        offered = {t["function"]["name"] for t in tools_for(s, req)}
        out = [{"name": ALWAYS_ON[0], "label": ALWAYS_ON[1], "help": ALWAYS_ON[2], "group": ALWAYS_ON[3],
                "enabled": True, "locked": True, "reason": ""}]
        for name in rc.TOOL_SWITCHES:
            label, help_, group = TOOL_INFO[name]
            wanted = s.tool_enabled(name)
            reason = ""
            if wanted and name not in offered:
                if name == "generate_image":
                    reason = "Pick an image model under Provider."
                elif name == "send_gif":
                    reason = "The Klipy key is missing."
                elif name in ("what_changed", "list_issues", "project_status"):
                    reason = "Only in the groups listed under Deploy updates."
                elif name in ("create_issue", "comment_issue"):
                    reason = ("Issue writing is turned off under Account and groups."
                              if s.project_issue_access == "off"
                              else "Only in the groups listed under Deploy updates.")
                elif name in {t["function"]["name"] for t in webtools.TOOLS} | {"make_meme"}:
                    reason = "Web tools are switched off (master switch)."
            out.append({"name": name, "label": label, "help": help_, "group": group, "enabled": wanted,
                        "locked": False, "reason": reason, "working": name in offered})
        return out

    # ── changing settings ───────────────────────────────────────────────────

    def apply_changes(self, body: dict) -> dict:
        with self._lock:
            overrides = rc.load(self.store)
            for key in body.get("reset") or []:
                if key not in rc.FIELDS:
                    raise rc.ConfigError(f"Unknown setting: {key}")
                overrides.pop(key, None)
            for key in body.get("clear_secrets") or []:
                if key not in rc.SECRETS:
                    raise rc.ConfigError(f"This setting is not an API key: {key}")
                overrides[key] = ""
            for key, raw in (body.get("changes") or {}).items():
                value = rc.coerce(key, raw)
                if key == "disabled_tools":
                    value = rc.validate_disabled_tools(value)
                if key in rc.SECRETS and value == "":
                    continue  # an empty box means "keep the key", clearing is explicit
                overrides[key] = value
            for key in list(overrides):  # a value equal to the .env is not an override
                env_value = getattr(self.base_env, key)
                if overrides[key] == (list(env_value) if isinstance(env_value, list) else env_value):
                    del overrides[key]
            before_saved = rc.apply(self.base_env, rc.load(self.store))
            effective = rc.apply(self.base_env, overrides)
            warnings = rc.check(effective)
            old = self.live.snapshot
            rc.save(self.store, overrides)
            # the running bot takes only what can change under its feet; the rest waits for the next start
            running = replace(effective, **{k: getattr(self.started_with, k) for k, f in rc.FIELDS.items() if not f.live})
            self.live.replace_with(running)
            changed = rc.changed_keys(before_saved, effective)
            self._after_apply(old, running)
        logger.info("admin: changed %s", ", ".join(changed) or "nothing")  # names only, never values
        return {"changed": changed, "warnings": warnings}

    def _after_apply(self, old: Settings, new: Settings) -> None:
        if ((old.local_base_url, old.openrouter_api_key, old.openrouter_fallback, old.fallback_model)
                != (new.local_base_url, new.openrouter_api_key, new.openrouter_fallback, new.fallback_model)):
            self.llm.reconfigure(**new.client_arguments())
        if (old.bot_name, old.bot_aliases, old.timezone) != (new.bot_name, new.bot_aliases, new.timezone):
            self.handler.refresh()

    # ── tests ───────────────────────────────────────────────────────────────

    def test_provider(self, base_url: str | None, api_key: str | None) -> dict:
        """Try a provider with the values on the page (not saved yet) or, for a secret left empty, the saved ones."""
        s = self.live.snapshot
        base = s.local_base_url if base_url is None else base_url
        key = api_key or s.openrouter_api_key
        custom = not base and not api_key and s.chat_base_url
        headers = {}
        if custom:
            base, headers = s.chat_base_url, {"Authorization": f"Bearer {s.chat_api_key}"} if s.chat_api_key else {}
        try:
            if base:
                base = rc.coerce("local_base_url", base)
                r = httpx.get(base + "/models", headers=headers, timeout=8)
                r.raise_for_status()
                body = r.json()
                data = body.get("data") if isinstance(body, dict) else None
                models = sorted({m.get("id") for m in (data if isinstance(data, list) else []) if isinstance(m, dict) and m.get("id")})
                return {"ok": True, "message": f"The server responds ({len(models)} model{'' if len(models) == 1 else 's'} available).", "models": models}
            if not key:
                return {"ok": False, "message": "No OpenRouter key to try."}
            r = httpx.get(BASE_URL + "/key", headers={"Authorization": f"Bearer {key}"}, timeout=8)
            if r.status_code in (401, 403):
                return {"ok": False, "message": "OpenRouter rejects this key."}
            r.raise_for_status()
            return {"ok": True, "message": "OpenRouter accepts the key.", "models": []}
        except rc.ConfigError as e:
            return {"ok": False, "message": str(e)}
        except (httpx.HTTPError, ValueError) as e:
            return {"ok": False, "message": f"No response ({type(e).__name__}). Check the address and that the server is running."}

    def models_catalog(self) -> dict:
        """Model ids OpenRouter offers, for the suggestions in the model boxes (cached)."""
        now = time.time()
        if self._catalog and now - self._catalog[0] < CATALOG_TTL:
            return self._catalog[1]
        try:
            r = httpx.get(BASE_URL + "/models", timeout=10)
            r.raise_for_status()
            chat, image, audio = [], [], []
            for m in r.json().get("data", []):
                arch = m.get("architecture") or {}
                mid = m.get("id")
                if not mid:
                    continue
                if "image" in (arch.get("output_modalities") or []):
                    image.append(mid)
                if "audio" in (arch.get("input_modalities") or []):
                    audio.append(mid)
                if "text" in (arch.get("output_modalities") or ["text"]):
                    chat.append(mid)
            catalog = {"chat": sorted(chat), "image": sorted(image), "audio": sorted(audio)}
        except (httpx.HTTPError, ValueError):
            catalog = {"chat": [], "image": [], "audio": []}
        self._catalog = (now, catalog)
        return catalog

    def test_tool(self, name: str, text: str) -> dict:
        s = self.live.snapshot
        if name == "get_spend":
            db_day = int((time.time() - 86400) * 1000)
            return {"ok": True, "text": f"Last 24 h: ${self.store.cost_since(db_day):.3f}."}
        if name == "send_gif":
            if not s.klipy_api_key:
                return {"ok": False, "text": "The Klipy key is missing."}
            data, message = asyncio.run(webtools.find_gif(text or "hello", s.klipy_api_key))
            if data is None:
                return {"ok": False, "text": message}
            return {"ok": True, "text": f"GIF found ({len(data) // 1024} KB).",
                    "gif": "data:image/gif;base64," + base64.b64encode(data).decode() if len(data) < 3_000_000 else None}
        if name == "make_meme":
            data, message = asyncio.run(webtools.make_meme("drake", [x.strip() for x in text.split(",")][:2]))
            if data is None:
                return {"ok": False, "text": message}
            return {"ok": True, "text": f"Meme made ({len(data) // 1024} KB).",
                    "gif": "data:image/png;base64," + base64.b64encode(data).decode()}
        if name not in {t["function"]["name"] for t in webtools.TOOLS}:
            return {"ok": False, "text": "This tool cannot be tried from here."}
        if name == "pick_random":
            args = {"choices": [c.strip() for c in text.split(",") if c.strip()]}
        else:
            arg = {"web_search": "query", "read_page": "url", "get_weather": "city", "get_time": "timezone",
                   "calculate": "expression"}[name]
            args = {arg: text}
        out = asyncio.run(webtools.run(name, args, None))
        failed = out.startswith(("Search failed", "Refused", "Cannot", "Unknown", "No place", "Could not", "Weather service",
                                 "Only full", "A query", "A city", "An expression", "Division", "Too many", "The page"))
        return {"ok": not failed, "text": out[:2500]}

    # ── people: a photo per person, for their face in images (owner, 2026-12-04) ──

    def _signal_groups(self) -> dict[str, str]:
        """Internal group id -> name, from signal-cli; empty when it does not answer."""
        s = self.live.snapshot
        try:
            r = httpx.get(f"http://{s.signal_service}/v1/groups/{urllib.parse.quote(s.phone_number)}", timeout=5)
            r.raise_for_status()
            return {(g.get("internal_id") or g["id"]): (g.get("name") or "").strip() for g in r.json()}
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return {}

    def people(self) -> dict:
        """Everyone the bot saw write in a group, with their names, their groups and whether a photo is saved;
        and the photos saved for someone it never saw write."""
        s = self.live.snapshot
        groups = self._signal_groups()
        db = self.store._db
        rows = db.execute("SELECT author_id, author_name, chat_id, MAX(ts) AS last FROM messages WHERE kind != 'bot' "
                          "AND author_id != ? GROUP BY author_id, author_name, chat_id ORDER BY last DESC",
                          (s.phone_number,)).fetchall()
        saved = self.store.faces()
        people: dict[str, dict] = {}
        for r in rows:
            in_group = r["chat_id"] in groups if groups else r["chat_id"].endswith("=")
            if not in_group or r["author_name"] == s.bot_name:
                continue
            p = people.setdefault(r["author_id"], {"person": r["author_id"], "names": [], "groups": [], "last": r["last"]})
            if r["author_name"] not in p["names"]:
                p["names"].append(r["author_name"])
            name = groups.get(r["chat_id"]) or "a group"
            if name not in p["groups"]:
                p["groups"].append(name)
        nick = [[x.strip() for x in re.sub(r"\s*\(.*?\)", "", line).split("=") if x.strip()]
                for line in (s.people or "").splitlines()]
        out = []
        for p in people.values():
            folded = {n.lower() for n in p["names"]}
            others = [n for line in nick if folded & {x.lower() for x in line} for n in line if n.lower() not in folded]
            face = saved.get(p["person"])
            out.append({**p, "nicknames": list(dict.fromkeys(others)), "photo": face is not None,
                        "photo_ts": face["ts"] if face else None})
        for key, face in saved.items():
            if key not in people:   # a character added on this page, or someone saved in chat who never wrote
                aliases = [a.strip() for a in (face["aliases"] or "").split(",") if a.strip()]
                out.append({"person": key, "names": [face["name"]], "nicknames": aliases, "groups": [], "last": None,
                            "photo": True, "photo_ts": face["ts"], "character": True})
        out.sort(key=lambda p: (bool(p.get("character")), not p["photo"], p["names"][0].lower()))
        return {"people": out, "signal": bool(groups)}

    def save_character(self, person: str, name: str, aliases, photo: str) -> dict:
        """A character of the memes who is not a member (a celebrity, a pet, a running joke): a name, other names,
        a photo. New: the photo is required. Existing (person given): names change, the photo only if sent."""
        name = " ".join(str(name or "").split())[:80]
        if not name:
            raise rc.ConfigError("Give the character a name.")
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        aliases = ", ".join(dict.fromkeys(a for a in (" ".join(str(x).split())[:80] for x in aliases or [])
                                          if a and a.lower() != name.lower()))[:400]
        people = self.people()["people"]
        wanted = {stats._fold(name), *(stats._fold(a) for a in aliases.split(", ") if a)}
        for p in people:
            if p["person"] != person and wanted & {stats._fold(n) for n in p["names"] + p["nicknames"]}:
                raise rc.ConfigError(f"That name is already {p['names'][0]}: change it on their row.")
        saved = self.store.faces()
        if person:
            if person not in saved or not person.startswith("name:"):
                raise rc.ConfigError("Unknown character.")
            self.store.rename_face(person, name, aliases)
            if photo:
                self.set_person_photo(person, name, photo, aliases=aliases)
            return {"ok": True, "person": person}
        if not photo:
            raise rc.ConfigError("Add a photo of the character.")
        key = "name:" + stats._fold(name)
        while key in saved:   # a character renamed keeps its first key: never overwrite it
            key += "+"
        self.set_person_photo(key, name, photo, aliases=aliases, new=True)
        return {"ok": True, "person": key}

    def person_photo(self, person: str) -> tuple[bytes, str] | None:
        face = self.store.faces().get(person)
        if face is None or not Path(face["path"]).exists():
            return None
        return Path(face["path"]).read_bytes(), face["content_type"]

    def set_person_photo(self, person: str, name: str, data_url_: str, aliases: str | None = None,
                         new: bool = False) -> dict:
        m = re.fullmatch(r"data:(image/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)", data_url_ or "")
        if not person or not m:
            raise rc.ConfigError("Send a JPEG, PNG or WebP photo.")
        known = new or person in {p["person"] for p in self.people()["people"]}
        if not known:
            raise rc.ConfigError("Unknown person.")
        data = base64.b64decode(m.group(2))
        if len(data) > 3_000_000:
            raise rc.ConfigError("Photo too large (3 MB max).")
        try:   # a text file renamed .jpg was saved as a photo (2026-12-04)
            from PIL import Image
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
        except Exception:
            raise rc.ConfigError("This file is not a photo: send a JPEG, PNG or WebP.") from None
        path = faces.save_face(self.live.snapshot.data_dir, person, data, m.group(1))
        self.store.set_face(person, " ".join(str(name).split())[:80] or person, str(path), m.group(1), aliases)
        return {"ok": True}

    def delete_person_photo(self, person: str) -> dict:
        path = self.store.delete_face(person)
        if path:
            Path(path).unlink(missing_ok=True)
        return {"ok": path is not None}

    def signal_status(self) -> dict:
        s = self.live.snapshot
        base = f"http://{s.signal_service}"
        # registered: True / False, or None when the account list could not be read (never shown as connected)
        out: dict = {"service": s.signal_service, "phone_number": s.phone_number, "reachable": False, "accounts": [],
                     "registered": None}
        try:
            out["reachable"] = httpx.get(base + "/v1/health", timeout=3).is_success
            if out["reachable"]:
                acc = httpx.get(base + "/v1/accounts", timeout=3).json()
                # older signal-cli-rest-api lists numbers, newer ones objects {"number": …, "aci": …}
                numbers = [a.get("number") if isinstance(a, dict) else a for a in (acc if isinstance(acc, list) else [])]
                out["accounts"] = [n for n in numbers if isinstance(n, str) and n]
                out["registered"] = s.phone_number in out["accounts"]
        except (httpx.HTTPError, ValueError):
            pass
        return out

    def signal_qr(self) -> bytes | None:
        s = self.live.snapshot
        try:
            r = httpx.get(f"http://{s.signal_service}/v1/qrcodelink", params={"device_name": s.bot_name or "llm-bot"}, timeout=10)
            return r.content if r.is_success and r.headers.get("content-type", "").startswith("image/") else None
        except httpx.HTTPError:
            return None

    def restart(self) -> None:
        """Ask the process to stop the way a deploy does (answers in progress are finished first).
        The container's restart policy brings it back."""
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()


def _hide_credentials(url: str) -> str:
    """http://user:pass@host/x -> http://host/x (the overview shows the address to anyone looking over a shoulder)."""
    return re.sub(r"^(https?://)[^/@\s]*@", r"\1", url)


def _hint(secret: str) -> str:
    return ("…" + secret[-4:]) if len(secret) >= 12 else ("•" * len(secret))



# Who may show the admin page inside a frame: itself, plus the origins in ADMIN_FRAME_ANCESTORS (space separated),
# e.g. a launcher page that groups your tools in one window. Empty: nobody else.
FRAME_ANCESTORS = " ".join(["'self'", *os.environ.get("ADMIN_FRAME_ANCESTORS", "").split()])


def auth_off() -> bool:
    """ADMIN_AUTH=off: the page needs no password (it is reachable only over a private network you alone use, such as
    a tailnet). Changes still need the page's own X-Admin header, which another site cannot send."""
    return os.environ.get("ADMIN_AUTH", "").strip().lower() in ("off", "none", "0", "false", "no")

class _Handler(BaseHTTPRequestHandler):
    admin: AdminService
    server_version = "llm-bot-admin"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:  # the default logger prints every request line; keep the log quiet
        pass

    # helpers
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
                         f"frame-ancestors {FRAME_ANCESTORS}")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data, extra: dict | None = None) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", extra)

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        limit = MAX_PHOTO_BODY if urlparse(self.path).path in ("/api/people/photo", "/api/people/character") else MAX_BODY
        if not 0 <= n <= limit:
            self.close_connection = True   # the body is not read: this connection cannot be reused
            raise rc.ConfigError("Invalid request.")
        raw = self.rfile.read(n) if n else b"{}"
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise rc.ConfigError("Invalid request.")
        return data

    def _session(self) -> str | None:
        jar = SimpleCookie(self.headers.get("Cookie", ""))
        return jar[COOKIE].value if COOKIE in jar else None

    def _authed(self) -> bool:
        return auth_off() or self.admin.valid_session(self._session())

    def _behind_proxy(self) -> bool:
        """Proxied by a server on this machine (`tailscale serve`): only then are its
        X-Forwarded-* headers believed, a remote client could write anything there."""
        return self.client_address[0] in ("127.0.0.1", "::1")

    def _client_ip(self) -> str:
        """Who is signing in, for the lockout. Behind `tailscale serve` every request comes
        from 127.0.0.1: the visitor's tailnet address is the last X-Forwarded-For entry, so
        one person's wrong passwords no longer lock everyone out."""
        forwarded = self.headers.get("X-Forwarded-For", "") if self._behind_proxy() else ""
        return forwarded.split(",")[-1].strip() or self.client_address[0]

    def _https(self) -> bool:
        return self._behind_proxy() and self.headers.get("X-Forwarded-Proto", "") == "https"

    def _same_site(self) -> bool:
        """Changes only come from the page itself: a custom header a foreign site cannot add."""
        return self.headers.get("X-Admin") == "1"

    # routes
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            # the page takes its theme from these origins when one of them frames it
            origins = FRAME_ANCESTORS.removeprefix("'self'").strip()
            self._send(200, PAGE.read_bytes().replace(b"__FRAME_ORIGINS__", html.escape(origins).encode()), "text/html; charset=utf-8")
            return
        if path == "/healthz":
            self._json(200, {"ok": True})
            return
        if path in APP_FILES:
            name, ctype = APP_FILES[path]
            self._send(200, (PAGE.parent / name).read_bytes(), ctype)
            return
        if not self._authed():
            self._json(401, {"error": "Sign-in required."})
            return
        if path == "/api/state":
            self._json(200, self.admin.state())
        elif path == "/api/signal":
            self._json(200, self.admin.signal_status())
        elif path == "/api/models":
            self._json(200, self.admin.models_catalog())
        elif path == "/api/people":
            self._json(200, self.admin.people())
        elif path == "/api/people/photo":
            photo = self.admin.person_photo(parse_qs(urlparse(self.path).query).get("person", [""])[0])
            if photo is None:
                self._json(404, {"error": "No photo."})
            else:
                self._send(200, *photo)
        elif path == "/api/signal/qr":
            png = self.admin.signal_qr()
            if png is None:
                self._json(502, {"error": "The QR code is not available (signal-cli is not responding)."})
            else:
                self._send(200, png, "image/png")
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        self._write("POST")

    def do_PUT(self) -> None:
        self._write("PUT")

    def _write(self, method: str) -> None:
        path = urlparse(self.path).path
        try:
            body = self._body()  # always read the body first: an unread one would be taken for the next request
            if not self._same_site():
                self._json(403, {"error": "Request refused."})
                return
            if path == "/api/login" and method == "POST":
                ip = self._client_ip()
                try:
                    sid = self.admin.login(str(body.get("token") or ""), ip)
                except PermissionError as e:
                    self._json(429, {"error": str(e)})
                    return
                if sid is None:
                    self._json(401, {"error": "Wrong password."})
                    return
                cookie = f"{COOKIE}={sid}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_SECONDS}"
                if self._https():
                    cookie += "; Secure"
                self._json(200, {"ok": True}, {"Set-Cookie": cookie})
                return
            if not self._authed():
                self._json(401, {"error": "Sign-in required."})
                return
            if path == "/api/logout" and method == "POST":
                self.admin.logout(self._session())
                self._json(200, {"ok": True}, {"Set-Cookie": f"{COOKIE}=; Path=/; Max-Age=0"})
            elif path == "/api/config" and method == "PUT":
                report = self.admin.apply_changes(body)
                self._json(200, {**report, "state": self.admin.state()})
            elif path == "/api/test/provider" and method == "POST":
                self._json(200, self.admin.test_provider(body.get("base_url"), body.get("api_key")))
            elif path == "/api/test/tool" and method == "POST":
                self._json(200, self.admin.test_tool(str(body.get("tool") or ""), str(body.get("input") or "")))
            elif path == "/api/people/photo" and method == "POST":
                self._json(200, self.admin.set_person_photo(str(body.get("person") or ""), str(body.get("name") or ""),
                                                            str(body.get("photo") or "")))
            elif path == "/api/people/character" and method == "POST":
                self._json(200, self.admin.save_character(str(body.get("person") or ""), str(body.get("name") or ""),
                                                          body.get("aliases") or "", str(body.get("photo") or "")))
            elif path == "/api/people/delete" and method == "POST":
                self._json(200, self.admin.delete_person_photo(str(body.get("person") or "")))
            elif path == "/api/restart" and method == "POST":
                self.admin.restart()
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": "Not found."})
        except rc.ConfigError as e:
            self._json(400, {"error": str(e)})
        except json.JSONDecodeError:
            self._json(400, {"error": "Invalid request."})
        except Exception:
            logger.exception("admin request failed")
            self._json(500, {"error": "Unexpected error, see the bot's logs."})
