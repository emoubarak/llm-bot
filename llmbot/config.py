from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from llmbot.openrouter import BASE_URL as OPENROUTER_URL
from llmbot.prompts import PERSONALITY, PROJECT_PERSONALITY


def _list(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _issue_access(value: str | None, default: str) -> str:
    val = (value or "").strip().lower()
    if not val:
        return default
    if val in {"members", "owner", "off"}:
        return val
    logging.getLogger("llmbot.config").warning("Invalid PROJECT_ISSUE_ACCESS %r, falling back to 'off'", val)
    return "off"


# The messages the bot posts by itself: key -> default text. The {names} each one may use are in MESSAGE_PLACEHOLDERS.
MESSAGE_DEFAULTS = {
    "msg_loading": "One moment, the model is loading or busy.",
    "msg_queued": "{ahead} requests before this one.",
    "msg_rate_limit": "Slow down: {limit} requests per hour limit reached.",
    "msg_cleared": "Done, starting fresh here: I forget everything said before. ({hidden} messages hidden, nothing deleted.)",
    "msg_model_error": "The model did not answer ({error}).",
    "msg_unexpected_error": "Unexpected error, try again in a moment.",
    "msg_lost_in_tools": "I got lost in my tools on that one, ask me again.",
    "msg_restarted": "I restarted, beep-boop, I am model {model} {where}.",
    "msg_reminder_late": "(sorry, late: I was offline)",
    "msg_which_group": "Which group should I post it in? {groups}",
    "msg_group_post_failed": "(could not post it in {group})",
    "msg_who_is": "Who is {name}? Tell me (a nickname of someone), or add their photo on the People page.",
    "msg_gpu_pause": "On a smoke break, back in a bit",
    "msg_gpu_back": "Ah, that felt good. I am back",
    "msg_gpu_pause_project": "GPU busy on another task right now, I will post here once I am back.",
    "msg_gpu_back_project": "GPU is free again, back online (please resend your request if needed).",
}
MESSAGE_PLACEHOLDERS = {
    "msg_which_group": ("groups",), "msg_who_is": ("name",), "msg_group_post_failed": ("group",),
    "msg_queued": ("ahead",), "msg_rate_limit": ("limit",), "msg_cleared": ("hidden",), "msg_model_error": ("error",),
    "msg_restarted": ("model", "where"),
}


_PROJECT_MESSAGE_KEY = {
    "msg_gpu_pause": "msg_gpu_pause_project",
    "msg_gpu_back": "msg_gpu_back_project",
}


def message(settings, key: str, *, project: bool = False, **values) -> str:
    """The text of a fixed message with its {names} filled in; the default text if the saved one cannot be.
    When `project=True`, uses dedicated neutral project messages and falls back to clean defaults so fun-chat
    slang overrides never leak into project groups."""
    effective_key = _PROJECT_MESSAGE_KEY.get(key, key) if project else key
    if project and effective_key not in _PROJECT_MESSAGE_KEY.values():
        text = MESSAGE_DEFAULTS[effective_key]
    else:
        text = getattr(settings, effective_key, None) or MESSAGE_DEFAULTS[effective_key]
    try:
        return text.format(**values)
    except (KeyError, IndexError, ValueError):
        return MESSAGE_DEFAULTS[effective_key].format(**values)


@dataclass(frozen=True)
class Settings:
    signal_service: str
    phone_number: str
    # OpenRouter is only needed for what a local server cannot do (images, voice notes)
    # and as the chat endpoint when LOCAL_BASE_URL is not set.
    openrouter_api_key: str = ""

    chat_model: str = ""
    image_model: str = ""
    transcribe_model: str = ""
    # A local speech-to-text server (OpenAI /audio/transcriptions, e.g. NeMo Parakeet): voice notes go there
    # first, and to TRANSCRIBE_MODEL on OpenRouter only when it fails or hears nothing.
    transcribe_base_url: str = ""
    # A second local speech server told the language (Nemotron), asked again when the first one's text came
    # out in another alphabet (it guesses the language alone and sometimes guesses Russian for French).
    transcribe_retry_url: str = ""
    transcribe_language: str = ""

    # Local OpenAI-compatible chat endpoint (llama-swap, llama-server, vLLM…).
    # When set, chat goes there instead of OpenRouter, and it needs no key.
    local_base_url: str = ""

    # One engine per job, each any OpenAI-compatible endpoint (base URL, key, model). Chat: LOCAL_BASE_URL (a server of
    # yours, no key) or CHAT_BASE_URL + CHAT_API_KEY. Images and audio input: IMAGE_BASE_URL, AUDIO_BASE_URL and their
    # keys. An OPENROUTER_API_KEY alone still means OpenRouter for whatever has no address of its own.
    chat_base_url: str = ""
    chat_api_key: str = ""
    image_base_url: str = ""
    image_api_key: str = ""
    audio_base_url: str = ""
    audio_api_key: str = ""
    # For a hosted /audio/transcriptions server at TRANSCRIBE_BASE_URL: its key and model name (a local one needs none).
    transcribe_api_key: str = ""
    transcribe_server_model: str = ""

    bot_name: str = "Bot"
    # Other names people use to call the bot
    bot_aliases: list[str] = field(default_factory=list)
    data_dir: Path = Path("data")
    timezone: str = "Europe/Paris"

    # Empty list = everyone / every group. Groups: names or ids.
    allowed_groups: list[str] = field(default_factory=list)
    allowed_numbers: list[str] = field(default_factory=list)

    # The owner's number: told which model the bot restarted on, and the private
    # chat the startup message goes to. Empty = no private announcement.
    owner_number: str = ""

    rate_limit_per_hour: int = 20
    images_per_day: int = 10

    # Recent messages given to the model with every request (it can read more with its history tool)
    context_messages: int = 30
    max_output_tokens: int = 1000

    # Ask the chat model for a one-line description of every incoming image
    # so summaries know what was shared. Costs a vision call per image.
    describe_images: bool = False
    # A message that reaches the bot this many minutes after Signal's server got it (the bot was
    # off: deploy, restart) is stored and searchable, but not answered: a question from hours ago
    # gets no surprise reply. 0 = answer whatever the delay.
    late_reply_minutes: int = 10
    attachment_retention_days: int = 30

    # Free tools without any account: web search, reading a link, weather, time, calculator.
    web_tools: bool = True
    # Free key from partner.klipy.com. Empty = the send_gif tool is not offered.
    klipy_api_key: str = ""
    # Tools switched off one by one from the admin page (names as the model sees them).
    disabled_tools: list[str] = field(default_factory=list)

    # Admin web page: only started when a token is set. Env only, never editable from the page itself.
    admin_token: str = ""
    admin_host: str = "127.0.0.1"
    admin_port: int = 8090

    # Uptime Kuma push URL, pinged every minute while signal-cli answers. Empty = off.
    kuma_push_url: str = ""

    # Say "I restarted" in private to the owner.
    announce_startup: bool = True

    # The bot's character, in its system prompt. Editable from the admin page.
    personality: str = PERSONALITY.strip()

    # Who is who: nicknames, first names, old display names of the people in the chats, one person per line.
    # Editable from the admin page; the remember_who tool adds the ones somebody states in a chat.
    people: str = ""
    # Satirical changelog: a GitHub repository ("owner/name") whose tickets closed as done the bot announces in
    # its groups (empty = off), and the chats to post in (empty = the groups where it spoke in the last 30 days).
    changelog_repo: str = ""
    # Embedding model for rank_members ("who is the most…" by meaning): on LOCAL_BASE_URL (or EMBED_BASE_URL), empty = off
    embed_model: str = ""
    # Local models to use instead of CHAT_MODEL when one of them is already loaded and CHAT_MODEL is not (no swap)
    local_also_models: list[str] = field(default_factory=list)
    # Optional OpenRouter fallback across all chats when local chat is unavailable (paused for GPU or server error/down)
    openrouter_fallback: bool = False
    fallback_model: str = ""
    embed_base_url: str = ""
    changelog_chats: list[str] = field(default_factory=list)
    # Deploy changelog: "Group: owner/repo, owner/repo (satire)" per line (llmbot/deploys.py), and the GitHub token
    # that reads those repositories (private ones need it; Actions+Contents read, plus Issues R/W and PRs read for project tools).
    deploy_feeds: str = ""
    github_token: str = ""
    # Project group behaviour (groups listed in deploy_feeds): tone and who may create/comment GitHub issues.
    project_personality: str = PROJECT_PERSONALITY.strip()
    project_issue_access: str = "members"  # members | owner | off

    # Pause while the GPU serves something other than a model (llmbot/gpu_pause.py): the address that says so
    # ({"busy": true|false}); empty = never paused.
    gpu_pause: bool = True
    gpu_busy_url: str = ""

    # The fixed messages the bot posts itself, editable from the admin page ({names} are filled in).
    msg_loading: str = MESSAGE_DEFAULTS["msg_loading"]
    msg_queued: str = MESSAGE_DEFAULTS["msg_queued"]
    msg_rate_limit: str = MESSAGE_DEFAULTS["msg_rate_limit"]
    msg_cleared: str = MESSAGE_DEFAULTS["msg_cleared"]
    msg_model_error: str = MESSAGE_DEFAULTS["msg_model_error"]
    msg_unexpected_error: str = MESSAGE_DEFAULTS["msg_unexpected_error"]
    msg_lost_in_tools: str = MESSAGE_DEFAULTS["msg_lost_in_tools"]
    msg_restarted: str = MESSAGE_DEFAULTS["msg_restarted"]
    msg_reminder_late: str = MESSAGE_DEFAULTS["msg_reminder_late"]
    msg_which_group: str = MESSAGE_DEFAULTS["msg_which_group"]
    msg_group_post_failed: str = MESSAGE_DEFAULTS["msg_group_post_failed"]
    msg_who_is: str = MESSAGE_DEFAULTS["msg_who_is"]
    msg_gpu_pause: str = MESSAGE_DEFAULTS["msg_gpu_pause"]
    msg_gpu_back: str = MESSAGE_DEFAULTS["msg_gpu_back"]
    msg_gpu_pause_project: str = MESSAGE_DEFAULTS["msg_gpu_pause_project"]
    msg_gpu_back_project: str = MESSAGE_DEFAULTS["msg_gpu_back_project"]

    @property
    def local_chat(self) -> bool:
        return bool(self.local_base_url)

    @property
    def chat_endpoint(self) -> str:
        return self.local_base_url or self.chat_base_url or "openrouter"

    @property
    def provider(self) -> str:
        """local, custom (CHAT_BASE_URL) or openrouter (an OpenRouter key and no address)."""
        return "local" if self.local_base_url else "custom" if self.chat_base_url else "openrouter"

    @property
    def chat_url(self) -> str:
        """Where chat goes; empty = nothing configured."""
        return self.local_base_url or self.chat_base_url or (OPENROUTER_URL if self.openrouter_api_key else "")

    @property
    def chat_key(self) -> str:
        # a local server has always been sent the OpenRouter key when one is set
        return self.openrouter_api_key if self.provider != "custom" else self.chat_api_key

    def _media(self, url: str, key: str) -> tuple[str, str] | None:
        if url:
            return url, key
        return (OPENROUTER_URL, self.openrouter_api_key) if self.openrouter_api_key else None

    @property
    def image_endpoint(self) -> tuple[str, str] | None:
        return self._media(self.image_base_url, self.image_api_key)

    @property
    def audio_endpoint(self) -> tuple[str, str] | None:
        return self._media(self.audio_base_url, self.audio_api_key)

    @property
    def fallback_enabled(self) -> bool:
        """True when a local chat setup may fail over to OpenRouter."""
        return bool(self.local_chat and self.openrouter_fallback and self.fallback_model and self.openrouter_api_key)

    def client_arguments(self) -> dict:
        """Keyword arguments of the model client (llmbot/openrouter.py)."""
        arguments = {"api_key": self.chat_key, "base_url": self.chat_url, "local": self.local_chat}
        # the client finds OpenRouter's image and audio by itself; only other arrangements are spelled out
        for job, own, endpoint in (("image", self.image_base_url, self.image_endpoint),
                                   ("audio", self.audio_base_url, self.audio_endpoint)):
            if endpoint and (own or self.provider == "custom"):
                arguments[job] = endpoint
        if self.fallback_enabled:
            arguments["fallback_model"] = self.fallback_model
        return arguments

    @property
    def images_enabled(self) -> bool:
        return bool(self.image_model) and "generate_image" not in self.disabled_tools

    @property
    def gifs_enabled(self) -> bool:
        return bool(self.klipy_api_key) and "send_gif" not in self.disabled_tools

    @property
    def memes_enabled(self) -> bool:
        return self.web_tools and "make_meme" not in self.disabled_tools

    def tool_enabled(self, name: str) -> bool:
        return name not in self.disabled_tools

    @property
    def transcription_enabled(self) -> bool:
        return bool(self.transcribe_base_url or self.transcribe_model)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        local_base_url = (e.get("LOCAL_BASE_URL") or "").rstrip("/")
        api_key = e.get("OPENROUTER_API_KEY") or ""
        missing = [k for k in ("SIGNAL_SERVICE", "PHONE_NUMBER") if not e.get(k)]
        chat_base_url = (e.get("CHAT_BASE_URL") or "").rstrip("/")
        if not local_base_url and not chat_base_url and not api_key:
            missing.append("LOCAL_BASE_URL or CHAT_BASE_URL (or OPENROUTER_API_KEY)")
        if missing:
            raise RuntimeError(f"Missing environment variables: {', '.join(missing)} (see .env.example)")
        return cls(
            signal_service=e["SIGNAL_SERVICE"],
            phone_number=e["PHONE_NUMBER"],
            openrouter_api_key=api_key,
            chat_model=e.get("CHAT_MODEL") or e.get("OPENROUTER_MODEL") or cls.chat_model,
            image_model=e.get("IMAGE_MODEL", cls.image_model),
            transcribe_model=e.get("TRANSCRIBE_MODEL", cls.transcribe_model),
            transcribe_base_url=(e.get("TRANSCRIBE_BASE_URL") or "").rstrip("/"),
            transcribe_retry_url=(e.get("TRANSCRIBE_RETRY_URL") or "").rstrip("/"),
            transcribe_language=e.get("TRANSCRIBE_LANGUAGE") or "",
            local_base_url=local_base_url,
            chat_base_url=chat_base_url,
            chat_api_key=e.get("CHAT_API_KEY") or "",
            image_base_url=(e.get("IMAGE_BASE_URL") or "").rstrip("/"),
            image_api_key=e.get("IMAGE_API_KEY") or "",
            audio_base_url=(e.get("AUDIO_BASE_URL") or "").rstrip("/"),
            audio_api_key=e.get("AUDIO_API_KEY") or "",
            transcribe_api_key=e.get("TRANSCRIBE_API_KEY") or "",
            transcribe_server_model=e.get("TRANSCRIBE_SERVER_MODEL") or "",
            bot_name=e.get("BOT_NAME") or cls.bot_name,
            bot_aliases=_list(e.get("BOT_ALIASES")),
            data_dir=Path(e.get("DATA_DIR") or "data"),
            timezone=e.get("TIMEZONE") or cls.timezone,
            allowed_groups=_list(e.get("ALLOWED_GROUPS")),
            changelog_repo=(e.get("CHANGELOG_REPO") or "").strip(),
            embed_model=(e.get("EMBED_MODEL") or "").strip(),
            local_also_models=_list(e.get("LOCAL_ALSO_MODELS")),
            openrouter_fallback=_bool(e.get("OPENROUTER_FALLBACK"), cls.openrouter_fallback),
            fallback_model=(e.get("FALLBACK_MODEL") or "").strip(),
            embed_base_url=(e.get("EMBED_BASE_URL") or "").strip(),
            changelog_chats=_list(e.get("CHANGELOG_CHATS")),
            deploy_feeds="\n".join(x.strip() for x in (e.get("DEPLOY_FEEDS") or "").split(";") if x.strip()),
            github_token=(e.get("GITHUB_TOKEN") or "").strip(),
            project_issue_access=_issue_access(e.get("PROJECT_ISSUE_ACCESS"), cls.project_issue_access),
            allowed_numbers=_list(e.get("ALLOWED_NUMBERS")),
            owner_number=(e.get("OWNER_NUMBER") or "").strip(),
            rate_limit_per_hour=int(e.get("RATE_LIMIT_PER_HOUR") or cls.rate_limit_per_hour),
            images_per_day=int(e.get("IMAGES_PER_DAY") or cls.images_per_day),
            context_messages=int(e.get("CONTEXT_MESSAGES") or cls.context_messages),
            max_output_tokens=int(e.get("MAX_OUTPUT_TOKENS") or cls.max_output_tokens),
            describe_images=_bool(e.get("DESCRIBE_IMAGES"), cls.describe_images),
            late_reply_minutes=int(e.get("LATE_REPLY_MINUTES") or cls.late_reply_minutes),
            web_tools=_bool(e.get("WEB_TOOLS"), cls.web_tools),
            klipy_api_key=(e.get("KLIPY_API_KEY") or "").strip(),
            disabled_tools=_list(e.get("DISABLED_TOOLS")),
            admin_token=(e.get("ADMIN_TOKEN") or "").strip(),
            admin_host=e.get("ADMIN_HOST") or cls.admin_host,
            admin_port=int(e.get("ADMIN_PORT") or cls.admin_port),
            attachment_retention_days=int(e.get("ATTACHMENT_RETENTION_DAYS") or cls.attachment_retention_days),
            kuma_push_url=e.get("KUMA_PUSH_URL") or "",
            announce_startup=_bool(e.get("ANNOUNCE_STARTUP"), cls.announce_startup),
            gpu_pause=_bool(e.get("GPU_PAUSE"), cls.gpu_pause),
            gpu_busy_url=(e.get("GPU_BUSY_URL") or "").strip(),
        )


class LiveSettings:
    """The settings the running bot reads, which the admin page can change.

    Every `settings.x` read goes to the current snapshot, so the handler, the agent and the
    announcer (which all hold this object) see a change on their next request without being
    rebuilt. A snapshot itself stays immutable: a request never sees half an update."""

    def __init__(self, base: Settings) -> None:
        object.__setattr__(self, "_snapshot", base)

    @property
    def snapshot(self) -> Settings:
        return self._snapshot

    def replace_with(self, new: Settings) -> None:
        object.__setattr__(self, "_snapshot", new)

    def update(self, **changes) -> Settings:
        new = replace(self._snapshot, **changes)
        object.__setattr__(self, "_snapshot", new)
        return new

    def __getattr__(self, name: str):
        return getattr(self._snapshot, name)

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError("use update(): a snapshot is replaced as a whole")
