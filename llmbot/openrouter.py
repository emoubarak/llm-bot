"""Minimal async OpenAI-compatible client: chat completions, image generation, audio input.

Only what the bot needs, on top of httpx, so one client covers the three
endpoints without three SDKs. Chat, images and audio input each have their own
address: any OpenAI-compatible server or vendor. OpenRouter is one of them, and
the only one sent its own routing fields; its Image API is also spoken here.
"""
from __future__ import annotations

import asyncio
import base64
import heapq
import itertools
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger("llmbot.openrouter")

BASE_URL = "https://openrouter.ai/api/v1"
# OpenRouter keeps a slow request alive with keep-alive bytes, so httpx's read
# timeout never fires on a provider that hangs: these deadlines cover the whole call.
CHAT_DEADLINE = 60.0
IMAGE_DEADLINE = 150.0
# A local model runs on someone's own machine: a big mixture takes seconds to read
# a long context, and llama-swap may have to load the model before answering.
LOCAL_CHAT_DEADLINE = 300.0
# With OpenRouter fallback enabled, cap how long an interactive call waits on a stalled or
# crashing local server (before a loading notice would fire) and stay on fallback for a
# cooldown window so consecutive messages do not each hit the dead local server.
LOCAL_FALLBACK_DEADLINE = 15.0
LOCAL_COOLDOWN_SECONDS = 300.0
# A local speech server reads a minute of voice in a few seconds on a CPU.
LOCAL_STT_DEADLINE = 60.0
# A server that answers 503 is starting (llama-swap loading a model): one more try after this pause.
LOCAL_RETRY_PAUSE = 5.0


# Who goes first on a local server that answers one call at a time: (band, order), lowest first. A request's
# answer is band 0 in the order it arrived, so the next step of a request already started (after a tool) passes
# before a newer request, and answers come out one after the other instead of all at the end. Band 1 is work
# nobody waits for (an image description). Unset: band 0, in the order of the call.
BAND_ANSWER, BAND_BACKGROUND = 0, 1
_order = itertools.count()
_monotonic = time.monotonic
turn_priority: ContextVar[tuple[int, int] | None] = ContextVar("turn_priority", default=None)
chat_fallback: ContextVar[bool] = ContextVar("chat_fallback", default=False)


def next_order() -> int:
    return next(_order)


class Turns:
    """One call at a time, the waiting one with the lowest priority first (FIFO among equals)."""

    def __init__(self) -> None:
        self._busy = False
        self._waiting: list[tuple[tuple[int, int], int, asyncio.Future]] = []
        self._tie = itertools.count()

    def waiting(self) -> int:
        return sum(1 for *_, f in self._waiting if not f.done())

    async def __aenter__(self) -> None:
        priority = turn_priority.get() or (BAND_ANSWER, next_order())
        if not self._busy and not self.waiting():
            self._busy = True
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiting, (priority, next(self._tie), fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():  # the turn was given just as the call was cancelled: pass it on
                self._release()
            fut.cancel()
            raise

    async def __aexit__(self, *exc) -> None:
        self._release()

    def _release(self) -> None:
        while self._waiting:
            *_, fut = heapq.heappop(self._waiting)
            if not fut.done():
                fut.set_result(None)  # still busy: the turn goes straight to it
                return
        self._busy = False


class OpenRouterError(Exception):
    def __init__(self, message: str, status: int | str | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class ChatResult:
    text: str
    finish_reason: str | None
    model: str
    cost: float = 0.0
    truncated: bool = False
    # Raw assistant message (to append to the conversation) and its tool calls
    message: dict = field(default_factory=dict)
    tool_calls: list[dict] = field(default_factory=list)
    fallback: bool = False


@dataclass
class ImageResult:
    data: bytes
    media_type: str
    model: str
    cost: float = 0.0


@dataclass
class ModelInfo:
    id: str
    name: str
    input_modalities: list[str] = field(default_factory=list)
    output_modalities: list[str] = field(default_factory=list)


def data_url(data: bytes, media_type: str) -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode()}"


class OpenRouter:
    """The model client (the name predates the choice of providers).

    `base_url` and `api_key` are the chat endpoint; `local` marks a server on your own machine or network
    (LOCAL_BASE_URL). `image` and `audio` are (base_url, api_key) for those two jobs; without them, a key given with a
    local server is an OpenRouter key and serves both.
    """

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = BASE_URL,
        local: bool = False,
        timeout: float = 180.0,
        client: httpx.AsyncClient | None = None,
        also_when_loaded: list[str] | None = None,
        image: tuple[str, str] | None = None,
        audio: tuple[str, str] | None = None,
        fallback_model: str = "",
        fallback_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._timeout = timeout
        # Other local models the bot may use when one of them is already loaded and its own is not: another
        # program holding the GPU with the 27B made llama-swap swap it out for Inkling at every message, and
        # back, 1 to 2.5 min an answer (2026-11-29, a pi-delegue job). Using what is there costs no swap.
        self.also_when_loaded = list(also_when_loaded or [])
        # clients replaced by reconfigure(): requests in flight may still use them, closed with the bot
        self._retired: list[httpx.AsyncClient] = []
        self._models: dict[str, ModelInfo] | None = None
        self._reasoning_modes: dict[str, dict | None] = {}
        # A local server serves one request at a time (and a model swap can take minutes): chat calls take
        # turns by priority (see Turns), and a call's deadline starts when its turn does, not while it waits.
        self._local_turn = Turns()
        self._build(api_key, base_url, local, client, image, audio, fallback_model, fallback_client)

    def _build(self, api_key: str, base_url: str, local: bool, client: httpx.AsyncClient | None = None,
               image: tuple[str, str] | None = None, audio: tuple[str, str] | None = None,
               fallback_model: str = "", fallback_client: httpx.AsyncClient | None = None) -> None:
        self.local = local
        self.fallback_model = (fallback_model or "").strip()
        self._local_down_until = 0.0
        # OpenRouter's own request fields (routing, cost, reasoning) go to OpenRouter only
        self.routed = not local and base_url.rstrip("/") == BASE_URL
        headers = {"X-Title": "signal-llm-bot"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self.routed:
            headers["HTTP-Referer"] = "https://github.com/mahdidaemon/llm-bot"
        # a local server can take minutes to swap a model in: the HTTP timeout must not cut the
        # request before LOCAL_CHAT_DEADLINE does (it did at 180 s, as an empty "network error")
        timeout = max(self._timeout, LOCAL_CHAT_DEADLINE + 30) if local else self._timeout
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout, headers=headers)
        # Images and voice notes: their own clients when they have an address other than chat's.
        legacy = (BASE_URL, api_key) if local and api_key else None
        self._media: dict[str, tuple[httpx.AsyncClient, str]] = {}
        for job, given in (("image", image), ("audio", audio)):
            url, key = given or legacy or (None, "")
            if url:
                own = url.rstrip("/") != base_url.rstrip("/") or key != api_key
                self._media[job] = (self._media_http(url, key) if own else self._client, url.rstrip("/"))
        self._openrouter: httpx.AsyncClient | None = next(
            (c for c, url in self._media.values() if url == BASE_URL and c is not self._client), None)
        self._fallback: httpx.AsyncClient | None = (
            fallback_client if fallback_client is not None
            else (self._openrouter or self._media_http(BASE_URL, api_key))
            if (self.local and self.fallback_model and api_key)
            else None
        )

    def _media_http(self, url: str, key: str) -> httpx.AsyncClient:
        headers = {"X-Title": "signal-llm-bot"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if url.rstrip("/") == BASE_URL:
            headers["HTTP-Referer"] = "https://github.com/mahdidaemon/llm-bot"
        return httpx.AsyncClient(base_url=url, timeout=self._timeout, headers=headers)

    def reconfigure(self, api_key: str, *, base_url: str = BASE_URL, local: bool = False,
                    image: tuple[str, str] | None = None, audio: tuple[str, str] | None = None,
                    fallback_model: str = "") -> None:
        """Switch provider or key while the bot runs (admin page). New requests use the new clients;
        the old ones are kept until close() so a request in flight is not cut."""
        self._retired.extend(self._clients())
        self._build(api_key, base_url, local, None, image, audio, fallback_model)
        self._models = None
        self._reasoning_modes = {}

    def _media_client(self, job: str) -> tuple[httpx.AsyncClient, str]:
        """Client and address for images or audio input."""
        if job in self._media:
            return self._media[job]
        if self.local:
            # chat is local and nothing serves this job: it was switched off in the
            # settings, so reaching here is a configuration mistake
            variable = job.upper()
            raise OpenRouterError(f"no {job} engine: set {variable}_BASE_URL (and {variable}_API_KEY), "
                                  "or OPENROUTER_API_KEY", "no_key")
        return self._client, str(self._client.base_url).rstrip("/")

    def _clients(self) -> list[httpx.AsyncClient]:
        return list(dict.fromkeys(
            c for c in [self._client, *(c for c, _ in self._media.values()), self._fallback] if c is not None
        ))

    async def close(self) -> None:
        for client in dict.fromkeys([*self._clients(), *self._retired]):
            await client.aclose()

    async def _post(self, path: str, payload: dict, deadline: float,
                    client: httpx.AsyncClient | None = None, files: list | None = None) -> dict:
        client = client or self._client
        try:
            request = client.post(path, data=payload, files=files) if files else client.post(path, json=payload)
            resp = await asyncio.wait_for(request, deadline)
        except TimeoutError as e:
            raise OpenRouterError(f"no answer after {deadline:.0f} s", "timeout") from e
        except httpx.TimeoutException as e:
            raise OpenRouterError(f"no answer after {deadline:.0f} s", "timeout") from e
        except httpx.HTTPError as e:
            raise OpenRouterError(f"network error: {e or type(e).__name__}") from e
        if resp.status_code >= 400:
            detail = resp.text[:300]
            try:
                detail = resp.json().get("error", {}).get("message", detail)
            except Exception:
                pass
            raise OpenRouterError(f"HTTP {resp.status_code}: {detail}", resp.status_code)
        try:
            body = resp.json()
        except ValueError as e:
            raise OpenRouterError(f"invalid JSON from {resp.request.url}: {resp.text[:200]}") from e
        # OpenRouter can answer 200 with an error object (e.g. provider failure)
        if isinstance(body, dict) and body.get("error") and not body.get("choices") and not body.get("data"):
            err = body["error"]
            if isinstance(err, dict):
                raise OpenRouterError(str(err.get("message", err)), err.get("code"))
            raise OpenRouterError(str(err))
        return body

    @property
    def local_in_cooldown(self) -> bool:
        """True while a recent local chat failure routes fallback-enabled calls straight to OpenRouter."""
        return bool(self.local and self._fallback and self.fallback_model and _monotonic() < self._local_down_until)

    async def _post_local(self, payload: dict, deadline: float, *, retry_503: bool = True) -> dict:
        """A local chat call, once after a 503 (the server is starting, not failing)."""
        try:
            return await self._post("/chat/completions", payload, deadline)
        except OpenRouterError as e:
            if e.status != 503 or not retry_503:
                raise
            logger.warning("local server answered 503 (starting?), retrying in %.0f s", LOCAL_RETRY_PAUSE)
            await asyncio.sleep(LOCAL_RETRY_PAUSE)
            return await self._post("/chat/completions", payload, deadline)

    # ── chat ────────────────────────────────────────────────────────────────

    async def model_loaded(self, model: str) -> bool:
        """Whether a local server already holds `model` in memory, so a background call
        (an image description) never makes llama-swap swap out another model. True for
        OpenRouter, and for a local server that does not say what it runs (no llama-swap
        `/running`): then nothing would be swapped anyway. A llama-swap selector
        (`local-model`, `qwen3.8-flash-next-ablit`) counts as loaded when one of its targets is (read
        from llama-swap's /v1/models), or when one name starts the other (`qwen3.6-35b-ablit-rtx`)."""
        if not self.local or (self.fallback_model and model == self.fallback_model):
            return True
        root = str(self._client.base_url).rstrip("/").removesuffix("/v1")
        try:
            r = await self._client.get(root + "/running", timeout=5)
            if r.status_code != 200:
                return True
            running = [m.get("model", "") for m in r.json().get("running", []) if m.get("state") == "ready"]
        except (httpx.HTTPError, ValueError, AttributeError):
            return True
        targets = await self._selector_targets(root, model)
        return any(name and (name in targets or model.startswith(name) or name.startswith(model)) for name in running)

    async def running_for(self, model: str) -> list[str]:
        """The loaded models that answer for `model` on a local llama-swap: itself, or the targets of the selector
        it names (`local-model`: Strata or Inkling, 23/11/2026). Empty when nothing of it is loaded or unknown."""
        if not self.local:
            return []
        root = str(self._client.base_url).rstrip("/").removesuffix("/v1")
        try:
            r = await self._client.get(root + "/running", timeout=5)
            running = [m.get("model", "") for m in r.json().get("running", []) if m.get("state") == "ready"]
        except (httpx.HTTPError, ValueError, AttributeError):
            return []
        targets = await self._selector_targets(root, model)
        return [n for n in running if n and (n == model or n in targets)]

    async def loaded_choice(self, model: str) -> str:
        """`model`, or one of `also_when_loaded` when that one is loaded and nothing that answers for `model` is."""
        root = str(self._client.base_url).rstrip("/").removesuffix("/v1")
        try:
            r = await self._client.get(root + "/running", timeout=5)
            running = [m.get("model", "") for m in r.json().get("running", []) if m.get("state") in ("ready", "starting")]
        except (httpx.HTTPError, ValueError, AttributeError):
            return model
        targets = await self._selector_targets(root, model)
        if any(n == model or n in targets for n in running):
            return model
        other = next((n for n in self.also_when_loaded if n in running), None)
        if other:
            logger.info("%s not loaded, %s is: using it instead of a swap", model, other)
        return other or model

    async def _selector_targets(self, root: str, model: str) -> list[str]:
        """llama-swap's targets for a selector name (its /v1/models meta), [] for a plain model or another server."""
        try:
            r = await self._client.get(root + "/v1/models", timeout=5)
            for m in r.json().get("data") or []:
                meta = (m.get("meta") or {}).get("llamaswap") or {}
                if m.get("id") == model and meta.get("type") == "selector":
                    return list(meta.get("targets") or [])
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
        return []

    async def model_supports_vision(self, model: str) -> bool:
        """Whether `model` (or the target of a local llama-swap selector) accepts image inputs.
        True when unknown, False only when the server explicitly reports input_modalities without 'image'."""
        if not self.local or (self.fallback_model and model == self.fallback_model):
            return True
        root = str(self._client.base_url).rstrip("/").removesuffix("/v1")
        try:
            r = await self._client.get(root + "/v1/models", timeout=5)
            data = r.json().get("data") or []
        except (httpx.HTTPError, ValueError, AttributeError):
            return True
        by_id = {m.get("id"): m for m in data if isinstance(m, dict) and m.get("id")}
        chosen = await self.loaded_choice(model) if self.also_when_loaded else model
        meta = (by_id.get(chosen) or {}).get("meta") or {}
        targets = (meta.get("llamaswap") or {}).get("targets") or []
        if targets:
            loaded = [t for t in targets if ((by_id.get(t) or {}).get("status") or {}).get("value") in ("ready", "loaded", "starting")]
            candidates = loaded or list(targets)
        else:
            candidates = [chosen]
        saw_modalities = False
        for cid in candidates:
            entry = by_id.get(cid) or {}
            mods = (entry.get("architecture") or {}).get("input_modalities")
            if mods:
                if "image" in mods:
                    return True
                # llama-swap's defaultProber (upstream="openai-compatible", e.g. Strata) never probes
                # vision and reports ["text"] by default unless capabilities.in is set in config.yaml.
                upstream = ((entry.get("meta") or {}).get("llamaswap") or {}).get("upstream")
                if upstream == "openai-compatible":
                    continue
                saw_modalities = True
        return not saw_modalities

    _REASONING_FALLBACKS: tuple[dict | None, ...] = ({"effort": "minimal"}, {"effort": "low"}, None)

    def _build_payload(self, *, model: str, messages: list[dict], temperature: float, max_tokens: int,
                       tools: list[dict] | None, routed: bool, local: bool) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if routed:
            payload["usage"] = {"include": True}
            # cheapest provider that supports the request (tools, images); open models vary up to 10x
            payload["provider"] = {"sort": "price"}
            # a chat bot's replies gain little from reasoning and it makes them 2-3x slower;
            # models that reject disabling reasoning keep their cached working mode
            if model in self._reasoning_modes:
                mode = self._reasoning_modes[model]
                if mode is not None:
                    payload["reasoning"] = mode
                if max_tokens < 800:
                    payload["max_tokens"] = 800
            else:
                payload["reasoning"] = {"enabled": False}
        elif local:
            # same reason, for a local Qwen-style template (llama.cpp, vLLM): 7-14 s down to 2-4 s per answer
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            payload["tools"] = tools
        return payload

    @staticmethod
    def _is_unavailable_error(err: OpenRouterError) -> bool:
        return err.status is None or err.status == "timeout" or (isinstance(err.status, int) and err.status >= 500)

    async def _post_openrouter(self, client: httpx.AsyncClient, payload: dict) -> dict:
        cur = dict(payload)
        model = str(cur.get("model") or "")
        cached = self._reasoning_modes[model] if model in self._reasoning_modes else "unset"
        idx = (self._REASONING_FALLBACKS.index(cached) + 1) if cached in self._REASONING_FALLBACKS else 0
        for _ in range(5):
            try:
                return await self._post("/chat/completions", cur, CHAT_DEADLINE, client=client)
            except OpenRouterError as e:
                if e.status == "timeout" and "provider" in cur:
                    logger.warning("chat %s: %s, retrying with default routing", model, e)
                    cur.pop("provider", None)
                    continue
                if e.status == 400 and "reasoning" in str(e).lower() and idx < len(self._REASONING_FALLBACKS):
                    mode = self._REASONING_FALLBACKS[idx]
                    idx += 1
                    if mode is None:
                        cur.pop("reasoning", None)
                    else:
                        cur["reasoning"] = mode
                    if isinstance(cur.get("max_tokens"), int) and cur["max_tokens"] < 800:
                        cur["max_tokens"] = 800
                    self._reasoning_modes[model] = mode
                    logger.warning("chat %s rejected reasoning mode (%s), retrying with %s", model, e, mode)
                    continue
                raise
        raise OpenRouterError(f"chat {model}: retries exhausted", 400)

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        tools: list[dict] | None = None,
        retry_on_truncation: bool = True,
    ) -> ChatResult:
        """Chat completion, optionally with tools (OpenAI format). A reply cut by
        `max_tokens` is retried once with a doubled budget; if still cut,
        `truncated` is set so the caller can say so."""
        used_fallback = False
        active_model = model
        can_fallback = bool(self.local and self._fallback and self.fallback_model and chat_fallback.get())
        direct_fallback = bool(
            self.local and self._fallback and self.fallback_model
            and (model == self.fallback_model or (can_fallback and self.local_in_cooldown))
        )
        if direct_fallback:
            used_fallback = True
            active_model = self.fallback_model
            fb_payload = self._build_payload(
                model=active_model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, tools=tools, routed=True, local=False,
            )
            body = await self._post_openrouter(self._fallback, fb_payload)
        else:
            if self.local and self.also_when_loaded:
                active_model = await self.loaded_choice(model)
            payload = self._build_payload(
                model=active_model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, tools=tools, routed=self.routed, local=self.local,
            )
            try:
                if self.local:
                    deadline = LOCAL_FALLBACK_DEADLINE if can_fallback else LOCAL_CHAT_DEADLINE
                    async with self._local_turn:
                        if can_fallback and self.local_in_cooldown:
                            body = None
                        else:
                            body = await self._post_local(payload, deadline, retry_503=not can_fallback)
                    if body is None:
                        used_fallback = True
                        active_model = self.fallback_model
                        fb_payload = self._build_payload(
                            model=active_model, messages=messages, temperature=temperature,
                            max_tokens=max_tokens, tools=tools, routed=True, local=False,
                        )
                        body = await self._post_openrouter(self._fallback, fb_payload)
                    else:
                        self._local_down_until = 0.0
                elif self.routed:
                    body = await self._post_openrouter(self._client, payload)
                else:
                    body = await self._post("/chat/completions", payload, CHAT_DEADLINE)
            except OpenRouterError as e:
                if can_fallback and self._is_unavailable_error(e):
                    self._local_down_until = _monotonic() + LOCAL_COOLDOWN_SECONDS
                    logger.warning("local model %s unavailable (%s): falling back to OpenRouter %s for %.0f s",
                                   active_model, e, self.fallback_model, LOCAL_COOLDOWN_SECONDS)
                    used_fallback = True
                    active_model = self.fallback_model
                    fb_payload = self._build_payload(
                        model=active_model, messages=messages, temperature=temperature,
                        max_tokens=max_tokens, tools=tools, routed=True, local=False,
                    )
                    body = await self._post_openrouter(self._fallback, fb_payload)
                else:
                    raise
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        text = (content or "").strip()
        finish = choice.get("finish_reason")
        cost = float((body.get("usage") or {}).get("cost") or 0.0)
        result = ChatResult(text=text, finish_reason=finish, model=body.get("model", active_model), cost=cost,
                            message=message, tool_calls=list(message.get("tool_calls") or []),
                            fallback=used_fallback)
        logger.info("chat %s (%s) finish=%s cost=$%.5f", result.model,
                    body.get("provider") or ("openrouter-fallback" if used_fallback else "local" if self.local else "?"),
                    finish, cost)

        if finish == "length":
            if retry_on_truncation:
                retry_model = self.fallback_model if used_fallback else model
                next_max = (
                    max(max_tokens * 2, 1600)
                    if (self.routed or used_fallback) and retry_model in self._reasoning_modes
                    else max_tokens * 2
                )
                logger.info("reply truncated, retrying with max_tokens=%d", next_max)
                second = await self.chat(
                    model=retry_model,
                    messages=messages, temperature=temperature,
                    max_tokens=next_max, tools=tools, retry_on_truncation=False,
                )
                second.cost += cost
                return second
            result.truncated = True
        return result

    async def transcribe_local(self, *, base_url: str, audio: bytes, audio_format: str, language: str = "",
                               api_key: str = "", model: str = "") -> str:
        """Voice note to text on a local OpenAI-compatible speech server (`/audio/transcriptions`, multipart),
        language detected by the server. No word boost for the bot's name: NeMo Parakeet ignores both
        `prompt` and `speech_contexts` (no language model in its decoder, 2026-11-07). `language` is for a
        server that takes it (Nemotron does, Parakeet ignores it)."""
        try:
            async with httpx.AsyncClient(timeout=LOCAL_STT_DEADLINE) as client:
                resp = await client.post(f"{base_url}/audio/transcriptions",
                                         data={k: v for k, v in (("language", language), ("model", model)) if v},
                                         headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                                         files={"file": (f"voice.{audio_format}", audio, f"audio/{audio_format}")})
        except httpx.HTTPError as e:
            raise OpenRouterError(f"speech server: {e or type(e).__name__}") from e
        if resp.status_code >= 400:
            raise OpenRouterError(f"speech server HTTP {resp.status_code}: {resp.text[:200]}", resp.status_code)
        try:
            text = resp.json().get("text", "")
        except (ValueError, AttributeError) as e:
            raise OpenRouterError(f"speech server: invalid JSON: {resp.text[:200]}") from e
        logger.info("transcribe local %s: %d characters", base_url, len(text or ""))
        return (text or "").strip()

    async def transcribe(self, *, model: str, audio: bytes, audio_format: str, prompt: str) -> ChatResult:
        """Voice note to text with a model that takes audio input, on the audio engine
        (a local text model ignores the audio part)."""
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": audio_format}},
            ],
        }]
        payload = {
            "model": model, "messages": messages, "temperature": 0.0, "max_tokens": 2000,
        }
        client, url = self._media_client("audio")
        if url == BASE_URL:
            payload["usage"] = {"include": True}
        body = await self._post("/chat/completions", payload, CHAT_DEADLINE, client=client)
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        cost = float((body.get("usage") or {}).get("cost") or 0.0)
        model_name = body.get("model", model)
        logger.info("transcribe %s cost=$%.5f", model_name, cost)
        return ChatResult(text=(content or "").strip(), finish_reason=choice.get("finish_reason"),
                          model=model_name, cost=cost, message=message)

    # ── images ──────────────────────────────────────────────────────────────

    async def generate_image(
        self,
        *,
        model: str,
        prompt: str,
        aspect_ratio: str = "1:1",
        references: list[tuple[bytes, str]] | None = None,
    ) -> ImageResult:
        """Text-to-image, or image-to-image when `references` are given, on the image engine: OpenRouter's Image API
        at OpenRouter, the OpenAI one (/images/generations and /images/edits) anywhere else."""
        client, url = self._media_client("image")
        if url != BASE_URL:
            return await self._openai_image(client, model, prompt, aspect_ratio, references)
        payload: dict = {"model": model, "prompt": prompt, "aspect_ratio": aspect_ratio, "n": 1}
        if references:
            payload["input_references"] = [
                {"type": "image_url", "image_url": {"url": data_url(data, media_type)}}
                for data, media_type in references
            ]
        body = await self._post("/images", payload, IMAGE_DEADLINE, client=client)
        items = body.get("data") or []
        if not items or not items[0].get("b64_json"):
            raise OpenRouterError("no image in response")
        cost = float((body.get("usage") or {}).get("cost") or 0.0)
        logger.info("image %s cost=$%.4f", model, cost)
        return ImageResult(
            data=base64.b64decode(items[0]["b64_json"]),
            media_type=items[0].get("media_type") or "image/png",
            model=model,
            cost=cost,
        )

    async def _openai_image(self, client: httpx.AsyncClient, model: str, prompt: str, aspect_ratio: str,
                            references: list[tuple[bytes, str]] | None) -> ImageResult:
        width, _, height = aspect_ratio.partition(":")
        try:
            ratio = float(width) / float(height)
        except (ValueError, ZeroDivisionError):
            ratio = 1.0
        size = "1536x1024" if ratio > 1.1 else "1024x1536" if ratio < 0.9 else "1024x1024"
        payload = {"model": model, "prompt": prompt, "size": size, "n": 1}
        if references:
            files = [("image[]", (f"reference{n}.{media_type.split('/')[-1]}", data, media_type))
                     for n, (data, media_type) in enumerate(references)]
            body = await self._post("/images/edits", payload, IMAGE_DEADLINE, client=client, files=files)
        else:
            body = await self._post("/images/generations", payload, IMAGE_DEADLINE, client=client)
        item = (body.get("data") or [{}])[0]
        media_type = "image/png"
        if item.get("b64_json"):
            data = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            try:
                async with httpx.AsyncClient(timeout=IMAGE_DEADLINE) as download:
                    answer = await download.get(item["url"])
                    answer.raise_for_status()
            except httpx.HTTPError as e:
                raise OpenRouterError(f"cannot download the image: {type(e).__name__}") from e
            data, media_type = answer.content, answer.headers.get("content-type", media_type).split(";")[0]
        else:
            raise OpenRouterError("no image in response")
        logger.info("image %s", model)
        return ImageResult(data=data, media_type=media_type, model=model)

    # ── models ──────────────────────────────────────────────────────────────

    async def models(self, refresh: bool = False) -> dict[str, ModelInfo]:
        if self._models is None or refresh:
            try:
                resp = await self._client.get("/models")
                resp.raise_for_status()
            except httpx.HTTPError as e:
                raise OpenRouterError(f"cannot list models: {e}") from e
            self._models = {}
            for m in resp.json().get("data", []):
                arch = m.get("architecture") or {}
                self._models[m["id"]] = ModelInfo(
                    id=m["id"], name=m.get("name", m["id"]),
                    input_modalities=arch.get("input_modalities") or [],
                    output_modalities=arch.get("output_modalities") or [],
                )
        return self._models
