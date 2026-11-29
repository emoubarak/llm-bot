"""Who is the most <something> in the group, by meaning (Mehdi, 2026-11-29: "il se base sur les occurrences plus
que sur le sens"). Asked "qui est le plus muslim / gay / démiurgique", the bot counted words with member_stats, and
the member who writes three times more than the others came first every time.

Each member's messages are embedded once (an embedding server: EmbeddingGemma on llama-swap, kept in the database),
the trait is embedded as a query, and for every member the tool returns the share of their own messages that are
among the closest to the trait (a rate, so writing more does not win) and their closest messages, quoted: the model
then judges what those messages mean (a joke about religion is not piety)."""
from __future__ import annotations

import logging
import math
import re
import struct

import httpx

from llmbot.store import Store, StoredMessage

logger = logging.getLogger("llmbot.meaning")

BATCH = 64
MAX_CHARS = 500
TOP_SHARE = 0.05      # a message "matches" the trait when it is among the closest 5 % of the chat's messages
QUOTES = 4
# Unrelated traits whose closeness is taken off: removes what every vague message shares with any trait
REFERENCE_TRAITS = ["fan de cuisine", "passionné de voitures", "amateur de jardinage", "fan de musique classique",
                    "intéressé par la météo", "drôle et bavard"]
_DESCRIPTION = re.compile(r"\[image\s*:.*\]|\[(?:file|audio|sticker|voice)\b[^\]]*\]", re.S | re.I)


def text_of(m: StoredMessage) -> str:
    """What the member wrote: no image description (a model wrote it), no attachment placeholder."""
    return " ".join(_DESCRIPTION.sub(" ", m.text or "").split())[:MAX_CHARS]


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def pack(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def unpack(b: bytes) -> list[float]:
    return list(struct.unpack(f"{len(b) // 4}f", b))


class Embedder:
    def __init__(self, base_url: str, model: str, api_key: str = "") -> None:
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # EmbeddingGemma is trained with these prefixes; another model gets the plain text
        self.gemma = "gemma" in model.lower()

    async def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if self.gemma:
            texts = [("task: search result | query: " if query else "title: none | text: ") + t for t in texts]
        out: list[list[float]] = []
        async with httpx.AsyncClient(timeout=120) as client:
            for i in range(0, len(texts), BATCH):
                r = await client.post(self.url, headers=self.headers,
                                      json={"model": self.model, "input": texts[i:i + BATCH]})
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
                out += [_unit(d["embedding"]) for d in data]
        return out


async def vectors(store: Store, embedder: Embedder, msgs: list[StoredMessage]) -> dict[tuple[int, str], list[float]]:
    """The embedding of each message, computed once and kept in the database."""
    have = store.embeddings(msgs[0].chat_id, embedder.model) if msgs else {}
    missing = [m for m in msgs if (m.ts, m.author_id) not in have and text_of(m)]
    if missing:
        logger.info("embedding %d messages", len(missing))
        vecs = await embedder.embed([text_of(m) for m in missing])
        store.save_embeddings(embedder.model, [(m.chat_id, m.ts, m.author_id, pack(v)) for m, v in zip(missing, vecs)])
        have.update({(m.ts, m.author_id): pack(v) for m, v in zip(missing, vecs)})
    return {k: unpack(v) for k, v in have.items()}


async def rank(store: Store, embedder: Embedder, msgs: list[StoredMessage], names: dict[str, str],
               trait: str) -> str:
    """Per member (`names`: author id → name), how many of their messages are among the chat's closest to `trait`,
    out of how many, and their closest messages quoted. Ordered by that share."""
    msgs = [m for m in msgs if m.author_id in names and text_of(m)]
    if not msgs:
        return "No message from the members to look at."
    vec = await vectors(store, embedder, msgs)
    q, *refs = await embedder.embed([f"messages qui montrent que la personne est {trait}"]
                                    + [f"messages qui montrent que la personne est {r}" for r in REFERENCE_TRAITS],
                                    query=True)

    def score(v: list[float]) -> float:
        # a vague message ("Ah là c'est pas nous 🤣") is close to every trait: what counts is how much closer it is
        # to this one than to unrelated ones
        dot = lambda a: sum(x * y for x, y in zip(a, v))
        return dot(q) - sum(map(dot, refs)) / len(refs)
    scored = [(score(vec[(m.ts, m.author_id)]), m) for m in msgs if (m.ts, m.author_id) in vec]
    if not scored:
        return "No message could be read."
    all_scores = sorted((s for s, _ in scored), reverse=True)
    threshold = all_scores[min(len(all_scores) - 1, int(len(all_scores) * TOP_SHARE))]
    per: dict[str, list[tuple[float, StoredMessage]]] = {}
    for s, m in scored:
        per.setdefault(m.author_id, []).append((s, m))
    rows = []
    for author, items in per.items():
        items.sort(key=lambda x: -x[0])
        hits = sum(1 for s, _ in items if s >= threshold)
        rate = (hits + 0.5) / (len(items) + 10)   # smoothed: 1 message out of 2 is not 50 %
        rows.append((rate, author, hits, len(items), items[:QUOTES]))
    rows.sort(key=lambda r: -r[0])
    out = [f"Trait: {trait}. Share of each member's own messages among the closest to it (writing more does not "
           "raise it), then their closest messages. Judge by what the messages mean: a joke, a question or mockery "
           "about it is not being it."]
    for rate, author, hits, n, items in rows:
        quotes = " | ".join(f"\"{text_of(m)[:160]}\"" for _, m in items)
        out.append(f"- {names[author]}: {hits} of {n} messages ({rate:.0%}). Closest: {quotes}"
                   + (" (too few messages to say)" if n < 10 else ""))
    return "\n".join(out)
