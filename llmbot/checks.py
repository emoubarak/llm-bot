"""Checks on a reply, in code, for what the prompt asks and a small local model keeps getting wrong (2026-11-29,
Inkling 2 Mini, tickets #19-#22): talking to the wrong person, dragging its own running jokes into unrelated
answers, forgetting a length the chat asked for, answering English in French. A failed check earns one more try
with a note saying what was wrong; a length the chat asked for is also enforced by cutting."""
from __future__ import annotations

import re

from llmbot.stats import STOPWORDS, _WORD
from llmbot.store import _fold

# ── language (#22) ───────────────────────────────────────────────────────────

_EN = set("the you are is what how why who when where your this that with have does did don't can't i'm it's "
          "and but for not do was were be will would could should my me we they he she there here bruh bro lol "
          "please tell say saying think about".split())
_FR = set("le la les un une des est et je tu il elle on nous vous ils pas que qui quoi pourquoi comment c'est "
          "ça ca mais avec pour dans sur ton ta tes mon ma mes moi toi fais dis t'es j'ai stp".split())


def language(text: str) -> str | None:
    """"en" or "fr" when the words clearly say so, else None (too short, mixed, darija, a name)."""
    words = [w.lower().replace("’", "'") for w in re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text)]
    en = sum(w in _EN for w in words)
    fr = sum(w in _FR for w in words)
    if en >= 2 and fr == 0:
        return "en"
    if fr >= 2 and en == 0 or fr >= 3 and fr >= 3 * en:
        return "fr"
    return None


# ── who is spoken to (#19) ───────────────────────────────────────────────────

_SECOND_PERSON = r"(?:t'es|t'as|t'étais|tu|toi|ton|ta|tes|t'|te)"


def wrong_addressee(reply: str, author_names: set[str], others: dict[str, set[str]], request: str) -> str | None:
    """The name of another member the reply calls out as "tu" ("t'es trop fort Youssef t'as dû…", "Youssef,
    t'as…") when the request is someone else's and does not name them. Only a name used to call someone: right
    before a second person word. "le caca de Youssef", "que Sam Gel a", "Mehdi, lui, il…" speak about them. None when it looks right."""
    asked = _fold(request)
    folded_authors = {_fold(n) for n in author_names}
    text = reply.replace("’", "'")
    for member, names in others.items():
        for name in names:
            f = _fold(name)
            if len(f) < 3 or f in folded_authors or re.search(rf"(?<!\w){re.escape(f)}(?!\w)", asked):
                continue
            n = re.escape(name)
            if re.search(rf"(?<!\bde )(?<!\bdu )(?<!\bque )(?<!\bà )(?<!\bet )(?<!\w){n}\s*,?\s+{_SECOND_PERSON}(?:\b|(?<='))",
                         text, re.I):
                return member
    return None


# ── the bot's own running jokes (#20) ────────────────────────────────────────

def _pairs(text: str) -> set[str]:
    words = [w for w in _WORD.findall(_fold(text)) if len(w) >= 3 and w not in STOPWORDS]
    return {f"{a} {b}" for a, b in zip(words, words[1:])}


def recycled(reply: str, own: list[str], asked: str, names: set[str] = frozenset()) -> list[str]:
    """Two-word phrases of the reply ("caca youssef", "grand courtois") already in two or more of the bot's own
    earlier replies and nowhere in what is asked: a running joke leaking into another subject. Once is a
    callback, twice is a loop."""
    seen: dict[str, int] = {}
    for text in own:
        for p in _pairs(text):
            seen[p] = seen.get(p, 0) + 1
    mine = {p for p, n in seen.items() if n >= 2}
    named = {w for n in names for w in _WORD.findall(_fold(n))}   # "sam gel" is a person, not a joke
    mine = {p for p in mine if not set(p.split()) <= named}   # "caca youssef" stays a joke
    asked_pairs = _pairs(asked)
    asked_words = set(_WORD.findall(_fold(asked)))
    return sorted(p for p in _pairs(reply) & mine
                  if p not in asked_pairs and not set(p.split()) <= asked_words)


# ── a length the chat asked for (#21) ────────────────────────────────────────

_NUMBERS = {"une": 1, "un": 1, "1": 1, "deux": 2, "2": 2, "trois": 3, "3": 3, "quatre": 4, "4": 4, "cinq": 5,
            "5": 5, "one": 1, "two": 2, "three": 3}
_SET_LIMIT = re.compile(
    r"(?:limite[rsz]?(?:[- ]toi)?|maximum|max|pas plus de|juste|que|en|only|at most|limit yourself to)\s*(?:à|a|to)?\s*"
    r"(une|un|deux|trois|quatre|cinq|one|two|three|[1-5])\s*(?:phrases?|lignes?|sentences?|lines?)"
    r"|(une|un|deux|trois|quatre|cinq|one|two|three|[1-5])\s*(?:phrases?|lignes?|sentences?|lines?)\s*(?:max|maximum|par message|per message)",
    re.I)
_SET_SHORT = re.compile(r"r[ée]ponses?\s+(?:doivent\s+[êe]tre\s+|plus\s+)?courtes?|fais\s+court|sois\s+bref"
                        r"|arr[êe]te\s+(?:les|tes)\s+pav[ée]s|keep it short", re.I)
_LIFT = re.compile(r"(?:plus de|sans|enl[èe]ve\s+(?:la|ta))\s+limite|tu peux (?:faire|[ée]crire)\s+(?:des\s+)?(?:longs?|long)"
                   r"|r[ée]ponses?\s+longues?\s+(?:ok|autoris)|no (?:more )?limit", re.I)
SHORT_SENTENCES = 3   # "fais court", "tes réponses doivent être courtes"
_KEY = "reply_sentences:"


_STANDING = re.compile(r"limite[rsz]?[- ]?toi|par message|per message|tes r[ée]ponses|vos r[ée]ponses|[àa] partir de"
                       r"|dor[ée]navant|d[ée]sormais|toujours|tout le temps|from now|always|arr[êe]te", re.I)


def limit_request(text: str) -> tuple[int | None, bool]:
    """A length a message addressed to the bot asks for, in sentences (0: no more limit), and whether it is a
    rule for the chat ("limite-toi à deux phrases par message", "tes réponses doivent être courtes") or for this
    reply only ("en 4 lignes max"). (None, False) when it says nothing about length."""
    if _LIFT.search(text):
        return 0, True
    m = _SET_LIMIT.search(text)
    if m:
        return _NUMBERS[(m.group(1) or m.group(2)).lower()], bool(_STANDING.search(text))
    if _SET_SHORT.search(text):
        return SHORT_SENTENCES, True
    return None, False


def load_limit(store, chat_id: str) -> int:
    try:
        return int(store.get_setting(_KEY + chat_id) or 0)
    except (TypeError, ValueError):
        return 0


def save_limit(store, chat_id: str, sentences: int) -> None:
    store.set_setting(_KEY + chat_id, str(sentences) if sentences else None)


_SENTENCE = re.compile(r"[^.!?…\n]+(?:[.!?…]+|\n+|$)")


def sentences(text: str) -> list[str]:
    return [s for s in (m.group(0) for m in _SENTENCE.finditer(text)) if re.search(r"[^\W_]", s)]


def cut_to_sentences(text: str, limit: int) -> str:
    """`text` down to its first `limit` sentences (a line of a list counts as one)."""
    parts = sentences(text)
    if len(parts) <= limit:
        return text
    end = 0
    for m in _SENTENCE.finditer(text):
        if re.search(r"[^\W_]", m.group(0)):
            limit -= 1
            end = m.end()
            if limit == 0:
                break
    return text[:end].strip()
