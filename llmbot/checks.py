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
          "ça ca mais avec pour dans sur ton ta tes mon ma mes moi toi fais dis t'es j'ai stp de du au aux ses sont "
          "rien était c'était parce trop très bien ouais".split())
# "traduis en anglais", "réponds en français": the language is the request itself
_LANGUAGE_ASKED = re.compile(r"tradui|translat|en (?:anglais|fran[çc]ais|arabe|darija|espagnol)|in (?:english|french)",
                             re.I)


def language(text: str) -> str | None:
    """"en" or "fr" when the words clearly say so, else None (too short, mixed, darija, a name)."""
    if _LANGUAGE_ASKED.search(text):
        return None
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
    if re.search(r"tout le monde|\bchacun|\bchaque\b|everyone|\btous\b|\bvous\b", asked):
        return None   # "roast tout le monde": every member is spoken to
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

_FILLER = {"wsh", "wesh", "yo", "mdr", "ptdr", "wallah", "frr", "frero", "gros", "attends", "ecoute", "bon", "oui", "non",
           "ok", "bah", "ben", "allez"}


def _pairs(text: str) -> set[str]:
    """Two-word phrases, never across punctuation ("Sam Gel, le climat" gives no "gel climat")."""
    out = set()
    for chunk in re.split(r"[,.;:!?…()\[\]\"«»\n]+", _fold(text)):
        words = [w for w in _WORD.findall(chunk) if len(w) >= 3 and w not in STOPWORDS]
        out |= {f"{a} {b}" for a, b in zip(words, words[1:])}
    return out


def recycled(reply: str, own: list[str], asked: str, names: set[str] = frozenset()) -> list[str]:
    """Two-word phrases of the reply ("caca youssef", "grand courtois") already in the bot's own earlier replies
    (twice, or once when it names a member) and nowhere in what is asked: a running joke leaking into another
    subject. Pairs of names and fillers ("sam gel", "wsh sam", "mehdiurge attends") do not count."""
    seen: dict[str, int] = {}
    for text in own:
        for p in _pairs(text):
            seen[p] = seen.get(p, 0) + 1
    named = {w for n in names for w in _WORD.findall(_fold(n))}
    # twice is a loop; once is enough when it is about a member ("caca youssef", "tonton kilian"): a nickname-joke.
    # Only names, or a name and a filler ("sam gel", "wsh sam"), is no joke.
    mine = {p for p, n in seen.items() if not set(p.split()) <= named | _FILLER
            and (n >= 2 or set(p.split()) & named)}
    asked_pairs = _pairs(asked)
    asked_words = set(_WORD.findall(_fold(asked)))
    return sorted(p for p in _pairs(reply) & mine
                  if p not in asked_pairs and not set(p.split()) <= asked_words)


# ── a length the chat asked for (#21) ────────────────────────────────────────

_NUMBERS = {"une": 1, "un": 1, "1": 1, "deux": 2, "2": 2, "trois": 3, "3": 3, "quatre": 4, "4": 4, "cinq": 5,
            "5": 5, "one": 1, "two": 2, "three": 3}
_N = r"(une|un|deux|trois|quatre|cinq|one|two|three|[1-5])"
_UNIT = r"(?:phrases?|lignes?|sentences?|lines?)"
_SET_LIMIT = re.compile(
    rf"\b(?:limite[rsz]?(?:[- ]toi)?|maximum|max|pas plus de|juste|que|en|only|at most|limit yourself to)\s*(?:à|a|to)?\s*"
    rf"{_N}\s*{_UNIT}\b|\b{_N}\s*{_UNIT}\s*(?:max|maximum|par message|per message)\b", re.I)
_PER_ITEM = re.compile(r"\bchacune?s?\b|\bchaque\b|\beach\b|\bpar (?:blague|point|membre|personne)", re.I)
# A rule for the chat, said as such; "en une phrase" or "réponse courte" alone is for this reply
_STANDING = re.compile(r"limite[rsz]?[- ]?toi|par message|per message|tes r[ée]ponses|vos r[ée]ponses"
                       r"|[àa] partir de maintenant|d[ée]sormais|dor[ée]navant|from now on|tout le temps"
                       r"|arr[êe]te (?:les|tes|de faire des) pav", re.I)
_SET_SHORT = re.compile(r"r[ée]ponses?\s+(?:doivent\s+[êe]tre\s+|plus\s+)?courtes?|fais\s+court|sois\s+bref"
                        r"|arr[êe]te\s+(?:les|tes)\s+pav[ée]s|keep it short", re.I)
_LIFT = re.compile(r"(?:plus de|sans|enl[èe]ve\s+(?:la|ta)|oublie\s+(?:la|ta))\s+limite"
                   r"|tu peux (?:faire|[ée]crire|r[ée]pondre)\s+(?:des\s+)?(?:longs?|longues?|normalement)"
                   r"|r[ée]ponds?\s+normalement|plus besoin de faire court|r[ée]ponses?\s+longues?\s+(?:ok|autoris)"
                   r"|no (?:more )?limit", re.I)
SHORT_SENTENCES = 3   # "tes réponses doivent être courtes"
_KEY = "reply_sentences:"


def limit_request(text: str) -> tuple[int | None, bool]:
    """A length a message addressed to the bot asks for, in sentences (0: no more limit), and whether it is a
    rule for the chat ("limite-toi à deux phrases par message", "tes réponses doivent être courtes") or for this
    reply only ("en 4 lignes max", "réponse courte"). (None, False) when it says nothing about the reply's
    length ("10 blagues, une ligne max chacune", "c'est bien une phrase de Youssef ?")."""
    if _LIFT.search(text):
        return 0, True
    standing = bool(_STANDING.search(text))
    m = _SET_LIMIT.search(text)
    if m and not _PER_ITEM.search(text):
        return _NUMBERS[(m.group(1) or m.group(2)).lower()], standing and not m.group(0).lower().startswith("en ")
    if _SET_SHORT.search(text):
        return (SHORT_SENTENCES, True) if standing else (None, False)
    return None, False


def load_limit(store, chat_id: str) -> int:
    try:
        return int(store.get_setting(_KEY + chat_id) or 0)
    except (TypeError, ValueError):
        return 0


def save_limit(store, chat_id: str, sentences: int) -> None:
    store.set_setting(_KEY + chat_id, str(sentences) if sentences else None)


# A sentence ends on . ! ? … followed by a space or the end ("lemonde.fr", "97.500", "+3.2" go on), or at a line
# break; a numbered list item ("1. Youssef") is one line.
_SENTENCE = re.compile(r"(?:^\s*\d+[.)]\s+)?(?:[^.!?…\n]|[.!?…](?=\S))+(?:[.!?…]+(?=\s|$)|\n+|$)", re.M)


def sentences(text: str) -> list[str]:
    return [s for s in (m.group(0) for m in _SENTENCE.finditer(text)) if re.search(r"[^\W_]", s)]


def cut_to_sentences(text: str, limit: int) -> str:
    """`text` down to its first `limit` sentences (a line of a list counts as one)."""
    if len(sentences(text)) <= limit:
        return text
    end = 0
    for m in _SENTENCE.finditer(text):
        if re.search(r"[^\W_]", m.group(0)):
            limit -= 1
            end = m.end()
            if limit == 0:
                break
    return text[:end].strip()
