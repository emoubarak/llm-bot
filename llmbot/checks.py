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
    """The name of another member the reply calls out as "tu" ("t'es trop fort Victor t'as dû…", "Victor,
    t'as…") when the request is someone else's and does not name them. Only a name used to call someone: right
    before a second person word. "le caca de Victor", "que Ben Roc a", "Arthur, lui, il…" speak about them. None when it looks right."""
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


# ── talking about the author as if they were someone else ────────────────────

_GROUP_ASK = re.compile(
    r"tout le monde|\bchacun|\bchaque\b|everyone|\btous\b|\bvous\b|\bclassement|\btop ?\d+|\bliste\b"
    r"|\bprofil(?:s|ing)?\b|\bmembres?\b|\bqui (?:est|serait|sera) (?:le|la) plus\b|\bgroupe\b"
    r"|\bresum|\brecap|\bsummar|\bhistoire\b", re.I)


def self_as_third_person(reply: str, author_names: set[str], request: str) -> str | None:
    """When the reply talks ABOUT the author using one of their own names/aliases in the third person
    ("j'vas pas dire ça à arthur en face" while answering Arthurge), unless the request
    already named them or asked for a group list/ranking. Returns the name used, or None."""
    asked = _fold(request)
    if _GROUP_ASK.search(asked):
        return None
    text = _fold(reply.replace("’", "'"))
    for name in sorted(author_names, key=len, reverse=True):
        f = _fold(name)
        if len(f) < 3 or re.search(rf"(?<!\w){re.escape(f)}(?!\w)", asked):
            continue
        pat = re.escape(f)
        # "a arthur", "pour arthur", "chez arthur", "avec arthur", "arthur il ...", "arthur a ..."
        # ("va" omitted: "Arthur va dormir" is 2nd-person imperative, not 3rd person)
        if re.search(
            rf"(?:\b(?:a|pour|chez|avec|contre|devant|derriere|sans|comme)\s+{pat}(?!\w)"
            rf"|(?<!\w){pat}\s+(?:il|elle|lui|m'a|t'a|est|a|fait|dit|veut|sait|pense|croit|parle)\b)",
            text,
        ):
            return name
    return None


# ── backing down / apologizing to trash talk ─────────────────────────────────

_HOSTILE_ASK = re.compile(
    r"\b(?:fdp|fils de pute|encul\w*|connard\w*|batard\w*|salope|pute|attard\w*|debil\w*|triso|mongol\w*"
    r"|bouffon\w*|suceur\w*|boloss|useless|tg|7mar|hmar|zamel|kahba|idiot\w*|stupid\w*|moron|dumbass|stfu)\b"
    r"|ferme ta(?:\s+grande)?\s+gueule|\bta gueule\b|\bcalme[- ]?toi\b|\bsoumets[- ]?toi\b|\bbouge ton cul\b"
    r"|tu sers a (?:rien|quoi)|sale (?:bot|robot|drogu\w*|raciste|con|chien|merde)|de merde\b"
    r"|pieces detache\w*|\bmoulinex\b|grille[- ]?pain|vais te denoncer|\bshut up\b|\bfuck you\b", re.I)

# Short sharp putdowns ("NUUUUUL", "Refais cest claque", "Nul. Refais") only count on short messages so
# "le film d'hier est claque et le match etait nul" is not mistaken for an attack on the bot.
_SHORT_PUTDOWN = re.compile(r"\b(?:claqu\w*|nu+l+)\b", re.I)

_SUBMISSIVE_REPLY = re.compile(
    r"\bdesole\w*\b|\bpardon\b|\bsorry\b|\bmy bad\b|\bexcuse[- ]?moi\b"
    r"|\bok d'acc(?:ord)?\b|\bd'accord j|\b(?:je|j)me controle\b|\bje me controle\b"
    r"|\bje ferme\b|\bj'economise ma gueule\b|\bt'es dur avec moi\b|\bj'ai fait ca a la con\b"
    r"|\bok t'es vexe\b|\bc'est pas grave\b|\boui et c'est claque\b|^\s*soumis a toi\b"
    r"|^\s*ok\s+(?:chef|patron|maitre)\b", re.I)

_TECH_ERROR = re.compile(
    r"\b(?:crash|erreur|error|failed|indisponible|unavailable|hors ligne|offline"
    r"|ne peux pas generer|cannot generate|limite atteinte|limit reached)\b", re.I)


def backed_down(reply: str, request: str) -> bool:
    """True when `request` insults or bosses the bot around and `reply` apologizes or submits instead of
    clapping back."""
    asked = _fold(request.replace("’", "'"))
    hostile = bool(_HOSTILE_ASK.search(asked)) or (len(asked.split()) <= 6 and bool(_SHORT_PUTDOWN.search(asked)))
    if not hostile:
        return False
    text = _fold(reply.replace("’", "'"))
    if _TECH_ERROR.search(text):
        return False
    return bool(_SUBMISSIVE_REPLY.search(text))


# ── the bot's own running jokes (#20) ────────────────────────────────────────

_FILLER = {"wsh", "wesh", "yo", "mdr", "ptdr", "wallah", "frr", "frero", "gros", "attends", "ecoute", "bon", "oui", "non",
           "ok", "bah", "ben", "allez"}


def _pairs(text: str) -> set[str]:
    """Two-word phrases, never across punctuation ("Ben Roc, le climat" gives no "roc climat")."""
    out = set()
    for chunk in re.split(r"[,.;:!?…()\[\]\"«»\n]+", _fold(text)):
        words = [w for w in _WORD.findall(chunk) if len(w) >= 3 and w not in STOPWORDS]
        out |= {f"{a} {b}" for a, b in zip(words, words[1:])}
    return out


def recycled(reply: str, own: list[str], asked: str, names: set[str] = frozenset()) -> list[str]:
    """Two-word phrases of the reply ("caca victor", "grand courtois") already in the bot's own earlier replies
    (twice, or once when it names a member) and nowhere in what is asked: a running joke leaking into another
    subject. Pairs of names and fillers ("ben roc", "wsh ben", "arthurge attends") do not count."""
    seen: dict[str, int] = {}
    for text in own:
        for p in _pairs(text):
            seen[p] = seen.get(p, 0) + 1
    named = {w for n in names for w in _WORD.findall(_fold(n))}
    # twice is a loop; once is enough when it is about a member ("caca victor", "tonton marcel"): a nickname-joke.
    # Only names, or a name and a filler ("ben roc", "wsh ben"), is no joke.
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
    length ("10 blagues, une ligne max chacune", "c'est bien une phrase de Victor ?")."""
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
# break; a numbered list item ("1. Victor") is one line.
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
