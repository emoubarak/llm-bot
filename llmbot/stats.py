"""Counting what each member says, in code: asked "the words each one says most", the local model searched
messages that MENTION each name, then invented words nobody wrote ("cacced", "goy beam") and claimed it had
"reread the base properly" (2026-11-29). Counting is not a model's job, like arithmetic."""
from __future__ import annotations

import re
from collections import Counter

from llmbot.store import StoredMessage, _fold

# An image's text ends with the description a model wrote ("[image: A man…]"): not the member's words.
# Placeholders the bot stores ("[file video/mp4]") are not words either.
# An image description goes to the end of the message and may hold "]" itself ("[BRAND/brand]").
_DESCRIPTION = re.compile(r"\[image\s*:.*\]|\[(?:file|audio|sticker|voice)\b[^\]]*\]", re.S | re.I)
# "l'islam" counts as "islam", "c'est" as "est" (a function word)
_ELISION = re.compile(r"^(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)'")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_LAUGH_WORD = re.compile(r"^(?:m+d+r+|p+t+d+r+|l+o+l+|x+d+|(?:ha|he|hi|ah|eh|hh){2,}h*|a?ha+h*|wsh+ah+)$")
_LAUGH_EMOJI = "🤣😂😹💀😭"
# Words that say nothing about a person: French, English and darija (Latin letters) function words.
STOPWORDS = set("""
a à ai aie aient ait alors as au aucun aussi autre aux avais avait avant avec avoir ayant bah ben bien bon ca ça car ce
ceci cela celle celles celui cependant ces cet cette ceux chaque chez ci comme comment d dans de des deja déjà donc dont du
elle elles en encore es est et etaient etais etait été etre être eu eux fait faire fais fait faut il ils j je jsuis juste
l la le les leur leurs lui m ma mais me meme même mes moi mon n ne ni non nos notre nous on ont ou où par pas peu peut plus
pour pourquoi qu quand que quel quelle quelles quels qui quoi s sa sans se ses si sinon son sont sur t ta te tes toi ton
tous tout toute toutes tres très tu un une va vais vas voila voilà vos votre vous vu y c qu'il qu'elle c'est j'ai t'as
t'es j'suis jsp chui ya y'a il y a cest etait etais etaient suis oui ouais dis dit est sont ete avais avait
fais fait faites ca sais sait veux veut peux vais vas là la-bas aussi quoi trop rien tjrs toujours jamais deux trois
the a an and or but if of to in on at for with is are was were be been it its this that these those i you he she we they
me my your his her our their not no yes do does did have has had so just what who how why when where there here than then
can will would could should about from by as up out all
w wa f fi l li dial dyal dyali dialk dyalek ana nta nti howa hia huma hna ntouma ila wach ach chi bach ghir had hadi hada
hadak hadik rah kan kant kayn kayna mn men m3a ma machi mashi ou o bla walakin lah daba
""".split())


def laughs_in(text: str) -> Counter:
    """The laughs of a message (mdr, ptdr, lol, haha, 🤣…), counted apart from the words."""
    found = Counter(c for c in text if c in _LAUGH_EMOJI)
    for w in _WORD.findall(_fold(text)):
        if _LAUGH_WORD.match(w):
            w = re.sub(r"(.)\1+", r"\1", w)   # "mdrrr" counts as "mdr"
            found["haha" if re.fullmatch(r"[aeih]+", w) else w] += 1
    return found


def words_in(text: str, skip: set[str]) -> list[str]:
    """The meaningful words of a message, folded (no capitals or accents): no function word, no laugh, no URL,
    no name in `skip` (the bot's), nothing under three letters."""
    text = _URL.sub(" ", _DESCRIPTION.sub(" ", text))
    out = []
    for w in _WORD.findall(_fold(text)):
        w = _ELISION.sub("", w.replace("’", "'").strip("'-"))
        if len(w) < 3 or w in STOPWORDS or w in skip or _LAUGH_WORD.match(w):
            continue
        out.append(w)
    return out


def member_report(messages: list[StoredMessage], names: dict[str, str], *, skip: set[str], top: int = 8) -> str:
    """Per member (`names`: author id → name to show), their number of messages, the words and two-word
    expressions they wrote most, and their laughs, most talkative first. `messages` are the members' only."""
    per: dict[str, dict] = {}
    for m in messages:
        if m.author_id not in names:
            continue
        p = per.setdefault(m.author_id, {"n": 0, "words": Counter(), "pairs": Counter(), "laughs": Counter()})
        p["n"] += 1
        words = words_in(m.text, skip)
        p["words"].update(words)
        p["pairs"].update(f"{a} {b}" for a, b in zip(words, words[1:]))
        p["laughs"].update(laughs_in(_DESCRIPTION.sub(" ", m.text)))
    if not per:
        return "No message from these members in this period."
    lines = []
    for author, p in sorted(per.items(), key=lambda kv: -kv[1]["n"]):
        words = [f"{w} ({n})" for w, n in p["words"].most_common(top) if n >= 2]
        pairs = [f"\"{w}\" ({n})" for w, n in p["pairs"].most_common(3) if n >= 3]
        laughs = [f"{w} ({n})" for w, n in p["laughs"].most_common(3)]
        line = f"{names[author]}: {p['n']} messages. Words: {', '.join(words) or 'none repeated'}."
        if pairs:
            line += f" Expressions: {', '.join(pairs)}."
        if laughs:
            line += f" Laughs: {', '.join(laughs)}."
        lines.append(line)
    return "\n".join(lines)
