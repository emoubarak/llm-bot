"""Natural-language mode: the model reads the request, decides what to do and
calls tools (history, image generation, spend, web search, weather…), then answers."""
from __future__ import annotations

import difflib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from llmbot import checks, deploys, faces, github_tools, meaning, openrouter, prompts, reminders, runtime_config, stats, webtools
from llmbot.personas import Registry
from llmbot.config import MESSAGE_DEFAULTS, Settings, message
from llmbot.context import fmt_time, format_message
from llmbot.media import load_image, load_signal_image
from llmbot.openrouter import OpenRouter, OpenRouterError, data_url
from llmbot.store import Store, StoredMessage

logger = logging.getLogger("llmbot.agent")

SILENCE = "[nothing]"
# Images need an image engine (IMAGE_BASE_URL or an OpenRouter key): without an image model
# the tool is not offered at all, so the model cannot promise an image it cannot make.
IMAGE_UNAVAILABLE = "Refused: image creation is disabled on this bot (empty IMAGE_MODEL in .env)."
ASPECT_RATIOS = {"1:1", "1:2", "2:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9", "9:21", "auto"}
MAX_ROUNDS = 5
# Said in the chat when the model's last word is still a tool call written as text.
NO_FINAL_ANSWER = MESSAGE_DEFAULTS["msg_lost_in_tools"]  # the default; the page can change it
# A tool call the model wrote as text instead of a real call: Qwen's XML form
# (<tool_call><function=name><parameter=k>v</parameter></function></tool_call>) or JSON in <tool_call>.
_TOOL_MARKUP = re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)|<function=[^>]*>.*?(?:</function>|\Z)", re.S)
_XML_CALL = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|\Z)", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>\s*(.*?)\s*</parameter>", re.S)


# The character asks for this slang ("mdr", "wallah"), and a small model turns it into a tic (2026-11-29, Inkling 2
# Mini): 30 of its 42 replies since the new character opened on "mdr" or "wallah" (Qwen3.8: 1 of 13). Only words
# that are nothing but a tic: "bon", "gros", "ah" open real sentences ("Bon appétit", "Gros débat").
# The asker's name at the start is left alone: "Arthurge, sans conteste : 637 messages" is an answer.
_INTERJECTION = re.compile(r"^\s*(mdr+|ptdr+|lol|xd|wallah|wesh|wsh|frr|fr[ée]ro)\b[\s,.!:;]*", re.I)
# "Arthurge: Arthurge: lilo…": the same "Name:" written twice in a row
_DOUBLE_LABEL = re.compile(r"^(\s*[^\W\d][^:\n]{0,40}:\s*)(?:\1)+", re.M)
TIC_MEMORY = 5


_SEVERAL = re.compile(r"\b(\d+|deux|trois|quatre|cinq|plusieurs|variantes?|versions|several|two|three|images|memes)\b")
_IMAGE_ASK = re.compile(r"\b(genere|fais|fait|cree|dessine|make|draw|generate)\b.{0,40}\b(meme|image|photo|dessin|"
                        r"montage|picture)\b")
_IMAGE_REWORK = re.compile(r"\b(refai[st]?|modifi\w*|change\w*|rends?|ajoute\w*|mets?|en plus|en moins|en mode"
                           r"|plus (?:gros|maigre|noir|blanc|moche|beau|grand|petit|realiste|dramatique))\b")
_IMAGE_PROMISE = re.compile(r"\b(je (?:te )?refais|je genere|en image|voila (?:la |l'|le |les ))\b")
_FAKE_MEDIA = re.compile(r"\[(?:generated image|gif)\b[^\]]*\]", re.I)
_FIRST_PERSON = re.compile(r"\b(moi|me|m'|ma tete|mon visage|je|j')\b")


def _names_in(name: str, text: str) -> bool:
    """A name written in a text, whole words, accents and capitals ignored, one typo forgiven in a name of 6
    letters or more ("badredinne" for Badreddine, 2026-12-04)."""
    n = re.sub(r"[^a-z0-9]+", " ", stats._fold(name)).strip()
    n = re.sub(r"^(le|la|les|l|the) (?=\S)", "", n)   # "le gars d'en face" in "un meme du gars d'en face"
    words = re.sub(r"[^a-z0-9]+", " ", stats._fold(text)).split()
    if not n:
        return False
    if f" {n} " in " " + " ".join(words) + " ":
        return True
    size = len(n.split())
    if len(n.replace(" ", "")) < 6:
        return False
    return any(difflib.SequenceMatcher(None, n, " ".join(words[i:i + size])).ratio() >= 0.85
               for i in range(len(words) - size + 1))


def _face_names(row) -> list[str]:
    """The name of a saved photo, then the other names of a character (People page)."""
    keys = row.keys() if hasattr(row, "keys") else []
    aliases = row["aliases"] if "aliases" in keys else ""
    return [row["name"], *(a.strip() for a in (aliases or "").split(",") if a.strip())]

# "montre-moi d'abord", "envoie-le moi", "garde-le ici": the owner wants to see it before the group does (folded)
# only the owner's own instructions, not words of the caption ("qui dit viens ici", "qui montre ses muscles")
_SHOW_FIRST = re.compile(r"\b(montre[- ]?(le|la|les)?[- ]?moi|fais[- ](le )?voir|envoie[- ]?(le|la)?[- ]?moi|"
                         r"garde[- ]?(le|la)?[- ]?(ici|pour moi)|pas dans le groupe|en prive|avant de l'?envoyer|"
                         r"show (it to )?me)\b")   # the bot's last replies in the chat whose opening word is not repeated


def opener(text: str) -> str:
    m = _INTERJECTION.match(text or "")
    return re.sub(r"(.)\1+", r"\1", m.group(1).lower()).replace("é", "e") if m else ""


def drop_tics(text: str, previous: list[str]) -> str:
    """`text` without the opening interjection it shares with one of the bot's `previous` replies, and without a
    "Name:" label doubled. Nothing is dropped when it would leave no word."""
    out = _DOUBLE_LABEL.sub(r"\1", text)
    tic = opener(out)
    if tic and tic in {opener(p) for p in previous}:
        while opener(out) == tic:   # "mdr mdr …"
            out = _INTERJECTION.sub("", out, count=1)
    out = out.strip()
    if not re.search(r"[^\W\d_]", out):
        return text
    return out[0].upper() + out[1:] if text.lstrip()[:1].isupper() else out


def strip_tool_markup(text: str) -> str:
    """The text without any tool call written in it, so markup never reaches the chat."""
    return _TOOL_MARKUP.sub("", text or "").strip()


# 2026-11-06, local Qwen at Q2: one answer was the asker's line copied with its "[06:38] Name: " header,
# the next one the model's reasoning written as the answer ("I need to… The user is saying… Let me draft").
# Replayed on the 103 bot answers stored then: these two were the only ones flagged.
_LINE_HEADER = re.compile(r"^\s*\[(?:[A-Z][a-z]{2} |\d{2}/\d{2} )?\d{1,2}:\d{2}\]\s*([^:\n]{1,60}?)\s*:")
_REASONING = re.compile(
    r"\bthe user(?:'s)?\b|\blet me (?:draft|write|think|look|check|craft|answer|respond|reply)\b"
    r"|\b(?:draft|final answer|my reply|my response)\s*:"
    r"|^(?:okay|ok|alright|hmm)[,.]?\s+(?:so\s+)?(?:i|the|let|we)\b", re.I | re.M)
_PLANNING_OPENER = re.compile(r"^\s*(?:i need to|i should|i'll|i will|i must|we need to|let me|let's see)\b", re.I)
# Said to the model, never posted, when its answer is rejected; it gets one more try.
RETRY_NOTE = ("(Not posted: your last output {why}. Write only the message to post in the chat, in the language "
              "of the conversation: no reasoning, no notes about the request, no copy of a message.)")
_WHY = {"echo": "copied a message of the conversation instead of answering it",
        "reasoning": "was your reasoning about how to answer, not the answer"}
# Said to the model, never posted, when a check of checks.py fails: it gets one more try.
FIX_NOTE = "(Not posted: {why}. Write the message again, fixed. Only the new message, nothing else.)"
# Said to the model, never posted, when its answer is far above the word budget: it rewrites it shorter.
SHORTEN_NOTE = ("(Not posted: {words} words, the limit is {budget}. Rewrite it in at most {budget} words, same "
                "language and tone, keep the best of it. Only the new message, nothing else.)")
# The live conversation shown to the model: since the last pause this long, at most this many lines.
GAP_MS = 2 * 3600 * 1000
WINDOW_LINES = 20
SHOWN_GAP_MS = 30 * 60 * 1000   # a pause this long inside the window is written as "(40 min later)"
HISTORY_OWN_WORDS = 50          # and in what get_history and search_messages return
OWN_WORDS = 20                  # older bot replies in the window: their first words only
RECENT_OWN_WORDS = 80           # the last RECENT_OWN_COUNT bot replies in the window: kept full enough to follow up on
RECENT_OWN_COUNT = 2
MAX_IMAGES = 6                  # images sent to the model in one call, the latest first (3 per message at most)
PENDING_IMAGE = "pending_image"  # placeholder of an image part, filled in by Agent._load_images
STATS_SCAN = 5000               # messages member_stats counts on at most (the store keeps 2000 per chat)
THREAD_TURNS = 7                # the end of the reply chain with the bot: at most 3 of its own replies


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def answer_problem(text: str, bot_name: str, recent: list[str], names: tuple[str, ...] = ()) -> str | None:
    """Why an answer must not be posted: "echo" (a line of the transcript copied back, header or not),
    "reasoning" (the model thinking aloud), or None when it is a reply. `names`: the people of the
    conversation, whose "Name:" in front of a copied message is still an echo."""
    if not text.strip():
        return None
    header = _LINE_HEADER.match(text)
    if header and header.group(1).strip().lower() != bot_name.lower():
        return "echo"
    # "Name: …" alone is a legit answer too (a profile of each person): an echo only when what follows is a
    # message of the conversation copied back (2026-11-07, a profiling answer was silenced by the plain rule)
    body = _LINE_HEADER.sub("", text, count=1).strip()
    for n in names:
        if n and n.lower() != bot_name.lower() and body.lower().startswith(n.lower() + ":"):
            body = body[len(n) + 1:]
            break
    body = _norm(body)
    if len(body) >= 20 and any(r and (body == _norm(r) or body.startswith(_norm(r)) and len(_norm(r)) >= 20)
                               for r in recent):
        return "echo"
    if _REASONING.search(text) or (_PLANNING_OPENER.match(text) and "\n\n" in text.strip()):
        return "reasoning"
    return None


# Reply length, decided in code (2026-11-07). Measured on the group: a person's turn is 9 words (median, p90 28),
# the bot's replies were 75 (p90 209) although the prompt said "same length as the others". Research agrees that
# vague length instructions do not hold and that models cannot count their own words: the budget is a number
# given with the request, counted afterwards, with one shorter rewrite when it is clearly exceeded.
# Measured on the group (2026-12-15): users write 6 words median (p90 15), Mop wrote 23 median (p90 52, max 279).
# Tighter budgets + rewrite/cut thresholds keep replies punchy like Signal messages and avoid walls of text,
# while still leaving room for a full group ranking (~10-12 words per member).
BUDGETS = {"short": 25, "medium": 50, "long": 130}
# max_tokens per class: a safety net above the budget, wide enough for a tool call (a meme's captions or image prompt)
TOKEN_CAPS = {"short": 300, "medium": 450, "long": 800}
OVER = 1.4   # words above budget × OVER: the model is asked once for a shorter version
CUT = 1.8    # still above budget × CUT after that: cut after the last whole sentence that fits
_LONG_ASK = re.compile(
    r"\br[ée]sum|\br[ée]cap|\bsummar|\bexpliqu|\bexplain|\blistes?\b|\blist\b|\bprofiling\b|\bprofils? de\b"
    r"|d[ée]taill|\banalys|\bcompar|\bconseils\b|\badvice\b|\brecettes?\b|\brecipes?\b|\b[ée]tapes\b|\bsteps\b"
    r"|\btuto(?:s|riel)?\b|\btradui|\btranslat|\bclassement|\bclasse[rsz]?\b|\btop ?\d+|\btier ?list|\branking"
    r"|\brank\b|\bchaque (?:membre|personne)|\bchacun\b|\beach member|\beveryone\b"
    r"|\btickets?\b|\bissues?\b|\bbugs?\b|\bprs?\b|\bpull requests?\b|\bstatut\b|\bstatus\b|\bworkflows?\b"
    r"|\bbacklog\b|\bdoublons?\b", re.I)
_MEDIUM_ASK = re.compile(
    r"\broast|\bclash|\bblagues?\b|\bjokes?\b|\bimite|\bimitate|\bparle[rsz]?\b.{0,15}\bcomme\b|\btalk like"
    r"|\bpo[èe]mes?\b|\bpoems?\b|\bchansons?\b|\bsongs?\b|\bhistoire\b|\bstory\b|\bavis\b|\bopinion"
    r"|\bt.?en penses|\bpenses?[- ]tu\b|\btu penses\b|\btu crois\b|\bcrois[- ]tu\b|\bpourquoi\b|\bwhy\b"
    r"|\bcomment\b|\bhow\b|\bc.?est quoi\b|\bwhat is\b|\bc.?est qui\b|\bwho is\b|\bd[ée]bat|\bdebate"
    r"|\bargumente|\bd[ée]fends?\b|\bvs\b|\bou (?:bien|plut)|\bjeux? de mots?\b|\bpuns?\b|\bid[ée]es\b"
    r"|\bideas\b|\bsurnoms\b|\bnicknames\b|\bpunchlines?\b", re.I)
# a request to redo or come back to what the bot said: its words are the subject ("en 4 lignes", "de quel dossier tu
# parles", "check proprement")
_REWORK = re.compile(r"\bref(?:ai|ais|ait)\b|\breformul|\bredis\b|\btu parles\b|\btu veux dire|\bc.?est quoi (?:ce|ton|ta)"
                     r"|\bcheck|\bv[ée]rifie|\bcorrige|\bencore\b|\bpareil\b|\bsame\b|\bagain\b", re.I)
_WHO_IS_MOST = re.compile(r"\bqui (?:est|serait|sera) (?:le|la) plus\b|\bc.?est qui (?:le|la) plus\b|\bwho(?:'s| is| would be) the most\b",
                          re.I)
_SENTENCE_END = re.compile(r"[.!?…](?=\s|$)|\n")
# tools whose answer is a summary or a read: the reply may be long; a web lookup or member ranking: at least medium
_LONG_TOOLS = {"get_history", "search_messages", "read_page", "member_stats", "what_changed",
               "list_issues", "project_status", "create_issue", "comment_issue"}
_MEDIUM_TOOLS = {"web_search", "rank_members"}


def drop_images(messages: list[dict]) -> bool:
    """Replace every image part of `messages` by a note, in place. True when there was one."""
    found = False
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for i, part in enumerate(content):
                if part.get("type") == "image_url":
                    content[i] = {"type": "text", "text": "[image the model could not read]"}
                    found = True
    return found


def length_class(text: str, *, with_image: bool = False) -> str:
    """How long the reply to `text` may be: short by default, long for a summary, an explanation, a list;
    medium for a roast, a joke, a character's voice, an opinion, a question why or how. A link read with
    read_page makes it long afterwards (class_after_tools), a link merely shared does not."""
    if _LONG_ASK.search(text):
        return "long"
    if _MEDIUM_ASK.search(text) or with_image:
        return "medium"
    return "short"


def class_after_tools(cls: str, used: set[str]) -> str:
    if used & _LONG_TOOLS:
        return "long"
    if used & _MEDIUM_TOOLS and cls == "short":
        return "medium"
    return cls


def word_count(text: str) -> int:
    return len(text.split())


def cut_to_words(text: str, limit: int, *, truncated: bool = False) -> str:
    """`text` ended after its last whole sentence within `limit` words. A reply cut off by max_tokens is
    brought back to its last whole sentence even when short. With no sentence end that fits: the words
    that fit and "…"."""
    if word_count(text) <= limit and not truncated:
        return text
    best = None
    for m in _SENTENCE_END.finditer(text):
        if word_count(text[:m.end()]) > limit:
            break
        if text[:m.end()].strip():
            best = m.end()
    if best is not None:
        return text[:best].strip()
    words = text.split()[:limit]
    return " ".join(words).rstrip(" ,;:") + "…"


def _pause(ms: int) -> str:
    minutes = ms // 60000
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h" + (f" {minutes % 60:02d}" if minutes % 60 else "")


def tool_calls_in_text(text: str) -> list[dict]:
    """Tool calls the model wrote as text, in the OpenAI shape, so they still run when the
    server did not recognise them. Parameter values are read as JSON when they are JSON
    (numbers, lists), as plain text otherwise."""
    calls = []
    for i, block in enumerate(re.findall(r"<tool_call>(.*?)(?:</tool_call>|\Z)", text or "", re.S)):
        name, args = None, {}
        m = _XML_CALL.search(block)
        if m:
            name = m.group(1)
            for key, value in _XML_PARAM.findall(m.group(2)):
                try:
                    args[key] = json.loads(value)
                except ValueError:
                    args[key] = value
        else:
            try:
                data = json.loads(block.strip())
                name, args = data.get("name"), data.get("arguments") or {}
            except (ValueError, AttributeError):
                continue
        if name:
            calls.append({"id": f"text_call_{i}", "type": "function",
                          "function": {"name": str(name), "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls
MAX_TOOL_HISTORY = 300

GET_HISTORY_TOOL = {"type": "function", "function": {
    "name": "get_history",
    "description": "Reads more messages from this conversation than the recent ones provided. "
                   "Useful to summarize a long period or find something old.",
    "parameters": {"type": "object", "properties": {
        "count": {"type": "integer", "description": "Number of messages to read (max 300)."},
        "since_hours": {"type": "number", "description": "Only keep messages from the last N hours."},
    }},
}}
SEARCH_MESSAGES_TOOL = {"type": "function", "function": {
    "name": "search_messages",
    "description": "Finds old messages of this conversation by keywords (all the words must appear; accents and "
                   "capitals do not matter). Use it to find who said what, when, about a topic. get_history only "
                   "reads the latest messages.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Words to look for, e.g. 'restaurant lyon'. May be empty "
                                                 "with author, to read that member's latest messages."},
        "author": {"type": "string", "description": "Only the messages WRITTEN by this member (a display name, "
                                                  "first name or nickname). A name in query finds messages that "
                                                  "mention it, not the ones that person wrote."},
        "limit": {"type": "integer", "description": "How many matches to return (default 15, max 50)."},
        "since_hours": {"type": "number", "description": "Only look at the last N hours."},
    }},
}}
RANK_MEMBERS_TOOL = {"type": "function", "function": {
    "name": "rank_members",
    "description": "For \"who is the most X\", \"who would most likely X\" about the members: reads every member's "
                   "messages by meaning and returns, per member, how much of what they write is close to X (a share, "
                   "so writing more does not win) and their closest messages quoted, for you to judge.",
    "parameters": {"type": "object", "properties": {
        "trait": {"type": "string", "description": "The trait, in a few words, in French, spelled out: \"très sportif, "
                                                  "va à la salle\", \"fan de foot\", \"obsédé par le démiurge\"."},
    }, "required": ["trait"]},
}}
MEMBER_STATS_TOOL = {"type": "function", "function": {
    "name": "member_stats",
    "description": "Counts, over the whole stored history of this conversation, what each member writes: number "
                   "of messages, the words and expressions they use most, their laughs. For any question about "
                   "who talks most, someone's favourite words or expressions, a member's habits in numbers.",
    "parameters": {"type": "object", "properties": {
        "member": {"type": "string", "description": "Only this member (display name, first name or nickname). "
                                                  "Empty: every member."},
        "since_hours": {"type": "number", "description": "Only the last N hours. Empty: everything stored."},
    }},
}}
REMIND_TOOL = {"type": "function", "function": {
    "name": "remind",
    "description": "Posts a message in this conversation later. Work out the time yourself from the current date "
                   "and time you were given.",
    "parameters": {"type": "object", "properties": {
        "message": {"type": "string", "description": "Exactly what to post when the time comes, in the language of "
                                                     "the conversation, addressed to whoever asked."},
        "in_minutes": {"type": "number", "description": "Post it this many minutes from now (for 'in 20 minutes')."},
        "at": {"type": "string", "description": "Or the moment itself, group time: YYYY-MM-DD HH:MM."},
    }, "required": ["message"]},
}}
LIST_REMINDERS_TOOL = {"type": "function", "function": {
    "name": "list_reminders",
    "description": "Lists the reminders still waiting in this conversation, with their numbers. Pass cancel_id to cancel one.",
    "parameters": {"type": "object", "properties": {
        "cancel_id": {"type": "integer", "description": "Number of the reminder to cancel."},
    }},
}}
REMEMBER_WHO_TOOL = {"type": "function", "function": {
    "name": "remember_who",
    "description": "Saves another name of a member of this chat, only when the message you answer tells it "
                   "(\"OZ c'est Oscar\", \"Lilo = Benroc\", the answer to your \"c'est qui X ?\"): the member's "
                   "name and their other names. Never for someone outside the chat, never from a guess or a joke, "
                   "never for a name already listed under Who is who.",
    "parameters": {"type": "object", "properties": {
        "names": {"type": "array", "items": {"type": "string"},
                  "description": "The names of the same person: display name, first name, nicknames."},
        "about": {"type": "string", "description": "Optional, a few words on who they are if that was said "
                                                   "(\"Badr's brother\", \"not in the group\")."},
    }, "required": ["names"]},
}}
GENERATE_IMAGE_TOOL = {"type": "function", "function": {
    "name": "generate_image",
    "description": "Generates an image, or edits/combines conversation images passed as references.",
    "parameters": {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "Precise description of the wanted image (or of the edit)."},
        "aspect_ratio": {"type": "string", "enum": sorted(ASPECT_RATIOS),
                         "description": "Format. 'auto' when starting from a reference image."},
        "reference_images": {"type": "array", "items": {"type": "string"},
                             "description": "Image identifiers from the conversation (img1, img2…) to use as references."},
        "people": {"type": "array", "items": {"type": "string"},
                   "description": "Names of people whose saved photo is used as the reference for their face "
                                  "(listed under People with a photo)."},
        "top_text": {"type": "string", "description": "Meme caption written at the top of the image, short."},
        "bottom_text": {"type": "string", "description": "Meme caption written at the bottom of the image, short."},
    }, "required": ["prompt"]},
}}
REMEMBER_FACE_TOOL = {"type": "function", "function": {
    "name": "remember_face",
    "description": "Saves the photo of a person, used later as the reference for their face in generate_image "
                   "(people=[name]). Only when the owner gives a photo and says who it is (\"c'est Karim\"). "
                   "One photo per person: a new one replaces the old one. forget=true drops it.",
    "parameters": {"type": "object", "properties": {
        "person": {"type": "string", "description": "Who is on the photo: their name or nickname."},
        "image": {"type": "string", "description": "The photo's identifier in the conversation (img1, img2…)."},
        "forget": {"type": "boolean", "description": "True to delete the saved photo of this person."},
    }, "required": ["person"]},
}}
SEND_TO_GROUP_TOOL = {"type": "function", "function": {
    "name": "send_to_group",
    "description": "Posts this reply's image (and an optional message) in one of the owner's groups instead of "
                   "here, so the group discovers it there. Your own reply stays in this private chat.",
    "parameters": {"type": "object", "properties": {
        "group": {"type": "string", "description": "The group's name. Empty: the group of the people in the "
                                                   "image when there is only one."},
        "message": {"type": "string", "description": "Optional text posted with the image in the group."},
    }},
}}
WHAT_CHANGED_TOOL = {"type": "function", "function": {
    "name": "what_changed",
    "description": "What was put online on the projects this group follows, over a period: each deploy (prod = the "
                   "version clients use, test = the test version) with the changes it brought, and the new versions of "
                   "the mobile apps. For \"what changed in prod this week?\", \"what's new on the site since Monday?\".",
    "parameters": {"type": "object", "properties": {
        "since_hours": {"type": "number", "description": "The period, in hours back from now (a week: 168). "
                                                        "Work it out from the date and time you are given."},
        "env": {"type": "string", "enum": ["prod", "test", "all"], "description": "Only prod, only test, or both (default)."},
    }},
}}
GET_SPEND_TOOL = {"type": "function", "function": {
    "name": "get_spend",
    "description": "What the bot cost (today, 30 days).",
    "parameters": {"type": "object", "properties": {}},
}}


# What the prompt says about each web tool, in the order they are listed.
WEB_TOOL_HINTS = [
    ("web_search", "web_search for anything recent or that you do not know for sure (never guess a price, score or news)"),
    ("read_page", "read_page to read a link"),
    ("get_weather", "get_weather"),
    ("get_time", "get_time for another timezone"),
    ("calculate", "calculate for any arithmetic"),
    ("pick_random", "pick_random for heads or tails, dice and drawing between options (you cannot be random yourself)"),
]


def is_project_req(req: "AgentRequest | None") -> bool:
    """True for a Signal group linked to at least one project repository (not private DM, not fun groups)."""
    return bool(getattr(req, "deploy_repos", None)) and not bool(getattr(req, "private", False))


def issue_write_allowed(settings: Settings, req: "AgentRequest | None") -> bool:
    access = getattr(settings, "project_issue_access", "members")
    if access == "off":
        return False
    if access == "owner" and not bool(getattr(req, "owner", False)):
        return False
    return True


def tools_for(settings: Settings, req: "AgentRequest | None" = None) -> list[dict]:
    """The tools the model is offered, given what this bot can actually do. Project groups keep practical
    tools only (no memes, GIFs, member trait rankings or personal face photos) and gain GitHub project tools."""
    project = is_project_req(req)
    has_repos = bool(getattr(req, "deploy_repos", None))
    tools = [GET_HISTORY_TOOL]
    if settings.tool_enabled("search_messages"):
        tools.append(SEARCH_MESSAGES_TOOL)
    if settings.tool_enabled("member_stats"):
        tools.append(MEMBER_STATS_TOOL)
    if not project and settings.embed_model and settings.tool_enabled("rank_members"):
        tools.append(RANK_MEMBERS_TOOL)
    if settings.tool_enabled("remind"):
        tools.extend([REMIND_TOOL, LIST_REMINDERS_TOOL])
    if settings.tool_enabled("remember_who"):
        tools.append(REMEMBER_WHO_TOOL)
    if settings.images_enabled:
        tools.append(GENERATE_IMAGE_TOOL)
    if settings.tool_enabled("get_spend"):
        tools.append(GET_SPEND_TOOL)
    if has_repos:
        if settings.tool_enabled("what_changed"):
            tools.append(WHAT_CHANGED_TOOL)
        if settings.tool_enabled("list_issues"):
            tools.append(github_tools.LIST_ISSUES_TOOL)
        if settings.tool_enabled("project_status"):
            tools.append(github_tools.PROJECT_STATUS_TOOL)
        if issue_write_allowed(settings, req):
            if settings.tool_enabled("create_issue"):
                tools.append(github_tools.CREATE_ISSUE_TOOL)
            if settings.tool_enabled("comment_issue"):
                tools.append(github_tools.COMMENT_ISSUE_TOOL)
    if settings.web_tools:
        tools.extend(t for t in webtools.TOOLS if settings.tool_enabled(t["function"]["name"]))
    if not project and settings.gifs_enabled:
        tools.append(webtools.SEND_GIF_TOOL)
    if not project and settings.memes_enabled:
        tools.append(webtools.MAKE_MEME_TOOL)
    owner = bool(getattr(req, "owner", False))
    if not project and settings.images_enabled and owner and settings.tool_enabled("remember_face"):
        tools.append(REMEMBER_FACE_TOOL)
    if owner and getattr(req, "private", False) and getattr(req, "groups", None) and settings.tool_enabled("send_to_group"):
        tools.append(SEND_TO_GROUP_TOOL)
    return tools


@dataclass
class AgentResult:
    text: str
    images: list[tuple[bytes, str]] = field(default_factory=list)
    memes: int = 0
    recycle_refusals: int = 0  # make_meme captions refused for recycling the bot's own jokes
    meme_subject: str = ""
    image_costs: list[tuple[str, float]] = field(default_factory=list)  # (model, cost)
    chat_cost: float = 0.0
    chat_model: str = ""
    silent: bool = False
    people: list[str] = field(default_factory=list)  # whose photo went into an image of this reply
    ask_who: str = ""    # a name nobody knows: the owner is asked who it is, no image in this reply
    send_to: str | None = None   # a group to post this reply's images in, instead of here (send_to_group)
    send_to_name: str = ""
    group_text: str = ""
    pending_saved: bool = False  # a pending issue draft was saved and waits for the reply's bot message ts
    pending_owner_id: str = ""   # user_id owning the saved pending draft row in store


@dataclass
class AgentRequest:
    chat_id: str
    chat_name: str | None
    user_id: str
    thread: list[StoredMessage]      # reply chain ending with the current message
    window: list[StoredMessage]      # recent messages before the thread, for context
    quoted: StoredMessage | None     # the message replied to, if any (may be in thread)
    images_remaining: int
    # Timestamp of the last /clear in this chat: nothing before it is shown to the
    # model, and get_history cannot reach past it. None = never cleared.
    context_start: int | None = None
    # Called each time the model has answered a call (the handler's "model is loading" notice stops there)
    on_model_reply: Callable[[], None] | None = None
    owner: bool = False      # written by OWNER_NUMBER
    private: bool = False    # a private chat, not a group
    groups: dict[str, str] = field(default_factory=dict)  # the owner's groups the bot is in: name -> chat id
    deploy_repos: list[str] = field(default_factory=list)  # the repositories this chat follows (deploy feeds)
    use_fallback: bool = False  # route straight to OpenRouter fallback (e.g. while local GPU is paused)


class Agent:
    def __init__(self, settings: Settings, store: Store, llm: OpenRouter, registry: Registry, tz: ZoneInfo) -> None:
        self.settings = settings
        self.store = store
        self.llm = llm
        self.registry = registry
        self.tz = tz
        self._deploys: deploys.DeployService | None = None   # what_changed reads GitHub through it

    # ── prompt building ─────────────────────────────────────────────────────

    def _system(self, req: AgentRequest) -> str:
        s = self.settings
        now = datetime.now(self.tz)
        project = is_project_req(req)
        offered = tools_for(s, req)
        offered_names = {t["function"]["name"] for t in offered}
        personas = ""
        if not project and self.registry.personas:
            personas = "\n\nCharacters or styles you may be asked to adopt (follow the instruction):\n" + "\n".join(
                f"- {c.name} : {c.prompt.replace(chr(10), ' ')[:300]}" for c in self.registry.personas)
        where = f' in the group "{req.chat_name}"' if req.chat_name else " in private"
        can: list[str] = [
            '- summarize the conversation (a period, the last N messages, "since yesterday"): the latest messages '
            "are provided below, call get_history if you need more or older ones;",
            "- answer questions, analyze an exchange, help track and move the project forward;"
            if project else
            "- answer a question, explain, give an opinion, analyze an exchange, roast someone (in the tone "
            "the group uses between friends, no apology and no lecture), argue a debate pro/con, "
            "speak in a character's voice;",
        ]
        if s.images_enabled:
            can.append(
                "- create an image with generate_image, or edit/combine conversation images by passing "
                "their identifiers (img1, img2…) as references: a single generation per request unless "
                "several are explicitly asked for;")
        if s.images_enabled and not project:
            with_photo = self._faces_note() if self.store else ""
            if with_photo:
                can.append(f"- People with a photo: {with_photo}. An image or a meme of one of them: generate_image "
                           "with people=[their names], so their saved photo gives their face, a prompt describing "
                           "the scene, and for a meme the caption in top_text and bottom_text (drawn by code, so "
                           "never write it in the prompt). make_meme cannot show their face;")
            if getattr(req, "owner", False) and s.tool_enabled("remember_face"):
                can.append("- remember_face when the owner sends a photo of someone and says who it is (\"c'est "
                           "Karim\", \"voilà Lea\"), forget=true when asked to drop it; then confirm in a few words;")
        if "send_to_group" in offered_names:
            can.append("- send_to_group: here in private, an image or a meme the owner asks about people of a group "
                       "goes to that group, to keep the surprise: generate it, then call send_to_group, unless the "
                       "owner asks to see it here first. Also when the owner says to post something in a group. "
                       "Your reply here: a few words saying where it went;")
        repos = getattr(req, "deploy_repos", None) or []
        if "what_changed" in offered_names:
            can.append("- what_changed for what was put online on this group's projects (" + ", ".join(repos)
                       + ") over a period: call it for any question about what changed, was deployed or is new, and "
                       "answer only from what it returns, in plain words for the people who use the product;")
        if repos and offered_names & {"list_issues", "project_status", "create_issue", "comment_issue"}:
            default_note = (f" (primary default: {repos[0]})" if len(repos) > 1 and not getattr(req, "private", False)
                            else "")
            can.append(f"- GitHub repositories for this chat: {', '.join(repos)}{default_note}.")
        if "list_issues" in offered_names:
            can.append("- list_issues to list or search GitHub issues (open, closed or all);")
        if "project_status" in offered_names:
            can.append("- project_status for open pull requests, recent CI failures and top open issues;")
        if "create_issue" in offered_names:
            can.append("- create_issue to file a GitHub issue from the conversation or [TARGET] message (the tool "
                       "checks duplicates automatically and pauses for confirmation if a close issue exists or the "
                       "repository is ambiguous; always include visible details/errors from any image in `body`);")
        if "comment_issue" in offered_names:
            can.append("- comment_issue to add details or context to an existing GitHub issue;")
        if s.transcription_enabled:
            can.append("- voice notes are already transcribed (🎤 lines): if asked what a voice note says, quote it;")
        else:
            can.append(
                "- voice notes are not transcribed here: if asked what a voice note says, say "
                "transcription is off and the content can be retyped as text;")
        if req.context_start is not None:
            can.append(
                "- the context was cleared in this conversation: you see nothing said before, and "
                "get_history cannot reach back past it either. If asked to summarize an earlier period, "
                "simply say so instead of inventing.")
        if not s.images_enabled:
            can.append(
                "- image creation and editing are off: if asked for one, simply say so, "
                "without inventing an image;")
        if s.tool_enabled("search_messages"):
            can.append("- search_messages to find what someone said earlier by keywords, or what one member wrote "
                       "(author) (get_history only reads the latest messages);")
        if s.tool_enabled("member_stats"):
            can.append("- member_stats to count what each member writes (their messages, words, expressions, laughs);")
        if "rank_members" in offered_names:
            can.append("- rank_members for \"who is the most X\" in the group, by what their messages mean;")
        if s.tool_enabled("remember_who"):
            can.append("- remember_who when a message says who somebody is (\"X c'est Y\", a first name, a nickname), "
                       "so you know it next time;")
        if s.tool_enabled("remind"):
            can.append("- remind to post a message in this chat later (\"remind us at 8pm\", \"in 20 minutes\"), "
                       "list_reminders to see or cancel them; work the time out from the date and time you are given;")
        if s.web_tools:
            lookups = [text for name, text in WEB_TOOL_HINTS if s.tool_enabled(name)]
            if lookups:
                can.append("- look things up: " + ", ".join(lookups) +
                           ". If a tool fails, say you could not look it up;")
        if "send_gif" in offered_names:
            can.append("- send_gif to react with an animated GIF when it says it better than words (rarely, "
                       "never for a serious subject, never instead of what was asked; a single one per reply);")
        if "make_meme" in offered_names:
            can.append("- make_meme to answer with a meme: a classic template, the subject of the request copied "
                       "from the request itself (never a name, an object or a joke picked up earlier), and the "
                       "captions about that subject in the language of the request; one per reply, when someone "
                       "asks for one or the joke lands better as a meme; never instead of a ranking, a list or an "
                       "answer that was asked for;")
        can.append(("- get_spend for the cost. " if s.tool_enabled("get_spend") else "- ") +
                   "Your model, only the owner changes it: if asked to change it, say it is not your call.")
        rules = Agent._tool_rules(s, offered_names)
        personality = (getattr(s, "project_personality", "") or prompts.PROJECT_PERSONALITY) if project else (
            s.personality or prompts.PERSONALITY)
        closing_rules = prompts.PROJECT_RULES.strip() if project else prompts.COMMON_RULES.strip()
        intro = (
            f"You are {s.bot_name}, an engineering assistant{where} on Signal. People address you by calling your name, "
            "by mentioning you, by replying to one of your messages or in private. Follow the request accurately.\n"
            if project else
            f"You are {s.bot_name}, a participant{where} on Signal. People address you by calling your name, "
            "by mentioning you, by replying to one of your messages or in private. You understand the request in "
            "natural language and you do exactly what is asked, without asking for confirmation when it is clear.\n"
        )
        return (
            intro
            + "\n" + personality.strip() + "\n\n"
            "What you can do:\n"
            + "\n".join(can) + "\n\n"
            + (("Tool rules, always followed:\n" + "\n".join(rules) + "\n\n") if rules else "")
            + 'If a message is marked [TARGET], that is what this is about ("summarize this", "roast him", "redo this '
            'image"). When spoken to directly, even just to greet or hail you '
            f'("yo {s.bot_name}", "hi {s.bot_name}", "{s.bot_name}?"), you answer. Reply exactly '
            + SILENCE + " only if people talk about you in the third person without addressing you "
            f'("{s.bot_name} crashed yesterday").\n'
            + ("When you generate an image, your final text is a short caption, or nothing.\n" if s.images_enabled else "")
            + closing_rules
            + personas
            + self._who_is_who(req)
            + f"\n\nNow: {now.strftime('%A %d/%m/%Y %H:%M')} ({s.timezone})."
            + (f" Remaining image allowance for this person: {req.images_remaining}." if s.images_enabled else "")
        )

    @staticmethod
    def _tool_rules(s, offered_names: set[str] | None = None) -> list[str]:
        """Imperatives for the cases a small model answers from memory instead of calling the tool (measured on
        Qwen3.5 4B: 11 of 18 tool scenes triggered without these, 15 with). Only for tools that are switched on."""
        on = (lambda n: n in offered_names) if offered_names is not None else s.tool_enabled
        rules = []
        if s.web_tools and on("web_search"):
            rules.append("- A question about anything current or that you cannot know for certain (a ranking, a score, a "
                         "price, news, the latest version of something): call web_search FIRST, then answer from what it "
                         "returned. Never answer such a question from memory.")
        if s.web_tools and on("calculate"):
            rules.append("- Any arithmetic, even simple (splitting a bill, a discount): call calculate.")
        recall = "call get_history" + ("; to find a past message by topic: call search_messages"
                                       if on("search_messages") else "")
        rules.append(f"- A request to recap, summarize or recall what was said: {recall}.")
        if on("member_stats"):
            rules.append("- Who talks most, someone's most used words or expressions, how many messages: call "
                         "member_stats and answer only with words and numbers it returned. Never count or guess "
                         "yourself, never claim you reread or checked anything a tool did not return.")
        if s.embed_model and on("rank_members"):
            rules.append("- Who is the most X, who would most likely do X (a trait, a habit, a vibe, not a count): call "
                         "rank_members with X, then decide from what the quoted messages MEAN, with one or two of them "
                         "as proof. Mocking or joking about X is not being X. Never pick someone because they write "
                         "the most or say a word most often, and never use member_stats for it.")
        if s.web_tools and on("read_page"):
            rules.append("- A link in the conversation to read or summarize: call read_page.")
        if on("list_issues") or on("create_issue") or on("project_status"):
            rules.append("- Never invent GitHub issue numbers, URLs, PR statuses or workflow outcomes: always call "
                         "list_issues, project_status, create_issue or comment_issue first and quote only what the tool returned.")
        return rules

    def _canonical_names(self, chat_id: str) -> dict[str, str]:
        """Latest display name of each member of the chat, by author_id: keeps a member's name
        consistent across old and new messages even after they rename themselves on Signal."""
        return {a: names[0] for a, names in self._member_names(chat_id).items() if names}

    def _reply_ref(self, m: StoredMessage, *, prev_ts: int | None = None,
                   canonical: dict[str, str] | None = None, show_snippet: bool = True,
                   floor: int | None = None) -> str | None:
        """Whose message `m` replies to, with a short quote snippet when replying to a non-adjacent
        message so interleaved group threads stay unambiguous. Respects `/clear` (`floor`)."""
        t = self.store.get(m.chat_id, m.reply_to_ts) if (self.store and m.reply_to_ts) else None
        if t is None or (floor is not None and t.ts < floor):
            return None
        who = f"{self.settings.bot_name} (you)" if self._own(t) else (
            canonical.get(t.author_id, t.author_name) if canonical else t.author_name)
        if show_snippet and prev_ts is not None and t.ts != prev_ts:
            snippet = " ".join((t.text or "").split())
            if snippet:
                short = snippet[:57] + "…" if len(snippet) > 60 else snippet
                return f'{who}: "{short}"'
        return who

    def _line(self, m: StoredMessage, images: dict[str, dict], with_time: bool = True, *,
              prev_ts: int | None = None, canonical: dict[str, str] | None = None,
              show_reply_snippet: bool = True, floor: int | None = None) -> str:
        author = None if self._own(m) else (canonical.get(m.author_id, m.author_name) if canonical else m.author_name)
        resolver = lambda msg: self._reply_ref(msg, prev_ts=prev_ts, canonical=canonical,
                                               show_snippet=show_reply_snippet, floor=floor)
        line = format_message(m, self.tz, resolver, with_time=with_time, author_name=author)
        ids = []
        for img in m.images():
            if Path(img["path"]).exists():
                key = f"img{len(images) + 1}"
                images[key] = img
                ids.append(key)
        return line + (f" (image : {', '.join(ids)})" if ids else "")

    def _history_line(self, m: StoredMessage, images: dict[str, dict], *,
                      prev_ts: int | None = None, canonical: dict[str, str] | None = None,
                      floor: int | None = None) -> str:
        """A line of get_history or search_messages. The bot's own replies come cut to their first words: read
        back whole, an old bad one (its reasoning posted as the answer) was copied again (2026-11-07)."""
        if self._own(m):
            words = m.text.split()
            m = replace(m, author_name=f"{self.settings.bot_name} (you)",
                        text=" ".join(words[:HISTORY_OWN_WORDS]) + ("…" if len(words) > HISTORY_OWN_WORDS else ""))
        return self._line(m, images, prev_ts=prev_ts, canonical=canonical, floor=floor)

    def _reply_name(self, m: StoredMessage) -> str | None:
        """Whose message `m` replies to. The bot's own is "Mop (you)", as its lines are: shown as "replying to
        Mop", the bot read itself as somebody else and answered "ta mère" with "sa mère" (2026-11-24)."""
        return self._reply_ref(m, show_snippet=False)

    def _own(self, m: StoredMessage) -> bool:
        """A message the bot sent: text (KIND_BOT) or a meme, GIF or image (KIND_IMAGE, told by the author)."""
        return m.is_bot or m.author_id == self.settings.phone_number

    def _window(self, req: AgentRequest, thread: list[StoredMessage], quoted: StoredMessage | None,
                floor: int | None) -> list[StoredMessage]:
        """The messages since the last long pause: the newest WINDOW_LINES of the people's, with the bot's own
        replies among them (shown shortened by _build_messages). Whole, they were 74 % of the words shown and
        the model copied their length and running jokes; left out, it saw questions put to it unanswered and
        answered them again (the BTC price, three times, 2026-11-07)."""
        skip = {m.ts for m in thread} | ({quoted.ts} if quoted else set())
        msgs = [m for m in req.window if m.ts not in skip and (floor is None or m.ts >= floor)]
        kept: list[StoredMessage] = []
        people = 0
        limit = min(WINDOW_LINES, getattr(self.settings, "context_messages", WINDOW_LINES) or WINDOW_LINES)
        after = thread[-1].ts if thread else None
        for m in reversed(msgs):
            if after is not None and after - m.ts > GAP_MS:
                break
            kept.append(m)
            after = m.ts
            if not self._own(m):
                people += 1
                if people >= limit:
                    break
        while kept and self._own(kept[-1]):   # the window opens with a person
            kept.pop()
        return kept[::-1]

    def _member_names(self, chat_id: str) -> dict[str, list[str]]:
        """The chat's people (not the bot) and every display name each one had."""
        return {a: n for a, n in (self.store.names_by_author(chat_id) if self.store else {}).items()
                if a != self.settings.phone_number and n[0] != self.settings.bot_name}

    def _authors(self, chat_id: str, name: str) -> set[str]:
        """The members a name designates: one of their display names, or a name on their line of the who-is-who
        note ("Nino" for OZ), accents and capitals ignored; failing an exact name, the ones whose name starts
        with it ("Ben" for "Ben Roc")."""
        want = stats._fold(" ".join(name.split()))
        aliases = {a: {stats._fold(n) for n in names} for a, names in self._member_aliases(chat_id).items()}
        exact = {a for a, known in aliases.items() if want in known}
        if exact or not want:
            return exact
        return {a for a, known in aliases.items() if any(k.startswith(want + " ") or k.startswith(want) and
                                                         len(want) >= 3 for k in known)}

    def _member_aliases(self, chat_id: str) -> dict[str, set[str]]:
        """Every name of each member: their display names and their line of the who-is-who note."""
        out = {a: set(names) for a, names in self._member_names(chat_id).items()}
        for line in (self.settings.people or "").splitlines():
            parts = {re.sub(r"\s*\(.*\)\s*$", "", p).strip() for p in line.split("=") if p.strip()}
            folded = {stats._fold(p) for p in parts}
            for names in out.values():
                if folded & {stats._fold(n) for n in names}:
                    names |= parts
        return out

    def _reply_fault(self, text: str, req: AgentRequest, asked: StoredMessage, *, has_images: bool = False) -> str | None:
        """What a final reply gets wrong that code can tell (tickets #19, #20, #22, plus backing down,
        talking about the author in the third person, and faking [generated image] in text); None if nothing."""
        if not has_images and _FAKE_MEDIA.search(text):
            if self.settings.images_enabled and _IMAGE_ASK.search(stats._fold(asked.text)):
                return ("you wrote [generated image] or [gif] as plain text without actually generating anything: "
                        "call generate_image now, never fake an image in text")
            return ("never write [generated image] or [gif] as plain text: either answer normally in plain text "
                    "or call generate_image if an image was asked for")
        if not is_project_req(req) and checks.backed_down(text, asked.text):
            return ("someone talked trash to you and you apologized or backed down: never apologize or submit to "
                    "an insult, clap back sharp, punchy and personal")
        want, got = checks.language(asked.text), checks.language(text)
        if want and got and want != got:
            return (f"the message you answer is in {'English' if want == 'en' else 'French'} and you answered in "
                    f"{'English' if got == 'en' else 'French'}: answer in the language of the message")
        aliases = self._member_aliases(req.chat_id)
        canonical = self._canonical_names(req.chat_id)
        author = canonical.get(asked.author_id, asked.author_name)
        mine = aliases.get(asked.author_id, set()) | {asked.author_name, author}
        others = {next(iter(sorted(n))): n for a, n in aliases.items() if a != asked.author_id and n}
        asked_text = "\n".join(m.text for m in (*req.thread, *([req.quoted] if req.quoted else [])) if not self._own(m))
        wrong = checks.wrong_addressee(text, mine, others, asked_text)
        if wrong:
            return (f"you spoke to {wrong} as \"tu\", but {author} wrote this message, not {wrong}: "
                    f"talk to {author}")
        author_asked = "\n".join(m.text for m in req.thread if not self._own(m))
        third = checks.self_as_third_person(text, mine, author_asked)
        if third:
            return (f"you referred to {third} in the third person as if they were someone else, but {third} IS "
                    f"{author}, the person writing to you right now: speak to them directly as \"tu\"")
        # a reply to the bot goes on with its subject, a summary or a profile retells what was said: their words
        # are the request's
        if is_project_req(req) or len(req.thread) > 1 or _LONG_ASK.search(asked.text) or _REWORK.search(asked.text) \
                or checks.limit_request(asked.text)[0] is not None:
            return None
        own = [m.text for m in self.store.recent(req.chat_id, 80, before_ts=asked.ts) if self._own(m) and m.text][-10:]
        every_name = {n for names in aliases.values() for n in names} | {self.settings.bot_name}
        reused = checks.recycled(text, own, asked_text, every_name)
        if reused:
            return ("you reused your own earlier jokes (" + ", ".join(f'"{p}"' for p in reused[:3]) + ") that have "
                    "nothing to do with this request: answer only what is asked, with new words")
        return None

    def _everyone(self) -> dict[str, list[str]]:
        """Every person the bot saw write, in any chat, with their display names (latest first) and their line of
        the who-is-who note: in private, the owner talks about the people of his groups."""
        out = {a: list(n) for a, n in self.store.names_by_author_everywhere().items()
               if a != self.settings.phone_number and n and n[0] != self.settings.bot_name}
        for line in (self.settings.people or "").splitlines():
            parts = [re.sub(r"\s*\(.*\)\s*$", "", p).strip() for p in line.split("=") if p.strip()]
            folded = {stats._fold(p) for p in parts}
            for names in out.values():
                if folded & {stats._fold(n) for n in names}:
                    names.extend(p for p in parts if p not in names)
        return out

    def _resolve(self, name: str) -> tuple[str | None, str, list[str]]:
        """(key, name, other candidates) of the person a name designates: a member's author id when exactly one
        person has that name (or a name starting with it), else "name:<name>" for someone the bot never saw write.
        Several people match: key None and their names. "Sam Gel (Simo)" is tried whole, then each part."""
        raw = " ".join(str(name).split())
        tries = [raw, re.sub(r"\s*\(.*?\)\s*", " ", raw).strip(), *re.findall(r"\(([^)]*)\)", raw)]
        everyone = self._everyone()
        known = {a: {stats._fold(n) for n in names} for a, names in everyone.items()}
        saved = self.store.faces()
        for attempt in dict.fromkeys(t for t in tries if t):
            want = stats._fold(attempt)
            exact = [a for a, k in known.items() if want in k]
            if len(exact) == 1:
                return exact[0], everyone[exact[0]][0], []
            if exact:
                return None, attempt, [everyone[a][0] for a in exact]
            # someone saved by name only, or a character and its other names, before a member whose name
            # starts with it ("Jul" the character, not Julien)
            for key, row in saved.items():
                if want in {stats._fold(n) for n in _face_names(row)}:
                    return key, row["name"], []
            starts = [a for a, k in known.items() if len(want) >= 3 and any(n.startswith(want) for n in k)]
            if len(starts) == 1:
                return starts[0], everyone[starts[0]][0], []
            if starts:
                return None, attempt, [everyone[a][0] for a in starts]
        return "name:" + stats._fold(tries[1] or raw), tries[1] or raw, []

    def _person(self, name: str) -> tuple[str, str]:
        key, display, _ = self._resolve(name)
        return key or "name:" + stats._fold(display), display

    def _face_row(self, key: str, display: str):
        """The saved photo of a person: under their key, or under one of their names (saved before they wrote)."""
        saved = self.store.faces()
        if key in saved:
            return saved[key]
        names = {stats._fold(n) for n in self._everyone().get(key, [])} | {stats._fold(display)}
        return next((r for r in saved.values() if {stats._fold(n) for n in _face_names(r)} & names), None)

    def _named_with_photo(self, text: str) -> list[str]:
        """The people with a saved photo that a text names (a display name, a nickname of the who-is-who note)."""
        everyone = self._everyone()
        out = []
        for key, row in self.store.faces().items():
            names = everyone.get(key, []) + _face_names(row)
            said = next((n for n in names if n.strip() and _names_in(n, text)), None)
            if said:
                out.append(said)
        return out

    def _group(self, req: AgentRequest, name: str, people: list[str]) -> tuple[str, str] | str:
        """(chat id, group name) for send_to_group, or what to tell the model. Empty name: the only group, or the
        only group where the people of the image write."""
        groups = req.groups
        if not groups:
            return "The bot is in no group it can post in."
        if name:
            want = stats._fold(name).removeprefix("groupe ").removeprefix("group ").strip()
            for match in ([g for g in groups if stats._fold(g) == want],
                          [g for g in groups if want and want in stats._fold(g)]):
                if len(match) == 1:
                    return groups[match[0]], match[0]
            return f"No group called {name}. Groups: {', '.join(groups)}. Call again with one of them."
        if len(groups) == 1:
            name = next(iter(groups))
            return groups[name], name
        chats: set[str] | None = None
        for person in people:
            key, _ = self._person(person)
            where = self.store.chats_of(key) & set(groups.values())
            if not where:   # a character, or someone who never wrote in a group: says nothing of the group
                continue
            chats = where if chats is None else chats & where
        if chats and len(chats) == 1:
            chat = next(iter(chats))
            return chat, next(g for g, c in groups.items() if c == chat)
        return "Which group? Ask the owner: " + ", ".join(groups) + "."

    def _asked_which_group(self, req: AgentRequest) -> bool:
        """The bot's last message here asked which group to post an image in."""
        question = message(self.settings, "msg_which_group", groups="").strip().split("?")[0]
        last = next((m for m in reversed((*req.window, *req.thread[:-1])) if self._own(m)), None)
        return bool(last and question and question in last.text)

    def _last_own_image(self, req: AgentRequest) -> tuple[bytes, str] | None:
        """The last image the bot posted in this chat (a meme shown first, then "envoie-le")."""
        for m in reversed((*req.window, *req.thread)):
            if self._own(m):
                for img in m.images():
                    if Path(img["path"]).exists():
                        return Path(img["path"]).read_bytes(), img["content_type"]
        return None

    def _route_to_group(self, req: AgentRequest, result: AgentResult, asked: StoredMessage | None) -> None:
        """An image of people with a photo, asked by the owner in private, goes to their group whether or not the
        model called send_to_group: the local model never did, 0 times in 8 (2026-12-04). Not when the owner asks
        to see it first; no group found: it stays here and the owner is asked which one."""
        text = asked.text if asked else ""
        if (not result.send_to and not result.images and req.owner and req.private and req.groups
                and self._asked_which_group(req)):
            named = [g for g in req.groups if stats._fold(g) and stats._fold(g) in stats._fold(text)]
            shown = self._last_own_image(req) if len(named) == 1 else None
            if shown is not None:   # the answer to "which group?": the image shown goes there, whatever the model did
                result.images.append(shown)
                result.send_to, result.send_to_name = req.groups[named[0]], named[0]
                result.text = ""
                logger.info("image shown before routed to the group %s", named[0])
            return
        if result.send_to or not (req.owner and req.private and req.groups and result.images and result.people):
            return
        if _SHOW_FIRST.search(stats._fold(text)):
            return
        folded = stats._fold(text)
        named = [g for g in req.groups if stats._fold(g) and stats._fold(g) in folded]
        target = self._group(req, named[0] if len(named) == 1 else "", result.people)
        if isinstance(target, str):
            result.text = (result.text + "\n" if result.text else "") + message(
                self.settings, "msg_which_group", groups=", ".join(req.groups))
            return
        result.send_to, result.send_to_name = target
        logger.info("image of %s routed to the group %s", ", ".join(result.people), result.send_to_name)

    def _faces_note(self) -> str:
        rows = self.store.faces().values() if self.store else []
        return ", ".join(r["name"] + (f" (also called {', '.join(_face_names(r)[1:])})" if _face_names(r)[1:] else "")
                         for r in rows)

    def _member_list(self, chat_id: str) -> str:
        return ", ".join(n[0] for n in self._member_names(chat_id).values()) or "none known"

    def _remember_who(self, raw, about=None, chat_id: str | None = None) -> str:
        """Add "a = b = c (about)" to the who-is-who note, saved like a change from the admin page. A name already
        in a line merges into it. Only for the chat's members: other names in a chat are clichés and jokes
        ("Gérard 54 ans"), not people to remember (owner, 2026-11-24)."""
        names = [" ".join(str(n).replace("=", " ").split()) for n in
                 (raw if isinstance(raw, list) else str(raw or "").split("="))]
        names = list(dict.fromkeys(n for n in names if n))
        about = " ".join(str(about or "").replace("=", " ").replace("(", " ").replace(")", " ").split())[:120]
        if not names or (len(names) < 2 and not about):
            return "Give at least two names of the same person, or what they are."
        lines = [l.strip() for l in (self.settings.people or "").splitlines() if l.strip()]
        if chat_id is not None:
            members = {n.lower() for names_ in self._member_names(chat_id).values() for n in names_}
            noted = {re.sub(r"\s*\(.*\)\s*$", "", p).strip().lower() for l in lines for p in l.split("=")}
            if not {n.lower() for n in names} & (members | noted):
                return ("Not saved: only the members of this chat are remembered, and none of these names is one. "
                        "Do not mention it in your reply.")
        for i, line in enumerate(lines):
            known = [re.sub(r"\s*\(.*\)\s*$", "", p).strip() for p in line.split("=") if p.strip()]
            notes = re.findall(r"\(([^)]*)\)", line)
            if not {n.lower() for n in names} & {k.lower() for k in known}:
                continue
            added = [n for n in names if n.lower() not in {k.lower() for k in known}]
            if not added:  # what a known person "is" was the model's own gloss ("member of the group"), not news
                return f"Already known, nothing saved (do not mention it in your reply): {line}"
            lines[i] = " = ".join(known + added) + "".join(f" ({x})" for x in notes)
            break
        else:
            lines.append(" = ".join(names) + (f" ({about})" if about else ""))
        people = "\n".join(lines)
        if len(people) > 6000:
            return "The who-is-who note is full: the owner can tidy it on the admin page."
        overrides = runtime_config.load(self.store)
        overrides["people"] = people
        runtime_config.save(self.store, overrides)
        if hasattr(self.settings, "update"):
            self.settings.update(people=people)
        else:
            self.settings = replace(self.settings, people=people)
        logger.info("who is who: %s", " = ".join(names))
        return "Saved. Who is who now: " + next(l for l in lines if names[0].lower() in l.lower())

    def _who_is_who(self, req: AgentRequest) -> str:
        """The members of the chat with every name each one goes by (current display name, earlier display
        names, and matching aliases from the who-is-who note) merged into one line per person so the model
        never splits one person into two."""
        owner_private = getattr(req, "owner", False) and getattr(req, "private", False)
        people = (self._everyone() if owner_private else self._member_names(req.chat_id)) \
            if self.store else {}
        note_lines = [l.strip() for l in (self.settings.people or "").splitlines() if l.strip()]
        matched_lines: set[int] = set()
        members = []
        for names in people.values():
            current, earlier = names[0], names[1:]
            folded = {stats._fold(n) for n in names}
            extra: list[str] = []
            for idx, line in enumerate(note_lines):
                parts = [re.sub(r"\s*\(.*\)\s*$", "", p).strip() for p in line.split("=") if p.strip()]
                if folded & {stats._fold(p) for p in parts}:
                    matched_lines.add(idx)
                    for p in parts:
                        fp = stats._fold(p)
                        if fp not in folded and fp not in {stats._fold(x) for x in extra}:
                            extra.append(p)
            details = []
            if earlier:
                details.append(f"earlier display names: {', '.join(earlier)}")
            if extra:
                details.append(f"also called: {', '.join(extra)}")
            members.append(f"- {current}" + (f" ({'; '.join(details)})" if details else ""))
        unmatched = [] if is_project_req(req) else [l for i, l in enumerate(note_lines) if i not in matched_lines]
        if not members and not unmatched:
            return ""
        out = "\n\nWho is who. People call each other by display names, first names and nicknames: each line below " \
              "is ONE person, and every name on that line is the SAME person. Never split one person into two and " \
              "never take two members for one because their names look alike. Any other name is not someone of the " \
              "group: a famous person by that name, or the cliché, example or joke character the name evokes. Answer " \
              "about that, as if it were obvious: never ask who it is, never say you do not know them, never point " \
              "out they are not a member. When a message tells another name of a member (\"Nino c'est OZ\"), call " \
              "remember_who. A name in a request that is on none of these lists is someone you do not know: never " \
              "take them for the person writing to you or for anyone listed."
        if members:
            out += ("\nPeople of the owner's groups (the owner is writing to you in private):\n" if owner_private
                    else "\nMembers here (one person per line):\n") + "\n".join(members)
        if unmatched:
            out += "\nOther names:\n" + "\n".join(unmatched)
        return out

    def _speaker_note(self, author: str, aliases: set[str] | None = None) -> str:
        """Who "tu" and "je" are in the message being answered. Without it the local model took "ta mère" said to
        it for somebody else's mother ("sa mère c'est la vraie stoïcienne") and talked to the author about them
        ("le GPU d'Arthurge", to Arthurge) (2026-11-24)."""
        me = self.settings.bot_name
        other = sorted(n for n in (aliases or set()) if stats._fold(n) != stats._fold(author))
        aka = f" (same person as: {', '.join(other)})" if other else ""
        return (f"(Written by {author}{aka}. Where {author} speaks to you, the second person (tu, toi, ta, ton, tes; you, "
                f"your; darija nta, nti, dyalek, the -k ending as in mok, bok, jdek) means you, {me}, and the first "
                f"person (je, moi, ma, mon; I, my; darija ana, dyali, the -i ending) means {author}. Your reply speaks "
                f"of yourself in the first person (\"ma mère\", never \"sa mère\" for yours) and to {author} as \"tu\" or \"you\", "
                f"the others by their name. Never talk about {author} or their other names in the third person as if "
                "they were someone else. A quote or a translation keeps the words of the original. Asked to talk "
                "like someone or in their style, you write a message as that person would write it, with their words "
                "and habits from the conversation: no comment on the request, nothing about yourself.)")

    def _own_line(self, m: StoredMessage, limit: int = OWN_WORDS) -> str:
        """One of the bot's earlier replies, enough to see what it answered, too short to copy."""
        words = self._assistant_turn_text(m).split()
        text = " ".join(words[:limit]) + ("…" if len(words) > limit else "")
        return f"{self.settings.bot_name} (you): {text}"

    @staticmethod
    def _assistant_turn_text(m: StoredMessage) -> str:
        """The bot's own turn inside a multi-turn thread: strip the storage prefix "[generated image]" / "[gif]"
        so the model does not mimic it as plain text instead of calling generate_image."""
        text = m.text or ""
        for prefix, label in (("[generated image]", "(sent an image)"), ("[gif]", "(sent a gif)")):
            if text.startswith(prefix):
                rest = text[len(prefix):].strip()
                return f"{label} {rest}".strip()
        return text

    def _build_messages(self, req: AgentRequest, images: dict[str, dict], budget: int | None = None) -> list[dict]:
        system = self._system(req)
        canonical = self._canonical_names(req.chat_id) if self.store else {}
        member_aliases = self._member_aliases(req.chat_id) if self.store else {}
        # After a /clear, nothing said before it may reach the model: drop it here too,
        # so a caller that hands over an older thread cannot undo the command.
        floor = req.context_start
        thread = [m for m in req.thread if floor is None or m.ts >= floor] or req.thread[-1:]
        thread = thread[-THREAD_TURNS:]
        while len(thread) > 1 and self._own(thread[0]):   # the exchange opens with a person, never with the bot
            thread = thread[1:]
        quoted = req.quoted if floor is None or (req.quoted and req.quoted.ts >= floor) else None
        window = self._window(req, thread, quoted, floor)
        if window:
            own_indices = [idx for idx, m in enumerate(window) if self._own(m)]
            recent_own = set(own_indices[-RECENT_OWN_COUNT:])
            lines, prev, prev_ts = [], None, -1
            for idx, m in enumerate(window):
                if prev is not None and m.ts - prev >= SHOWN_GAP_MS:
                    lines.append(f"({_pause(m.ts - prev)} later)")
                if self._own(m):
                    lines.append(self._own_line(m, limit=RECENT_OWN_WORDS if idx in recent_own else OWN_WORDS))
                else:
                    lines.append(self._line(m, images, with_time=False, prev_ts=prev_ts, canonical=canonical, floor=floor))
                prev = prev_ts = m.ts
            system += (f"\n\n[CONVERSATION - what people said lately, from {fmt_time(window[0].ts, self.tz)}; "
                       "your older replies are shortened: they are answered, do not answer them again]\n"
                       + "\n".join(lines))
        messages: list[dict] = [{"role": "system", "content": system}]

        quoted_in_thread = quoted is not None and any(m.ts == quoted.ts for m in thread)
        for i, m in enumerate(thread):
            if self._own(m):
                messages.append({"role": "assistant", "content": self._assistant_turn_text(m)})
                continue
            is_last = i == len(thread) - 1
            prev_ts = thread[i - 1].ts if i > 0 else (window[-1].ts if window else None)
            has_target = is_last and quoted is not None and not quoted_in_thread
            text = self._line(m, images, with_time=False, prev_ts=prev_ts, canonical=canonical,
                              show_reply_snippet=not has_target, floor=floor)
            if has_target:
                text = "[TARGET]\n" + self._line(quoted, images, with_time=False, canonical=canonical,
                                                 show_reply_snippet=False, floor=floor) + "\n\n" + text
            if is_last:
                author = canonical.get(m.author_id, m.author_name)
                text += "\n\n" + self._speaker_note(author, member_aliases.get(m.author_id))
            if is_last and budget:
                text += f"\n\n(Your reply: at most {budget} words.)"
            content: list[dict] = [{"type": "text", "text": text}]
            for img in (m.images() + (quoted.images() if is_last and quoted and not quoted_in_thread else []))[-3:]:
                if Path(img["path"]).exists():  # read and converted by _load_images, off the event loop
                    content.append({"type": PENDING_IMAGE, "path": img["path"], "content_type": img["content_type"]})
            messages.append({"role": "user", "content": content})
        return messages

    async def _load_images(self, messages: list[dict], chat_model: str = "") -> None:
        """Turn the image placeholders left by _build_messages into image parts: the latest MAX_IMAGES
        only, each converted off the event loop. One that cannot be read is replaced by a note instead of
        failing the whole request. Skipped cleanly when the active chat model declares text-only input."""
        slots = [(content, part) for m in messages if isinstance(m.get("content"), list)
                 for content in [m["content"]] for part in content if part.get("type") == PENDING_IMAGE]
        if not slots:
            return
        if chat_model and hasattr(self.llm, "model_supports_vision") and not await self.llm.model_supports_vision(chat_model):
            for content, part in slots:
                content[content.index(part)] = {"type": "text", "text": "[image attached, not visible to this model]"}
            return
        keep = {id(part) for _, part in slots[-MAX_IMAGES:]}
        for content, part in slots:
            loaded = None
            if id(part) in keep:
                try:
                    loaded = await load_image(Path(part["path"]).read_bytes(), part["content_type"])
                except OSError:
                    loaded = None
            if loaded is None and id(part) in keep:
                replacement = {"type": "text", "text": "[unreadable image]"}
            elif loaded is None:
                replacement = {"type": "text", "text": "[older image not shown]"}
            else:
                replacement = {"type": "image_url", "image_url": {"url": data_url(*loaded)}}
            content[content.index(part)] = replacement

    async def _chat(self, *, messages: list[dict], **kw):
        """`llm.chat`, once more without the images when the server refuses one (HTTP 400 "the image could not
        be read", Strata 2026-11-30): the reply goes out without them instead of failing, and the images are
        dropped from `messages` so the next rounds do not hit the same refusal."""
        try:
            return await self.llm.chat(messages=messages, **kw)
        except OpenRouterError as e:
            if str(e.status) != "400" or "image" not in str(e).lower() or not drop_images(messages):
                raise
            logger.warning("the model refused an image, answering without: %s", e)
            return await self.llm.chat(messages=messages, **kw)

    # ── tools ───────────────────────────────────────────────────────────────

    async def _run_tool(self, name: str, args: dict, req: AgentRequest, images: dict[str, dict],
                        result: AgentResult, tools_used: set[str] | None = None) -> str:
        if name != "get_history" and not self.settings.tool_enabled(name):
            return "This tool is switched off."
        if name == "get_history":
            count = max(1, min(int(args.get("count") or 100), MAX_TOOL_HISTORY))
            after = None
            if args.get("since_hours"):
                after = int((time.time() - float(args["since_hours"]) * 3600) * 1000)
            # a /clear forbids reaching past it, whatever the model asks for
            if req.context_start is not None:
                after = max(after or 0, req.context_start)
            before = req.thread[-1].ts
            msgs = self.store.recent(req.chat_id, count, before_ts=before, after_ts=after)
            if not msgs:
                if req.context_start is not None:
                    return ("Nothing since /clear: the context was cleared, I cannot see what was said before. "
                            "Tell me what I need to know, or ask me to summarize from now on.")
                return "No messages in this period."
            canonical = self._canonical_names(req.chat_id) if self.store else {}
            out_lines, prev_ts = [], -1
            for m in msgs:
                out_lines.append(self._history_line(m, images, prev_ts=prev_ts, canonical=canonical, floor=req.context_start))
                prev_ts = m.ts
            return "\n".join(out_lines)

        if name == "generate_image":
            if not self.settings.images_enabled:
                return IMAGE_UNAVAILABLE
            if result.images and len(result.images) >= max(1, req.images_remaining):
                return "Refused: image limit reached for this person."
            if req.images_remaining <= 0:
                return "Refused: image limit reached for this person."
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                return "A prompt is required."
            refs: list[tuple[bytes, str]] = []
            unknown = []
            for key in args.get("reference_images") or []:
                img = images.get(str(key))
                loaded = (await load_image(Path(img["path"]).read_bytes(), img["content_type"])
                          if img and Path(img["path"]).exists() else None)
                if loaded is not None:
                    refs.append(loaded)
                else:
                    unknown.append(str(key))
            if unknown:
                return f"Unknown images: {', '.join(unknown)}. Valid identifiers: {', '.join(images) or 'none'}."
            if result.images and not _SEVERAL.search(stats._fold(req.thread[-1].text if req.thread else "")):
                # the local model generated twice for one meme, 2 runs in 6 (2026-12-04): paid twice, posted twice
                return "Refused: the image is already made for this request. Reply now with a short caption."
            if result.ask_who:
                return (f"Refused: ask the owner who {result.ask_who} is first, in one short question, and generate "
                        "nothing in this reply.")
            wanted = [] if is_project_req(req) else (args.get("people") or [])
            if isinstance(wanted, str):
                wanted = [wanted]
            asked_text = " ".join(m.text for m in req.thread if not self._own(m)) if req.thread else ""
            # everyone the request names who has a photo gets their face, even when the model leaves them out
            if not is_project_req(req):
                for named in self._named_with_photo(asked_text) if self.store and asked_text else []:
                    if not any(self._resolve(str(w))[0] == self._resolve(named)[0] for w in wanted):
                        wanted.append(named)
            # only the faces of people the request names: asked for "Boukantar", unknown, the local model put the
            # owner's face on him (2026-12-04)
            who: list[str] = []      # labels for the image model: the name the request uses, then the display name
            used: set[str] = set()
            pictured: list[str] = []
            missing, unknown, not_asked = [], [], []
            everyone = self._everyone()
            for name_ in wanted:
                key, display, several = self._resolve(str(name_))
                if key is None:
                    return f"{name_} can be {', '.join(several)}: ask the owner which one."
                row = self._face_row(key, display)
                names = list(dict.fromkeys([*everyone.get(key, []), *(_face_names(row) if row else []), display]))
                said = next((n for n in [str(name_), *names] if _names_in(n, asked_text)), None)
                if said is None and key == req.user_id and _FIRST_PERSON.search(stats._fold(asked_text)):
                    said = "the person asking"
                if said is None and asked_text:
                    not_asked.append(str(name_))
                    continue
                loaded = (await load_image(Path(row["path"]).read_bytes(), row["content_type"])
                          if row and Path(row["path"]).exists() else None)
                if loaded is None:
                    (unknown if key.startswith("name:") and row is None else missing).append(str(name_))
                elif key not in used:
                    used.add(key)
                    refs.insert(len(who), loaded)
                    who.append(said if stats._fold(said) == stats._fold(display) else f"{said} ({display})")
                    pictured.append(display)
            if unknown:
                result.ask_who = ", ".join(unknown)
                return (f"Nobody called {', '.join(unknown)} is known and no photo is saved: ask the owner who "
                        f"{'they are' if len(unknown) > 1 else 'it is'} in one short question, before generating. Never "
                        "give their role to someone else's face.")
            if not_asked:   # left out, not refused: a refusal sent the local model in circles (2026-12-04)
                logger.info("faces left out, not named in the request: %s", ", ".join(not_asked))
            if missing:
                return (f"No photo saved for {', '.join(missing)}. People with a photo: "
                        f"{self._faces_note() or 'none'}. Describe them in the prompt instead, without people=, or "
                        "say the owner can add their photo.")
            top = faces.clean_caption(args.get("top_text"))
            bottom = faces.clean_caption(args.get("bottom_text"))
            too_long = [t for t in (top, bottom) if len(t) > faces.CAPTION_CHARS]
            if too_long:
                return (f"Caption too long ({len(too_long[0])} characters, {faces.CAPTION_CHARS} max): shorten it and "
                        "call generate_image again.")
            if top or bottom:
                for text in (top, bottom):
                    if text:
                        prompt = re.sub(re.escape(text), " ", prompt, flags=re.I)
                prompt = " ".join(prompt.split()) + " No text, letters or caption in the image."
            if who:
                prompt = (" ".join(f"Reference image {i + 1} is the face of {n}." for i, n in enumerate(who))
                          + (" Each person keeps their own face, recognisable; never give one person's face to "
                             "another." if len(who) > 1 else " Keep that face recognisable.") + " " + prompt)
            ratio = str(args.get("aspect_ratio") or ("auto" if refs else "1:1"))
            if ratio not in ASPECT_RATIOS:
                ratio = "auto" if refs else "1:1"
            try:
                out = await self.llm.generate_image(model=self.settings.image_model, prompt=prompt,
                                                    aspect_ratio=ratio, references=refs[:8] or None)
            except OpenRouterError as e:
                return f"Generation failed: {e}"
            result.people.extend(n for n in pictured if n not in result.people)
            image = (await faces.add_caption(out.data, top, bottom)) if top or bottom else None
            result.images.append(image or await load_signal_image(out.data, out.media_type))
            result.image_costs.append((out.model, out.cost))
            if (top or bottom) and image is None:
                return "Image generated, but the caption could not be drawn on it. Put the caption in your reply."
            left = (f" ({', '.join(not_asked)} got no face: not named in the request.)" if not_asked else "")
            return "Image generated, it will be sent with your reply. Now reply with a short caption." + left

        if name == "remember_face":
            if not req.owner:
                return "Refused: only the owner saves photos of people."
            person = " ".join(str(args.get("person") or "").split())
            if not person:
                return "Say who is on the photo."
            key, display, several = self._resolve(person)
            if key is None:
                return f"{person} can be {', '.join(several)}: ask the owner which one."
            if args.get("forget"):
                row = self._face_row(key, display)
                path = self.store.delete_face(row["person"]) if row else None
                if path is None:
                    return f"No photo of {display} was saved."
                Path(path).unlink(missing_ok=True)
                return f"Photo of {display} deleted."
            ident = str(args.get("image") or "").strip()
            if not ident and len(images) == 1:
                ident = next(iter(images))
            img = images.get(ident)
            if not img or not Path(img["path"]).exists():
                return (f"Which photo? Identifiers: {', '.join(images)}." if images else
                        "No photo in this conversation: ask the owner to send it with the name.")
            old = self._face_row(key, display)
            if old is not None and old["person"] != key:  # saved by name before they wrote: now under their id
                Path(self.store.delete_face(old["person"]) or "").unlink(missing_ok=True)
            path = faces.save_face(self.settings.data_dir, key, Path(img["path"]).read_bytes(), img["content_type"])
            self.store.set_face(key, display, str(path), img["content_type"])
            logger.info("face saved for %s", display)
            return (f"Saved: {ident} is now the photo of {display}, used when generate_image gets people=[\"{display}\"]. "
                    "Confirm it in a few words.")

        if name == "send_to_group":
            if not (req.owner and req.private):
                return "Refused: only the owner, in private, posts in a group through you."
            if not result.images:
                shown = self._last_own_image(req)
                if shown is None:
                    return "Nothing to post: generate the image first (generate_image), then call send_to_group."
                result.images.append(shown)
            group = " ".join(str(args.get("group") or "").split())
            target = self._group(req, group, result.people)
            if isinstance(target, str):
                return target
            result.send_to, result.send_to_name = target
            result.group_text = str(args.get("message") or "").strip()[:500]
            return (f"It will be posted in the group \"{result.send_to_name}\" with this reply's image, not here. "
                    "Your reply is for the owner only: a few words saying it went there.")

        if name == "send_gif":
            if not self.settings.gifs_enabled:
                return "GIFs are off on this bot."
            if any(t == "image/gif" for _, t in result.images):
                return "Refused: one GIF per reply."
            gif, message = await webtools.find_gif(str(args.get("query") or ""), self.settings.klipy_api_key)
            if gif is not None:
                result.images.append((gif, "image/gif"))
            return message

        if name == "make_meme":
            if not self.settings.memes_enabled:
                return "Memes are off on this bot."
            if result.memes:
                return "Refused: one meme per reply."
            request_text = req.thread[-1].text if req and req.thread else ""
            if self.settings.images_enabled and self.store and not result.images:
                with_photo = self._named_with_photo(request_text)
                if with_photo:
                    return (f"Not with make_meme: {', '.join(with_photo)} has a saved photo, and a template cannot "
                            f"show their face. Call generate_image with people={json.dumps(with_photo, ensure_ascii=False)}, "
                            "a prompt describing the scene and the caption in top_text and bottom_text.")
            template = str(args.get("template") or "").strip()
            subject = str(args.get("subject") or "").strip() or request_text
            # the bot's own messages, text and images alike (an image is stored as KIND_IMAGE,
            # not KIND_BOT, so the author is what tells them apart)
            own_text = "\n".join(m.text for m in (*req.window, *req.thread[:-1])
                                 if m.text and (m.is_bot or m.author_id == self.settings.phone_number)) if req else ""
            # once only: a meme about a person draws on what was said about them, which the bot's
            # replies also mention; refused every time, it spent all its tool rounds (2026-11-06)
            if result.recycle_refusals:
                own_text = ""
            png, message = await webtools.make_meme(template, args.get("lines"), subject=subject,
                                                    request_text=request_text, own_text=own_text)
            if png is None and message.startswith("These words come from your own"):
                result.recycle_refusals += 1
            if png is not None:
                result.images.append((png, "image/png"))
                result.memes += 1
                result.meme_subject = subject
            return message

        if name == "search_messages":
            query = str(args.get("query") or "").strip()
            author = str(args.get("author") or "").strip()
            authors = self._authors(req.chat_id, author) if author else None
            if author and not authors:
                return f"No member of this chat is called {author}. Members: {self._member_list(req.chat_id)}."
            if not query and not authors:
                return "A query is required."
            limit = max(1, min(int(args.get("limit") or 15), 50))
            after = None
            if args.get("since_hours"):
                after = int((time.time() - float(args["since_hours"]) * 3600) * 1000)
            if req.context_start is not None:  # a /clear forbids reaching past it
                after = max(after or 0, req.context_start)
            found = self.store.search(req.chat_id, query, limit=limit, after_ts=after, before_ts=req.thread[-1].ts,
                                      author_ids=authors)
            found = [m for m in found if not self._own(m)] if authors else found
            if not found:
                return "No message matches those words." if not author else f"No message from {author} matches."
            canonical = self._canonical_names(req.chat_id) if self.store else {}
            return "\n".join(self._history_line(m, images, prev_ts=-1, canonical=canonical, floor=req.context_start) for m in found)

        if name == "member_stats":
            after = None
            if args.get("since_hours"):
                after = int((time.time() - float(args["since_hours"]) * 3600) * 1000)
            if req.context_start is not None:
                after = max(after or 0, req.context_start)
            members = {a: n[0] for a, n in self._member_names(req.chat_id).items()}
            member = str(args.get("member") or "").strip()
            if member:
                wanted = self._authors(req.chat_id, member)
                if not wanted:
                    return f"No member of this chat is called {member}. Members: {self._member_list(req.chat_id)}."
                members = {a: n for a, n in members.items() if a in wanted}
            msgs = [m for m in self.store.recent(req.chat_id, STATS_SCAN, before_ts=req.thread[-1].ts, after_ts=after)
                    if not self._own(m) and m.author_id in members]
            skip = {stats._fold(n) for n in (self.settings.bot_name, *self.settings.bot_aliases) if n}
            period = f"since {fmt_time(msgs[0].ts, self.tz)}" if msgs else ""
            return f"Counted on {len(msgs)} messages {period}:\n" + stats.member_report(msgs, members, skip=skip)

        if name == "rank_members":
            trait = " ".join(str(args.get("trait") or "").split())[:120]
            if not trait:
                return "A trait is required."
            if not self.settings.embed_model:
                return "This tool is not set up (no embedding model)."
            members = {a: n[0] for a, n in self._member_names(req.chat_id).items()}
            # "Mop qui est le plus sportif" holds the trait word and says nothing about its author
            msgs = [m for m in self.store.recent(req.chat_id, STATS_SCAN, before_ts=req.thread[-1].ts,
                                                 after_ts=req.context_start)
                    if not self._own(m) and not _WHO_IS_MOST.search(m.text or "")]
            own = self.settings.embed_base_url or self.settings.local_base_url
            embedder = meaning.Embedder(own or self.settings.chat_url, self.settings.embed_model,
                                        "" if own else self.settings.chat_key)
            try:
                return await meaning.rank(self.store, embedder, msgs, members, trait)
            except Exception as e:   # the embedding server is down or busy
                logger.warning("rank_members failed: %s", e)
                return "Could not read the messages by meaning right now: say so, do not guess."

        if name == "remind":
            message = str(args.get("message") or "").strip()
            if not message:
                return "A message is required: what to post when the time comes."
            if len(message) > reminders.MAX_MESSAGE:
                return f"Message too long ({reminders.MAX_MESSAGE} characters at most)."
            due, problem = reminders.parse_when(args.get("at"), args.get("in_minutes"), self.tz, datetime.now(self.tz))
            if due is None:
                return problem
            if len(self.store.pending_reminders(req.chat_id)) >= reminders.MAX_PENDING:
                return f"Too many reminders waiting in this chat ({reminders.MAX_PENDING}): cancel one first."
            rid = self.store.add_reminder(req.chat_id, req.user_id, req.thread[-1].author_name, due, message,
                                          int(time.time() * 1000))
            return f"Reminder #{rid} set for {reminders.when_text(due, self.tz)}. It will be posted in this chat."

        if name == "list_reminders":
            if args.get("cancel_id") not in (None, ""):
                try:
                    cancel = int(args["cancel_id"])
                except (TypeError, ValueError):
                    return "cancel_id must be a reminder number."
                return (f"Reminder #{cancel} cancelled." if self.store.cancel_reminder(req.chat_id, cancel)
                        else f"There is no waiting reminder #{cancel} in this chat.")
            waiting = self.store.pending_reminders(req.chat_id)
            if not waiting:
                return "No reminder is waiting in this chat."
            return "\n".join(f"#{r['id']} {reminders.when_text(r['due_ts'], self.tz)} (asked by {r['author_name']}): {r['message']}"
                             for r in waiting)

        if name == "remember_who":
            everywhere = req.owner and req.private
            return self._remember_who(args.get("names"), args.get("about"), chat_id=None if everywhere else req.chat_id)

        if name == "get_spend":
            now = datetime.now(self.tz)
            day = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
            month = int((now - timedelta(days=30)).timestamp() * 1000)
            return (f"Today: {self.store.cost_since(day, req.chat_id):.3f} $ here, "
                    f"{self.store.cost_since(day):.3f} $ in total. 30 days: "
                    f"{self.store.cost_since(month, req.chat_id):.3f} $ here, {self.store.cost_since(month):.3f} $ in total.")

        if name == "what_changed":
            if not req.deploy_repos:
                return "This chat follows no project."
            try:
                hours = float(args.get("since_hours") or 168)
            except (TypeError, ValueError):
                hours = 168
            env = args.get("env") if args.get("env") in ("prod", "test") else "all"
            if self._deploys is None:
                self._deploys = deploys.DeployService(self.store, self.settings, self.llm)
            return await self._deploys.report(req.deploy_repos, hours, env=env, tz=self.tz)

        if name == "list_issues":
            if not req.deploy_repos:
                return "This chat follows no project."
            return await github_tools.list_issues(
                self.settings.github_token, req.deploy_repos,
                repo_arg=str(args.get("repo") or ""),
                state=str(args.get("state") or "open"),
                query=str(args.get("query") or ""),
                limit=int(args.get("limit") or 10),
            )

        if name == "project_status":
            if not req.deploy_repos:
                return "This chat follows no project."
            return await github_tools.project_status(
                self.settings.github_token, req.deploy_repos,
                repo_arg=str(args.get("repo") or ""),
            )

        if name == "create_issue":
            return await self._tool_create_issue(args, req, result, tools_used or set())

        if name == "comment_issue":
            return await self._tool_comment_issue(args, req, result, tools_used or set())

        if self.settings.web_tools:
            out = await webtools.run(name, args, self.tz)
            if out is not None:
                return out

        return f"Unknown tool: {name}"

    def _embedder(self):
        if not self.settings.embed_model:
            return None
        own = self.settings.embed_base_url or self.settings.local_base_url
        return meaning.Embedder(own or self.settings.chat_url, self.settings.embed_model,
                                "" if own else self.settings.chat_key)

    def _resolve_project_repo(self, args: dict, req: AgentRequest) -> tuple[str | None, str | None]:
        latest_text = req.thread[-1].text if (req.thread and not self._own(req.thread[-1])) else ""
        if latest_text and github_tools._mentioned_repos(latest_text, req.deploy_repos):
            asked_text = latest_text
        else:
            asked_text = " ".join(
                part for part in (
                    *(m.text for m in req.thread if not self._own(m)),
                    req.quoted.text if req.quoted else "",
                ) if part
            )
        return github_tools.resolve_repo(
            str(args.get("repo") or ""), req.deploy_repos,
            request_text=asked_text, allow_default=not req.private,
        )

    async def _tool_create_issue(self, args: dict, req: AgentRequest, result: AgentResult,
                                 tools_used: set[str]) -> str:
        if not req.deploy_repos:
            return "This chat follows no project."
        if not issue_write_allowed(self.settings, req):
            return "Refused: creating issues is disabled or restricted to the owner in this chat."
        title = " ".join(str(args.get("title") or "").split())[:200]
        body = str(args.get("body") or "").strip()
        if not title or not body:
            return "Both `title` and `body` are required."
        repo, err = self._resolve_project_repo(args, req)
        if err:
            return err
        labels = [str(x).strip() for x in (args.get("labels") or []) if str(x).strip()]
        asker = req.thread[-1].author_name if req.thread else "Unknown"
        quoted_author = req.quoted.author_name if (req.quoted and not self._own(req.quoted)) else ""
        author = f"{asker} (from {quoted_author})" if (quoted_author and quoted_author != asker) else asker
        if "reported in signal by" not in body.lower():
            body = f"{body}\n\n_Reported in Signal by {author}_"
        has_images = bool(
            (req.quoted and req.quoted.images())
            or any(m.images() for m in req.thread if not self._own(m))
        )
        if has_images and "screenshot shared in signal" not in body.lower():
            body += "\n_Screenshot shared in Signal (image not uploaded via GitHub API)._"

        if "read_page" in tools_used:
            if self.store:
                self.store.set_pending_issue(
                    req.chat_id, req.user_id,
                    {"kind": "create", "repo": repo, "title": title, "body": body, "labels": labels, "duplicates": []},
                    int(time.time() * 1000) + github_tools.PENDING_TTL_MS,
                )
                result.pending_saved = True
                result.pending_owner_id = req.user_id
            return (f"NOT CREATED YET (a web page was read in this turn). Pending draft saved for {repo}: "
                    f"\"{title}\". Ask the user to reply 'go' to create it or 'annule'.")

        force = bool(args.get("force"))
        if not force:
            try:
                async with github_tools.client_for(self.settings.github_token, repo) as gh:
                    dups = await github_tools.find_similar_issues(
                        gh, repo, title, body, embedder=self._embedder(),
                    )
            except github_tools.GitHubError as e:
                return str(e)
            except Exception as e:
                return f"Could not check existing issues on {repo}: {type(e).__name__}: {e}"
            if any(d["duplicate"] for d in dups):
                if self.store:
                    self.store.set_pending_issue(
                        req.chat_id, req.user_id,
                        {"kind": "create", "repo": repo, "title": title, "body": body, "labels": labels,
                         "duplicates": dups},
                        int(time.time() * 1000) + github_tools.PENDING_TTL_MS,
                    )
                    result.pending_saved = True
                    result.pending_owner_id = req.user_id
                shown = "\n".join(f"- #{d['number']} [{d['state']}] {d['title']} ({d['url']})" for d in dups)
                top = next(d["number"] for d in dups if d["duplicate"])
                return (f"NOT CREATED YET (possible duplicate found in {repo}). Draft saved.\nClosest issues:\n"
                        f"{shown}\nShow this to the user and ask if they want to reply 'go' (create anyway), "
                        f"'comment' (add to #{top}), or 'annule'.")

        try:
            created = await github_tools.create_github_issue(
                self.settings.github_token, repo, title, body, labels,
            )
        except github_tools.GitHubError as e:
            return str(e)
        if self.store:
            self.store.clear_pending_issue(req.chat_id, req.user_id)
        return f"Created {created['repo']}#{created['number']}: {created['url']}\nTitle: {created['title']}"

    async def _tool_comment_issue(self, args: dict, req: AgentRequest, result: AgentResult,
                                  tools_used: set[str]) -> str:
        if not req.deploy_repos:
            return "This chat follows no project."
        if not issue_write_allowed(self.settings, req):
            return "Refused: commenting on issues is disabled or restricted to the owner in this chat."
        try:
            issue_number = int(args.get("issue_number") or 0)
        except (TypeError, ValueError):
            issue_number = 0
        comment = str(args.get("comment") or "").strip()
        if issue_number <= 0 or not comment:
            return "Both `issue_number` (> 0) and `comment` are required."
        repo, err = self._resolve_project_repo(args, req)
        if err:
            return err
        if "read_page" in tools_used:
            return "Refused: a web page was read in this turn; ask the user to ask again without reading external pages."
        author = req.thread[-1].author_name if req.thread else "Unknown"
        full_comment = f"{comment}\n\n_Added from Signal by {author}_"
        try:
            res = await github_tools.comment_github_issue(
                self.settings.github_token, repo, issue_number, full_comment,
            )
        except github_tools.GitHubError as e:
            return str(e)
        return f"Commented on {res['repo']}#{res['number']}: {res['url']}"

    async def _maybe_handle_pending_issue(self, req: AgentRequest, asked: StoredMessage | None,
                                          chat_model: str) -> AgentResult | None:
        """Handle a deterministic reply ('go', 'annule', 'comment', or a repo name) to a pending issue draft."""
        if not (self.store and req.deploy_repos and asked and issue_write_allowed(self.settings, req)):
            return None
        reply_ts = req.quoted.ts if req.quoted else None
        pending = self.store.get_pending_issue(
            req.chat_id, req.user_id, int(time.time() * 1000),
            reply_to_ts=reply_ts,
        )
        if pending is None:
            return None
        bot_ts = pending.get("_bot_ts")
        if bot_ts and reply_ts is not None and reply_ts != bot_ts:
            return None
        quoted_bot = bool(bot_ts and reply_ts == bot_ts)
        action = github_tools.parse_pending_action(
            asked.text, [self.settings.bot_name, *self.settings.bot_aliases], req.deploy_repos,
            quoted_bot=quoted_bot,
        )
        if action is None:
            return None
        kind, value = action
        owner_uid = pending.get("_owner_user_id") or req.user_id
        if kind == "cancel":
            self.store.clear_pending_issue(req.chat_id, owner_uid)
            return AgentResult(text="Brouillon annulé.", chat_model=chat_model)
        if kind == "confirm":
            try:
                created = await github_tools.create_github_issue(
                    self.settings.github_token, pending["repo"], pending["title"],
                    pending["body"], pending.get("labels"),
                )
            except github_tools.GitHubError as e:
                return AgentResult(text=str(e), chat_model=chat_model)
            self.store.clear_pending_issue(req.chat_id, owner_uid)
            return AgentResult(text=f"Ticket créé : {created['repo']}#{created['number']} ({created['url']})",
                               chat_model=chat_model)
        if kind == "comment":
            dups = pending.get("duplicates") or []
            num = value or (dups[0]["number"] if dups else None)
            if not num:
                return AgentResult(text="Précise le numéro du ticket à commenter (ex. commente #42).", chat_model=chat_model)
            try:
                res = await github_tools.comment_github_issue(
                    self.settings.github_token, pending["repo"], int(num), pending["body"],
                )
            except github_tools.GitHubError as e:
                return AgentResult(text=str(e), chat_model=chat_model)
            self.store.clear_pending_issue(req.chat_id, owner_uid)
            return AgentResult(text=f"Commentaire ajouté sur {res['repo']}#{res['number']} ({res['url']})",
                               chat_model=chat_model)
        if kind == "switch_repo":
            new_repo = str(value)
            try:
                async with github_tools.client_for(self.settings.github_token, new_repo) as gh:
                    dups = await github_tools.find_similar_issues(
                        gh, new_repo, pending["title"], pending["body"], embedder=self._embedder(),
                    )
            except github_tools.GitHubError as e:
                return AgentResult(text=str(e), chat_model=chat_model)
            if any(d["duplicate"] for d in dups):
                self.store.set_pending_issue(
                    req.chat_id, owner_uid,
                    {**pending, "repo": new_repo, "duplicates": dups},
                    int(time.time() * 1000) + github_tools.PENDING_TTL_MS,
                )
                shown = "\n".join(f"- #{d['number']} [{d['state']}] {d['title']} ({d['url']})" for d in dups)
                return AgentResult(
                    text=f"Doublon proche dans {new_repo} :\n{shown}\nRéponds \"go\" pour créer quand même, \"commente\" ou \"annule\".",
                    chat_model=chat_model, pending_saved=True, pending_owner_id=owner_uid,
                )
            try:
                created = await github_tools.create_github_issue(
                    self.settings.github_token, new_repo, pending["title"],
                    pending["body"], pending.get("labels"),
                )
            except github_tools.GitHubError as e:
                return AgentResult(text=str(e), chat_model=chat_model)
            self.store.clear_pending_issue(req.chat_id, owner_uid)
            return AgentResult(text=f"Ticket créé : {created['repo']}#{created['number']} ({created['url']})",
                               chat_model=chat_model)
        return None

    # ── main loop ───────────────────────────────────────────────────────────

    @staticmethod
    def _fit(reply, budget: int, draft: str) -> str:
        """The final text within the budget: cut by max_tokens or still far too long, it ends after its last
        whole sentence. A shorter rewrite that came back empty (only a tool call, dropped) falls back on the
        long draft, cut."""
        text = reply.text
        if draft and not strip_tool_markup(text):
            text = draft
        words = word_count(strip_tool_markup(text))
        if reply.truncated or words > budget * CUT:
            cut = cut_to_words(text, int(budget * CUT), truncated=reply.truncated and text is reply.text)
            logger.info("answer cut from %d to %d words", words, word_count(cut))
            return cut
        return text

    async def run(self, req: AgentRequest, *, chat_model: str) -> AgentResult:
        if not req.deploy_repos:
            if req.owner and req.private:
                req.deploy_repos = deploys.all_feed_repos(self.settings.deploy_feeds)
            else:
                req.deploy_repos = deploys.repos_for_chat(self.store, self.settings, req.chat_id, req.chat_name)
        images: dict[str, dict] = {}
        asked = req.thread[-1] if req.thread else None
        if quick := await self._maybe_handle_pending_issue(req, asked, chat_model):
            return quick
        cls = length_class(asked.text if asked else "", with_image=bool(
            (asked and asked.images()) or (req.quoted and req.quoted.images())))
        messages = self._build_messages(req, images, budget=BUDGETS[cls])
        # a length the chat asked for (#21): set by a message to the bot, kept for the chat, cut in code
        sentence_limit = 0
        if asked is not None and self.store:
            asked_n, standing = checks.limit_request(asked.text)
            if asked_n is not None and standing:
                checks.save_limit(self.store, req.chat_id, asked_n)
                logger.info("reply length for this chat: %s", f"{asked_n} sentences" if asked_n else "no limit")
            sentence_limit = checks.load_limit(self.store, req.chat_id)
            if sentence_limit and _LONG_ASK.search(asked.text):
                sentence_limit = 0   # a summary or a ranking asked for in so many words gets its length
            if asked_n:              # "en 4 lignes max": this reply, whatever the chat's rule
                sentence_limit = asked_n
            if sentence_limit and isinstance(messages[-1].get("content"), list):
                messages[-1]["content"][0]["text"] += (f"\n\n(This chat asked for replies of at most "
                                                       f"{sentence_limit} sentences: keep to it.)")
        active_fallback = bool(req.use_fallback and getattr(self.settings, "fallback_enabled", False))
        turn_model = self.settings.fallback_model if active_fallback else chat_model
        await self._load_images(messages, chat_model=turn_model)
        result = AgentResult(text="", chat_model=turn_model)
        tools = tools_for(self.settings, req)
        offered: list[dict] | None = tools
        recent = [m.text for m in (req.window + req.thread)[-8:] if not self._own(m) and m.text.strip()]
        names = tuple({m.author_name for m in (*req.window, *req.thread) if not self._own(m)})
        retried = False  # one more try per reply, whatever the reason: a local call takes seconds
        image_nudged = False  # sent back once for answering an image request without making one
        used: set[str] = set()
        announced = cls  # the class whose word count the model was given
        draft = ""       # a too long answer sent back for a shorter version

        max_rounds = 7 if req.deploy_repos else MAX_ROUNDS
        fb_token = openrouter.chat_fallback.set(bool(getattr(self.settings, "fallback_enabled", False)))
        try:
            for round_no in range(max_rounds):
                now_cls = class_after_tools(cls, used)
                # no retry on the last round: the loop would end on it and its answer go out unchecked
                can_retry = not retried and round_no < max_rounds - 1
                reply = await self._chat(model=turn_model, messages=messages, temperature=0.7,
                                         max_tokens=min(self.settings.max_output_tokens, TOKEN_CAPS[now_cls]),
                                         tools=offered)
                if getattr(reply, "fallback", False) and not active_fallback:
                    active_fallback = True
                    turn_model = self.settings.fallback_model
                result.chat_cost += reply.cost
                result.chat_model = reply.model
                if req.on_model_reply is not None:
                    req.on_model_reply()
                if offered is not None and not reply.tool_calls and "<tool_call>" in (reply.text or ""):
                    # written as text, not recognised by the server: run it anyway. Not when no tools were
                    # offered (a shorter rewrite): nothing may run twice, a paid image least of all
                    reply.tool_calls = tool_calls_in_text(reply.text)
                    if reply.tool_calls:
                        logger.warning("tool call written as text, parsed: %s",
                                       ", ".join(c["function"]["name"] for c in reply.tool_calls))
                        reply.message = {"role": "assistant", "content": strip_tool_markup(reply.text) or None,
                                         "tool_calls": reply.tool_calls}
                if not reply.tool_calls:
                    budget = BUDGETS[now_cls]
                    problem = answer_problem(reply.text, self.settings.bot_name, recent, names) if can_retry else None
                    if problem:
                        # the bad output is not kept in the conversation: the model would copy it again
                        retried = True
                        logger.warning("answer rejected (%s), asking again: %s", problem, reply.text[:120])
                        messages.append({"role": "user", "content": RETRY_NOTE.format(why=_WHY[problem])})
                        continue
                    fault = (self._reply_fault(strip_tool_markup(reply.text), req, asked, has_images=bool(result.images))
                             if can_retry and asked is not None and self.store and reply.text.strip()
                             and reply.text.strip() != SILENCE else None)
                    replying_to_image = bool((req.quoted and req.quoted.images())
                                             or any(m.images() for m in req.thread[:-1]))
                    wants_image = asked is not None and (
                        _IMAGE_ASK.search(stats._fold(asked.text))
                        or (replying_to_image and _IMAGE_REWORK.search(stats._fold(asked.text))
                            and _IMAGE_PROMISE.search(stats._fold(reply.text)))
                    )
                    if (not fault and not image_nudged and round_no < max_rounds - 1 and wants_image
                            and self.settings.images_enabled
                            and not result.images and not result.ask_who and not used & {"generate_image", "make_meme"}):
                        # "génère un meme de …" answered "on vient de générer un truc" with nothing made (2026-12-04)
                        fault = "you were asked for an image or a meme and made none: call generate_image now"
                        image_nudged = True
                    if fault:
                        retried = True
                        logger.warning("answer sent back (%s): %s", fault[:80], reply.text[:120])
                        messages.append({"role": "assistant", "content": reply.text})
                        messages.append({"role": "user", "content": FIX_NOTE.format(why=fault)})
                        continue
                    words = word_count(strip_tool_markup(reply.text))
                    if can_retry and words > budget * OVER:
                        # kept, to be rewritten shorter; no tools on that call, so nothing runs twice
                        retried = True
                        offered = None
                        draft = reply.text
                        logger.info("answer of %d words for a budget of %d (%s), asking for a shorter one",
                                    words, budget, now_cls)
                        messages.append({"role": "assistant", "content": reply.text})
                        messages.append({"role": "user", "content": SHORTEN_NOTE.format(words=words, budget=budget)})
                        continue
                    result.text = self._fit(reply, budget, draft)
                    break
                messages.append(reply.message)
                for call in reply.tool_calls:
                    fn = call.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    if not isinstance(args, dict):  # a small model may send a list or a bare value
                        args = {}
                    logger.info("tool %s %s", fn.get("name"), json.dumps(args, ensure_ascii=False)[:200])
                    used.add(str(fn.get("name")))
                    try:
                        output = await self._run_tool(str(fn.get("name")), args, req, images, result, used)
                    except (ValueError, TypeError, KeyError) as e:
                        if fn.get("name") == "generate_image":  # paid: an error after the call must not invite a retry
                            raise
                        # int("all"), float("24h")…: the model gets the error and can call again
                        logger.warning("tool %s failed on its arguments: %s", fn.get("name"), e)
                        output = f"Invalid arguments ({type(e).__name__}: {e}). Check the parameter types and call again."

                    messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": output})
                # a summary or a lookup raised the allowed length: the model was told less, say so now
                raised = class_after_tools(cls, used)
                if raised != announced and messages[-1]["role"] == "tool":
                    announced = raised
                    messages[-1]["content"] += f"\n\n(Your reply: at most {BUDGETS[raised]} words.)"
            else:
                # ran out of rounds while still calling tools: ask for the final answer without tools.
                # Without being told, the model writes one more tool call as text, and the server,
                # given no tools, lets it through as the answer.
                messages.append({"role": "user", "content": "No tool calls are left. Answer now, in plain text, "
                                 "with what you already have."})
                now_cls = class_after_tools(cls, used)
                reply = await self._chat(model=turn_model, messages=messages, temperature=0.7,
                                         max_tokens=min(self.settings.max_output_tokens, TOKEN_CAPS[now_cls]))
                result.chat_cost += reply.cost
                result.chat_model = reply.model
                result.text = self._fit(reply, BUDGETS[now_cls], draft)
        finally:
            openrouter.chat_fallback.reset(fb_token)

        if result.ask_who and not result.images:
            # the model wrote "le délire est servi" over a refused image (2026-12-04): the question, in code
            result.text = message(self.settings, "msg_who_is", name=result.ask_who)
        self._route_to_group(req, result, asked)
        # the prompt forbids the em dash and the model still writes one now and then
        result.text = re.sub(r"^[ \t]*—[ \t]*", "- ", result.text, flags=re.M)
        result.text = re.sub(r"[ \t]*—[ \t]*", ", ", result.text)
        if "<tool_call>" in result.text or "<function=" in result.text:
            logger.warning("tool call markup in the final answer, removed: %s", result.text[:120])
            result.text = strip_tool_markup(result.text) or (
                "" if result.images else message(self.settings, "msg_lost_in_tools", project=is_project_req(req))
            )
        # the model sometimes copies the "[HH:MM] Name : " header of the transcript it was shown
        result.text = re.sub(rf"^\s*(\[\d{{1,2}}:\d{{2}}\]\s*)?{re.escape(self.settings.bot_name)}\s*:\s*", "",
                             result.text, flags=re.IGNORECASE)
        if result.text.strip() and asked is not None:
            previous = [m.text for m in self.store.recent(req.chat_id, 60, before_ts=asked.ts + 1)
                        if self._own(m) and m.text][-TIC_MEMORY:] if self.store else []
            tidy = drop_tics(result.text, previous)
            if tidy != result.text:
                logger.info("tic dropped: %r -> %r", result.text[:40], tidy[:40])
                result.text = tidy
        # a count or a summary read with a tool keeps its entries ("chaque membre": 7 lines, not 2)
        if sentence_limit and result.text.strip() and not result.memes and not (used & _LONG_TOOLS):
            cut = checks.cut_to_sentences(result.text, sentence_limit)
            if cut != result.text:
                logger.info("cut to the chat's %d sentences", sentence_limit)
                result.text = cut
        problem = answer_problem(result.text, self.settings.bot_name, recent, names)
        if problem:  # still wrong after the second try: silence rather than the transcript or the reasoning
            logger.warning("answer rejected again (%s), not posted: %s", problem, result.text[:120])
            result.text = ""
        # after a meme, a text that only recycles the conversation (no word of the subject) is the
        # running joke leaking in again: the meme goes out alone rather than with an off-subject line
        if result.memes and result.text.strip() and result.meme_subject:
            said = webtools.meme_words(result.text)
            about = webtools.meme_words(result.meme_subject)
            chat = webtools.meme_words("\n".join(m.text for m in req.window if m.text))
            if chat & said and not (about & said):
                logger.info("text off the meme subject, dropped: %s", result.text[:80])
                result.text = ""
        if not result.text.strip() and not result.images:
            logger.warning("the model returned an empty answer")
        if result.text.strip() == SILENCE or (not result.text.strip() and not result.images):
            result.silent = not result.images
            result.text = ""
        return result
