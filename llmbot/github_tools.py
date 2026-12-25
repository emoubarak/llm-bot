"""GitHub project tools for Signal project chats: read issues/PRs/CI, check duplicates, create and comment issues."""
from __future__ import annotations

import asyncio
import difflib
import logging
import re
import time
from datetime import datetime, timedelta, timezone

import httpx

from llmbot import deploys
from llmbot.stats import STOPWORDS, _WORD
from llmbot.store import _fold

logger = logging.getLogger("llmbot.github_tools")

LABELS_TTL = 1800
DUP_SCAN = 60
DUP_CLOSED_DAYS = 90
EMBED_DUP_OPEN = 0.80
EMBED_DUP_CLOSED = 0.87
LEX_DUP_OPEN = 0.55
LEX_DUP_CLOSED = 0.78
TITLE_RATIO_DUP = 0.72
TITLE_RATIO_CLOSED_DUP = 0.88
PENDING_TTL_MS = 15 * 60_000

_labels_cache: dict[str, tuple[float, dict[str, str]]] = {}

LIST_ISSUES_TOOL = {"type": "function", "function": {
    "name": "list_issues",
    "description": "Lists or searches GitHub issues in the repositories this chat follows (open, closed or all). "
                   "Use this to check whether a bug or request is already tracked, or list open issues.",
    "parameters": {"type": "object", "properties": {
        "repo": {"type": "string", "description": "Optional repository ('owner/name' or short name like 'app'). "
                                                  "Leave empty to search across the group's repositories."},
        "state": {"type": "string", "enum": ["open", "closed", "all"], "description": "Issue state (default: open)."},
        "query": {"type": "string", "description": "Optional search keywords."},
        "limit": {"type": "integer", "description": "Max issues to return (default 10, max 25)."},
    }},
}}

PROJECT_STATUS_TOOL = {"type": "function", "function": {
    "name": "project_status",
    "description": "Shows the live engineering status of this chat's repositories: open pull requests, recent failed "
                   "CI workflow runs, and newest open issues.",
    "parameters": {"type": "object", "properties": {
        "repo": {"type": "string", "description": "Optional repository ('owner/name' or short name). Empty = all."},
    }},
}}

CREATE_ISSUE_TOOL = {"type": "function", "function": {
    "name": "create_issue",
    "description": "Creates a GitHub issue from the conversation or a quoted message. Checks existing issues first "
                   "for duplicates and validates labels against the repository's real labels. When the message has an "
                   "image, include every visible error, text or screen detail in `body`.",
    "parameters": {"type": "object", "properties": {
        "title": {"type": "string", "description": "Short imperative issue title."},
        "body": {"type": "string", "description": "Clear issue description: context, what happens, expected behaviour, "
                                                 "and who reported it."},
        "repo": {"type": "string", "description": "Target repository ('owner/name' or short name). Leave empty to use "
                                                  "the group's primary repository unless another repo was named."},
        "labels": {"type": "array", "items": {"type": "string"},
                   "description": "Optional existing labels (e.g. ['bug'], ['enhancement', 'P2'])."},
        "force": {"type": "boolean", "description": "True only when the user explicitly confirmed creating despite a "
                                                    "duplicate or warning."},
    }, "required": ["title", "body"]},
}}

COMMENT_ISSUE_TOOL = {"type": "function", "function": {
    "name": "comment_issue",
    "description": "Adds a comment to an existing GitHub issue in one of this chat's repositories.",
    "parameters": {"type": "object", "properties": {
        "issue_number": {"type": "integer", "description": "The issue number (e.g. 42)."},
        "comment": {"type": "string", "description": "The update, details or precision to append."},
        "repo": {"type": "string", "description": "Target repository ('owner/name' or short name). "
                                                  "Empty = group primary."},
    }, "required": ["issue_number", "comment"]},
}}

GITHUB_TOOLS = [LIST_ISSUES_TOOL, PROJECT_STATUS_TOOL, CREATE_ISSUE_TOOL, COMMENT_ISSUE_TOOL]


class GitHubError(Exception):
    """GitHub API error formatted for the model or user without leaking tokens."""


def client_for(github_token: str, repo: str = "") -> httpx.AsyncClient:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "signal-llm-bot",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token := deploys.token_for(github_token, repo):
        headers["Authorization"] = f"Bearer {token}"
    return httpx.AsyncClient(base_url="https://api.github.com", timeout=20, headers=headers, follow_redirects=True)


def _http_error(resp: httpx.Response, repo: str, what: str) -> GitHubError:
    status = resp.status_code
    if status in (401, 403):
        needed = resp.headers.get("x-accepted-github-permissions") or "Issues / Pull requests"
        return GitHubError(
            f"GitHub refused {what} on {repo} (HTTP {status}: check GITHUB_TOKEN permissions: {needed})."
        )
    if status == 404:
        return GitHubError(f"Not found on GitHub ({repo}, {what}).")
    detail = ""
    try:
        detail = str(resp.json().get("message") or "")[:160]
    except ValueError:
        detail = resp.text[:160]
    return GitHubError(f"GitHub error on {repo} (HTTP {status}: {detail or 'request failed'}).")


def _mentioned_repos(request_text: str, allowed_repos: list[str]) -> list[str]:
    """Repositories explicitly named in `request_text` (longest short-name first so `app-site` wins over `app`)."""
    folded = _fold(request_text)
    if not folded:
        return []
    found: list[str] = []
    ordered = sorted(allowed_repos, key=lambda r: len(r.split("/", 1)[-1]), reverse=True)
    consumed_spans: list[tuple[int, int]] = []
    for repo in ordered:
        full_low = repo.lower()
        short_low = repo.split("/", 1)[-1].lower()
        for pat in (re.escape(full_low), re.escape(short_low)):
            for m in re.finditer(rf"(?<!\w){pat}(?!\w)", folded):
                span = (m.start(), m.end())
                if any(a <= span[0] and span[1] <= b for a, b in consumed_spans):
                    continue
                consumed_spans.append(span)
                if repo not in found:
                    found.append(repo)
    return found


def resolve_repo(
    repo_arg: str,
    allowed_repos: list[str],
    *,
    request_text: str = "",
    allow_default: bool = True,
) -> tuple[str | None, str | None]:
    """Resolve `repo_arg` strictly within `allowed_repos`. Returns `(repo, error_or_question)`."""
    if not allowed_repos:
        return None, "This chat is not linked to any GitHub repository."
    arg = (repo_arg or "").strip()
    mentioned = _mentioned_repos(request_text, allowed_repos)
    if arg:
        low = arg.lower()
        matched = next((r for r in allowed_repos if r.lower() == low), None)
        if matched is None:
            matched = next((r for r in allowed_repos if r.split("/", 1)[-1].lower() == low), None)
        if matched is None:
            return None, f"Repository {arg!r} is not linked to this chat. Available: {', '.join(allowed_repos)}."
        if len(mentioned) > 1:
            return None, f"Multiple repositories mentioned ({', '.join(mentioned)}). Ask which one to target."
        if len(mentioned) == 1 and mentioned[0] != matched:
            return None, (f"The message names {mentioned[0]} while {matched} was selected: ask which repository "
                          f"to use ({' or '.join(allowed_repos)}).")
        return matched, None
    if len(allowed_repos) == 1:
        return allowed_repos[0], None
    if len(mentioned) == 1:
        return mentioned[0], None
    if len(mentioned) > 1:
        return None, f"Multiple repositories mentioned ({', '.join(mentioned)}). Ask which one to target."
    if allow_default:
        return allowed_repos[0], None
    return None, f"Which repository? Available: {', '.join(allowed_repos)}."


def _short_age(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        delta = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    except ValueError:
        return ""
    if delta < 3600:
        return f"{max(1, delta // 60)}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def _fmt_issue(repo: str, item: dict) -> str:
    labels = ", ".join(lb["name"] for lb in (item.get("labels") or []) if isinstance(lb, dict) and lb.get("name"))
    tag = f" ({labels})" if labels else ""
    age = _short_age(item.get("updated_at"))
    age_s = f", updated {age}" if age else ""
    return (f"{repo}#{item['number']} [{item.get('state', '?')}]{tag} "
            f"{item.get('title', '')}{age_s} ({item.get('html_url', '')})")


def _target_repos(repo_arg: str, allowed_repos: list[str]) -> tuple[list[str], str | None]:
    if repo_arg:
        repo, err = resolve_repo(repo_arg, allowed_repos, allow_default=False)
        return ([repo] if repo else []), err
    return list(allowed_repos), None


async def list_issues(
    github_token: str,
    allowed_repos: list[str],
    *,
    repo_arg: str = "",
    state: str = "open",
    query: str = "",
    limit: int = 10,
    client_factory=None,
) -> str:
    client_factory = client_factory or client_for
    state = state if state in ("open", "closed", "all") else "open"
    limit = max(1, min(int(limit or 10), 25))
    query = (query or "").strip()
    targets, err = _target_repos(repo_arg, allowed_repos)
    if err:
        return err

    async def _fetch_repo(repo: str) -> tuple[list[tuple[str, str, dict]], str | None]:
        async with client_factory(github_token, repo) as gh:
            if query:
                q_parts = [query, f"repo:{repo}", "is:issue"]
                if state in ("open", "closed"):
                    q_parts.append(f"is:{state}")
                r = await gh.get("/search/issues", params={"q": " ".join(q_parts), "per_page": limit})
                if r.status_code >= 400:
                    return [], str(_http_error(r, repo, "reading issues"))
                items = (r.json().get("items") or [])[:limit]
            else:
                r = await gh.get(
                    f"/repos/{repo}/issues",
                    params={
                        "state": state, "per_page": min(100, max(limit * 3, 50)),
                        "sort": "updated", "direction": "desc",
                    },
                )
                if r.status_code >= 400:
                    return [], str(_http_error(r, repo, "reading issues"))
                items = [i for i in (r.json() or []) if "pull_request" not in i][:limit]
            return [(it.get("updated_at") or "", repo, it) for it in items], None

    results = await asyncio.gather(*(_fetch_repo(r) for r in targets))
    rows: list[tuple[str, str, dict]] = []
    errors: list[str] = []
    for repo_rows, repo_err in results:
        if repo_err:
            errors.append(repo_err)
        else:
            rows.extend(repo_rows)

    if not rows and errors:
        return "\n".join(errors)
    if not rows:
        scope = targets[0] if len(targets) == 1 else ", ".join(targets)
        return f"No {state} issues found in {scope}" + (f" matching {query!r}." if query else ".")
    rows.sort(key=lambda x: x[0], reverse=True)
    out = "\n".join(_fmt_issue(repo, it) for _, repo, it in rows[:limit])
    if errors:
        out += "\n" + "\n".join(errors)
    return out


async def project_status(
    github_token: str,
    allowed_repos: list[str],
    *,
    repo_arg: str = "",
    client_factory=None,
) -> str:
    client_factory = client_factory or client_for
    targets, err = _target_repos(repo_arg, allowed_repos)
    if err:
        return err

    sections: list[str] = []
    for repo in targets:
        async with client_factory(github_token, repo) as gh:
            prs_r, runs_r, issues_r = await asyncio.gather(
                gh.get(f"/repos/{repo}/pulls", params={"state": "open", "per_page": 10}),
                gh.get(f"/repos/{repo}/actions/runs", params={"per_page": 8}),
                gh.get(
                    f"/repos/{repo}/issues",
                    params={"state": "open", "per_page": 15, "sort": "updated", "direction": "desc"},
                ),
            )
        bits: list[str] = [f"{repo}:"]
        if prs_r.status_code < 400:
            prs = prs_r.json() or []
            if prs:
                pr_lines = ", ".join(
                    f"#{p['number']} {p['title'][:60]}" + (" (draft)" if p.get("draft") else "")
                    for p in prs[:5]
                )
                bits.append(f"- Open PRs ({len(prs)}): {pr_lines}")
            else:
                bits.append("- Open PRs: none")
        else:
            bits.append(f"- Open PRs: unreadable (HTTP {prs_r.status_code})")

        if runs_r.status_code < 400:
            runs = (runs_r.json() or {}).get("workflow_runs") or []
            failed = [w for w in runs if w.get("conclusion") == "failure"]
            if failed:
                w = failed[0]
                when = _short_age(w.get("created_at"))
                bits.append(f"- CI: failed {w.get('name', '?')} on {w.get('head_branch', '?')} ({when})")
            elif runs:
                bits.append("- CI: recent runs green")
            else:
                bits.append("- CI: no runs")
        else:
            bits.append(f"- CI: unreadable (HTTP {runs_r.status_code})")

        if issues_r.status_code < 400:
            issues = [i for i in (issues_r.json() or []) if "pull_request" not in i]
            if issues:
                top = "; ".join(f"#{i['number']} {i['title'][:55]}" for i in issues[:3])
                bits.append(f"- Open issues (top {len(issues)} shown): {top}")
            else:
                bits.append("- Open issues: none")
        else:
            bits.append(f"- Open issues: unreadable (HTTP {issues_r.status_code})")
        sections.append("\n".join(bits))
    return "\n\n".join(sections)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(_fold(text)) if len(w) >= 3 and w not in STOPWORDS}


def _lexical_score(title_a: str, body_a: str, title_b: str, body_b: str) -> float:
    ratio = difflib.SequenceMatcher(None, _fold(title_a), _fold(title_b)).ratio()
    wa = _content_words(f"{title_a} {body_a[:400]}")
    wb = _content_words(f"{title_b} {body_b[:400]}")
    if len(wa) >= 2 and len(wb) >= 2:
        jaccard = len(wa & wb) / len(wa | wb)
        overlap = len(wa & wb) / min(len(wa), len(wb))
        return max(ratio, (jaccard + overlap) / 2)
    return ratio


async def fetch_labels(gh: httpx.AsyncClient, repo: str, *, now: float | None = None) -> dict[str, str]:
    now = now if now is not None else time.monotonic()
    cached = _labels_cache.get(repo)
    if cached and now - cached[0] < LABELS_TTL:
        return cached[1]
    mapping: dict[str, str] = {}
    for page in range(1, 6):
        r = await gh.get(f"/repos/{repo}/labels", params={"per_page": 100, "page": page})
        if r.status_code >= 400:
            return mapping
        batch = r.json() or []
        for lb in batch:
            if isinstance(lb, dict) and lb.get("name"):
                mapping[str(lb["name"]).lower()] = str(lb["name"])
        if len(batch) < 100:
            break
    _labels_cache[repo] = (now, mapping)
    return mapping


async def find_similar_issues(
    gh: httpx.AsyncClient,
    repo: str,
    title: str,
    body: str,
    *,
    embedder=None,
) -> list[dict]:
    """Return up to 3 closest open/recently-closed issues in `repo`, with `duplicate=True` when above threshold."""
    raw_issues: list[dict] = []
    for page in range(1, 3):
        r = await gh.get(
            f"/repos/{repo}/issues",
            params={"state": "all", "per_page": 100, "page": page, "sort": "updated", "direction": "desc"},
        )
        if r.status_code >= 400:
            raise _http_error(r, repo, "checking existing issues")
        batch = r.json() or []
        raw_issues.extend(i for i in batch if "pull_request" not in i)
        if len(raw_issues) >= DUP_SCAN or len(batch) < 100:
            break
    raw_issues = raw_issues[:DUP_SCAN]
    cutoff = (datetime.now(timezone.utc) - timedelta(days=DUP_CLOSED_DAYS)).strftime("%Y-%m-%d")
    candidates = [
        i for i in raw_issues
        if i.get("state") == "open" or (i.get("closed_at") or "")[:10] >= cutoff
    ]
    if not candidates:
        return []

    sem_scores: list[float] | None = None
    if embedder is not None:
        try:
            q_vecs = await embedder.embed([f"{title.strip()}. {body[:500]}"], query=True)
            c_texts = [f"{c.get('title', '').strip()}. {(c.get('body') or '')[:400]}" for c in candidates]
            c_vecs = await embedder.embed(c_texts, query=False)
            qv = q_vecs[0]
            sem_scores = [sum(a * b for a, b in zip(qv, cv)) for cv in c_vecs]
        except Exception as e:
            logger.warning("duplicate embedding skipped (%s): falling back to lexical", e)

    scored: list[dict] = []
    for idx, c in enumerate(candidates):
        ctitle = c.get("title") or ""
        cbody = c.get("body") or ""
        lex = _lexical_score(title, body, ctitle, cbody)
        sem = sem_scores[idx] if sem_scores is not None else None
        is_open = c.get("state") == "open"
        title_ratio = difflib.SequenceMatcher(None, _fold(title), _fold(ctitle)).ratio()
        if sem is not None:
            sem_hit = sem >= (EMBED_DUP_OPEN if is_open else EMBED_DUP_CLOSED)
            is_dup = sem_hit or (is_open and title_ratio >= TITLE_RATIO_DUP)
            score = max(sem, lex)
        else:
            is_dup = (
                (lex >= LEX_DUP_OPEN or title_ratio >= TITLE_RATIO_DUP)
                if is_open else
                (lex >= LEX_DUP_CLOSED or title_ratio >= TITLE_RATIO_CLOSED_DUP)
            )
            score = lex
        if score >= 0.42 or is_dup:
            scored.append({
                "number": int(c["number"]),
                "title": ctitle,
                "state": c.get("state", "open"),
                "url": c.get("html_url", ""),
                "score": round(score, 2),
                "duplicate": is_dup,
            })
    scored.sort(key=lambda x: (not x["duplicate"], -x["score"]))
    return scored[:3]


async def create_github_issue(
    github_token: str,
    repo: str,
    title: str,
    body: str,
    labels: list[str] | None = None,
    *,
    client_factory=None,
) -> dict:
    client_factory = client_factory or client_for
    async with client_factory(github_token, repo) as gh:
        known = await fetch_labels(gh, repo)
        valid_labels = list(dict.fromkeys(
            known[str(lb).strip().lower()]
            for lb in (labels or [])
            if str(lb).strip().lower() in known
        ))
        payload: dict = {"title": title.strip()[:200], "body": body.strip()}
        if valid_labels:
            payload["labels"] = valid_labels
        r = await gh.post(f"/repos/{repo}/issues", json=payload)
        if r.status_code >= 400:
            raise _http_error(r, repo, "creating issue")
        data = r.json()
        return {
            "repo": repo,
            "number": data["number"],
            "title": data.get("title", title),
            "url": data.get("html_url", ""),
            "labels": valid_labels,
        }


async def comment_github_issue(
    github_token: str,
    repo: str,
    issue_number: int,
    comment: str,
    *,
    client_factory=None,
) -> dict:
    client_factory = client_factory or client_for
    async with client_factory(github_token, repo) as gh:
        check = await gh.get(f"/repos/{repo}/issues/{int(issue_number)}")
        if check.status_code >= 400:
            raise _http_error(check, repo, f"reading #{issue_number}")
        issue_data = check.json()
        if "pull_request" in issue_data:
            raise GitHubError(f"#{int(issue_number)} in {repo} is a pull request, not an issue.")
        r = await gh.post(f"/repos/{repo}/issues/{int(issue_number)}/comments", json={"body": comment.strip()})
        if r.status_code >= 400:
            raise _http_error(r, repo, f"commenting #{issue_number}")
        data = r.json()
        return {
            "repo": repo,
            "number": int(issue_number),
            "url": data.get("html_url") or issue_data.get("html_url", ""),
        }


_CONFIRM_RE = re.compile(r"^(?:go|confirme[rz]?|valide[rz]?|cr[ée]e(?:[- ]le)?|force|create)\s*[!.]*$", re.I)
_REPLY_CONFIRM_RE = re.compile(r"^(?:ok|oui|yes)\s*[!.]*$", re.I)
_CANCEL_RE = re.compile(r"^(?:annule[rz]?|cancel|laisse tomber|oublie)\s*[!.]*$", re.I)
_REPLY_CANCEL_RE = re.compile(r"^(?:non|stop|no)\s*[!.]*$", re.I)
_COMMENT_RE = re.compile(r"^(?:comment\w*|ajoute\w*)(?:\s+(?:sur|a|to|on))?(?:\s+#?(\d+))?\s*[!.]*$", re.I)
_SWITCH_ONLY_RE = re.compile(r"^(?:(?:sur|dans|on|in|plutot|pour|c'est|cest)\s+)*@?[\w./-]+\s*[!?.]*$", re.I)


def parse_pending_action(
    text: str,
    bot_names: list[str],
    allowed_repos: list[str],
    *,
    quoted_bot: bool = False,
) -> tuple[str, object] | None:
    """Parse a quick follow-up reply to a pending issue draft (`confirm`, `cancel`, `comment`, `switch_repo`).
    Strips leading bot name (`Mop go` -> `go`) before matching. Short conversational words (`ok`/`oui`/`non`)
    or phrases around a repo name only match when directly quoting the bot prompt."""
    cleaned = _fold(" ".join((text or "").split()))
    if not cleaned:
        return None
    for name in sorted((_fold(n) for n in bot_names if n.strip()), key=len, reverse=True):
        cleaned = re.sub(rf"^@?{re.escape(name)}[\s,:;-]*", "", cleaned).strip()
    if _CANCEL_RE.match(cleaned) or (quoted_bot and _REPLY_CANCEL_RE.match(cleaned)):
        return ("cancel", None)
    if _CONFIRM_RE.match(cleaned) or (quoted_bot and _REPLY_CONFIRM_RE.match(cleaned)):
        return ("confirm", None)
    if m := _COMMENT_RE.match(cleaned):
        return ("comment", int(m.group(1)) if m.group(1) else None)
    mentioned = _mentioned_repos(cleaned, allowed_repos)
    if len(mentioned) == 1 and ((quoted_bot and len(cleaned.split()) <= 5) or _SWITCH_ONLY_RE.match(cleaned)):
        return ("switch_repo", mentioned[0])
    return None
