"""Deploy changelog for the groups that follow a project (2026-11-30)."""
import asyncio
import base64
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from llmbot import deploys
from llmbot.changelog import ChangelogService
from llmbot.config import Settings
from llmbot.deploys import DeployService, change_lines, internal_id, only_invisible, parse_feeds
from llmbot.runtime_config import ConfigError, coerce
from llmbot.store import KIND_BOT, Store, StoredMessage

PIK = "pikinternalid0000000000000000000000000000000="
AGENCY = "agencyinternali00000000000000000000000000000="


def gid(iid):
    return "group." + base64.b64encode(iid.encode()).decode()


class Bot:
    def __init__(self):
        self.sent, self.messages = [], self

    async def send(self, msg, chat):
        self.sent.append((chat, msg.text))
        return SimpleNamespace(timestamp=2000 + len(self.sent))


class LLM:
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []

    async def chat(self, **kw):
        self.calls.append(kw)
        t = self.texts.pop(0) if self.texts else "• rien de spécial"
        if isinstance(t, Exception):
            raise t
        return SimpleNamespace(text=t)


def commit(sha, msg, parents=1):
    return {"sha": sha, "commit": {"message": msg}, "parents": [{}] * parents}


class GH:
    """api.github.com as the service reads it: runs per branch, and a compare per pair of commits."""

    def __init__(self):
        self.runs = {}      # branch -> sha
        self.branches = {}  # (repo, branch) -> sha (for repos without a deploy* workflow)
        self.compares = {}  # "a...b" -> json
        self.files = {}     # commit sha -> its files (default: one source file)
        self.extra_runs = []
        self.path = ".github/workflows/deploy.yml"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, path, params=None):
        if path.endswith("/actions/workflows") and "/acme/app/" not in path:
            return Resp({"workflows": []})   # only app is deployed in these tests
        if path.endswith("/actions/workflows"):
            return Resp({"workflows": [{"id": 1, "state": "active", "path": self.path},
                                       {"id": 2, "state": "active", "path": ".github/workflows/ci.yml"}]})
        if "/workflows/1/runs" in path:
            return Resp({"workflow_runs": self.extra_runs + [
                {"head_branch": b, "head_sha": s, "event": "push", "created_at": f"2026-11-30T0{i}:00:00Z"}
                for i, (b, s) in enumerate(self.runs.items())]})
        if "/branches/" in path:
            repo = path.split("/repos/", 1)[1].split("/branches/", 1)[0]
            branch = path.rsplit("/", 1)[1]
            sha = self.branches.get((repo, branch))
            if not sha:
                return Resp({}, 404)
            return Resp({"commit": {"sha": sha, "commit": {"committer": {"date": "2026-11-30T10:00:00Z"}}}})
        if "/commits/" in path:
            sha = path.rsplit("/", 1)[1]
            return Resp({"files": [{"filename": f} for f in self.files.get(sha, ["src/app.ts"])]})
        if "/compare/" in path:
            key = path.rsplit("/", 1)[1]
            return Resp(self.compares[key]) if key in self.compares else Resp({}, 404)
        raise AssertionError(path)


class Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("x", request=None, response=None)


def service(tmp_path, llm, feeds="Team: acme/app\nAgency: acme/agency (satire)"):
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", bot_name="Mop",
                 deploy_feeds=feeds, github_token="t")
    svc = DeployService(Store(tmp_path / "db.sqlite3"), s, llm)
    gh = GH()
    svc._client = lambda repo="": gh

    async def groups():
        return {gid(PIK): PIK, PIK: PIK, "team": PIK, gid(AGENCY): AGENCY, AGENCY: AGENCY, "agency": AGENCY}
    svc.groups = groups
    return svc, gh


def test_feeds_are_read_from_plain_lines():
    feeds = parse_feeds("# comment\nTeam: acme/app, acme/site\n"
                        f"{gid(AGENCY)}: acme/agency (satire)\nnot a feed")
    assert [(f.chat, f.repos, f.tone) for f in feeds] == [
        ("Team", ["acme/app", "acme/site"], "plain"),
        (gid(AGENCY), ["acme/agency"], "satire")]
    assert parse_feeds("A: o/r; B: o/s")[1].chat == "B"          # the .env form
    assert internal_id(gid(AGENCY)) == AGENCY and internal_id(AGENCY) == AGENCY


def test_the_admin_page_refuses_a_line_it_would_ignore():
    assert coerce("deploy_feeds", "Team: acme/app") == "Team: acme/app"
    with pytest.raises(ConfigError):
        coerce("deploy_feeds", "Team acme/app")


def test_merge_plumbing_is_left_out_and_a_pull_request_keeps_its_title():
    lines = change_lines([
        commit("a", "Merge pull request #421 from acme/claude/x\n\nPages: dev allowlist", 2),
        commit("b", "Merge remote-tracking branch 'origin/develop' into develop", 2),
        commit("c", "Merge develop into main: mobile layout pass, 404 fixes", 2),
        commit("d", "fix(contacts): no unknown author\n\nForm-captured contacts showed it.\n\nCo-Authored-By: Claude"),
    ])
    assert lines == ["Pages: dev allowlist", "mobile layout pass, 404 fixes",
                     "fix(contacts): no unknown author\n  Form-captured contacts showed it."]


def test_docs_and_tests_only_are_not_told():
    assert only_invisible([{"filename": "README.md"}, {"filename": "tests/test_x.py"}, {"filename": ".github/workflows/ci.yml"}])
    assert not only_invisible([{"filename": "README.md"}, {"filename": "src/app.tsx"}])
    assert not only_invisible([])


def test_first_look_sets_the_markers_and_tells_nothing(tmp_path):
    svc, gh = service(tmp_path, LLM())
    gh.runs = {"develop": "d1", "main": "m1", "claude/preview": "p1"}
    bot = Bot()
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent
    assert svc.store.get_setting("deploy:acme/app:develop") == "d1"
    assert svc.store.get_setting("deploy:acme/app:claude/preview") is None   # previews are no environment


def test_a_test_deploy_then_its_prod_deploy(tmp_path):
    svc, gh = service(tmp_path, LLM("- L'export PDF garde les photos\n- **Le mail** de relance part à 9 h",
                                    "• Ce qui était en test est en ligne : l'export PDF"))
    gh.runs = {"develop": "d1", "main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.runs = {"develop": "d2", "main": "m1"}
    gh.compares["d1...d2"] = {"status": "ahead", "files": [{"filename": "src/pdf.ts"}],
                              "commits": [commit("c1", "feat(pdf): keep photos in the export"), commit("c2", "fix(mail): reminder at 9")]}
    assert asyncio.run(svc.look(bot)) == 1
    assert bot.sent == [(PIK, "🧪 app · test\n• L'export PDF garde les photos\n• Le mail de relance part à 9 h")]
    assert "keep photos" in svc.llm.calls[0]["messages"][1]["content"]
    assert asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 1               # told once
    assert svc.store.get(PIK, 2001).kind == KIND_BOT                             # a reply to it reaches the bot

    gh.runs = {"develop": "d2", "main": "m2"}
    gh.compares["m1...m2"] = {"status": "ahead", "files": [{"filename": "src/pdf.ts"}],
                              "commits": [commit("c1", "feat(pdf): keep photos in the export"), commit("c2", "fix(mail): reminder at 9"),
                                          commit("mm", "Merge develop into main: pdf and mail", 2)]}
    assert asyncio.run(svc.look(bot)) == 1
    assert bot.sent[-1][1].startswith("🚀 app · prod\n")
    assert "already announced" in svc.llm.calls[1]["messages"][0]["content"]     # a promotion, said in short


def test_nothing_visible_tells_nothing_and_moves_on(tmp_path):
    svc, gh = service(tmp_path, LLM("RIEN"))
    gh.runs = {"main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.runs = {"main": "m2"}
    gh.compares["m1...m2"] = {"status": "ahead", "files": [{"filename": "src/x.ts"}], "commits": [commit("c", "chore: bump deps")]}
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent
    assert svc.store.get_setting("deploy:acme/app:main") == "m2"
    gh.runs = {"main": "m3"}
    gh.compares["m2...m3"] = {"status": "ahead", "files": [{"filename": "docs/a.md"}], "commits": [commit("d", "docs")]}
    asyncio.run(svc.look(bot))
    assert len(svc.llm.calls) == 1 and svc.store.get_setting("deploy:acme/app:main") == "m3"   # no model call


def test_a_note_the_model_could_not_write_is_tried_again(tmp_path):
    svc, gh = service(tmp_path, LLM(RuntimeError("busy"), "• Le tableau de bord charge plus vite"))
    gh.runs = {"main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.runs = {"main": "m2"}
    gh.compares["m1...m2"] = {"status": "ahead", "files": [{"filename": "src/x.ts"}], "commits": [commit("c", "perf: dashboard")]}
    assert asyncio.run(svc.look(bot)) == 0 and svc.store.get_setting("deploy:acme/app:main") == "m1"
    assert asyncio.run(svc.look(bot)) == 1 and "plus vite" in bot.sent[0][1]


def test_satire_is_per_group_and_an_older_run_tells_nothing(tmp_path):
    svc, gh = service(tmp_path, LLM("• j'ai appris à compter"),
                      feeds="Team: acme/app\nAgency: acme/app (satire)")
    gh.runs = {"main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.runs = {"main": "m0"}            # an old deploy re-run, or the newest one being re-run: not a rollback
    gh.compares["m1...m0"] = {"status": "behind", "files": [], "commits": []}
    asyncio.run(svc.look(bot))
    assert not bot.sent and svc.store.get_setting("deploy:acme/app:main") == "m1"
    gh.runs = {"main": "m2"}
    gh.compares["m1...m2"] = {"status": "ahead", "files": [{"filename": "a.ts"}], "commits": [commit("c", "feat: count")]}
    asyncio.run(svc.look(bot))
    assert sorted(c for c, _ in bot.sent) == sorted([PIK, AGENCY])
    systems = [c["messages"][0]["content"] for c in svc.llm.calls]
    assert len(systems) == 2 and any("shitpost" in s for s in systems) and any("plain and short" in s for s in systems)


def test_a_pull_request_run_only_plans_and_is_not_a_deploy(tmp_path):
    svc, gh = service(tmp_path, LLM())
    gh.runs = {"develop": "d1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.extra_runs = [{"head_branch": "develop", "head_sha": "d2", "event": "pull_request", "created_at": "2026-11-30T09:00:00Z"}]
    assert asyncio.run(svc.look(bot)) == 0 and svc.store.get_setting("deploy:acme/app:develop") == "d1"


def test_commits_of_tooling_alone_are_not_given_to_the_model(tmp_path):
    svc, gh = service(tmp_path, LLM("• Le tableau de bord charge plus vite"))
    gh.runs = {"main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.runs = {"main": "m2"}
    gh.files = {"s": [".claude/skills/x/SKILL.md", "docs/a.md"]}
    gh.compares["m1...m2"] = {"status": "ahead", "files": [{"filename": "src/x.ts"}, {"filename": ".claude/skills/x/SKILL.md"}],
                              "commits": [commit("s", "skills: rename x to y"), commit("p", "perf: dashboard")]}
    asyncio.run(svc.look(bot))
    given = svc.llm.calls[0]["messages"][1]["content"]
    assert "perf: dashboard" in given and "skills" not in given
    gh.runs = {"main": "m3"}
    gh.files = {"t": [".claude/skills/z.md"]}
    gh.compares["m2...m3"] = {"status": "ahead", "files": [{"filename": "src/x.ts"}], "commits": [commit("t", "skills: z")]}
    assert asyncio.run(svc.look(bot)) == 0 and len(svc.llm.calls) == 1        # nothing left: no model call


def test_the_bots_own_patch_notes_stay_out_of_work_groups(tmp_path):
    store = Store(tmp_path / "db.sqlite3")
    fun = "funinternalid00000000000000000000000000000="
    now = int(time.time() * 1000)
    for chat in (fun, PIK):
        store.add(StoredMessage(chat, now - 1000, "+bot", "Mop", KIND_BOT, "salut"))
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", changelog_repo="o/llm-bot",
                 deploy_feeds=f"{gid(PIK)}: acme/app")
    assert ChangelogService(store, s, LLM()).targets() == [fun]


def test_one_token_per_owner():
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", github_token="acme=t1, Other=t2")
    svc = DeployService(None, s, LLM())
    assert svc.token_for("acme/app") == "t1" and svc.token_for("other/site") == "t2" and svc.token_for("x/y") == ""
    assert DeployService(None, Settings(signal_service="s", phone_number="+b", openrouter_api_key="k",
                                        github_token="ghp_single"), LLM()).token_for("x/y") == "ghp_single"


def test_a_work_group_written_by_its_name_gets_no_patch_notes(tmp_path):
    store = Store(tmp_path / "db.sqlite3")
    fun = "funinternalid00000000000000000000000000000="
    now = int(time.time() * 1000)
    for chat in (fun, PIK):
        store.add(StoredMessage(chat, now - 1000, "+bot", "Mop", KIND_BOT, "salut"))
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", changelog_repo="o/llm-bot",
                 deploy_feeds="Team: acme/app")
    assert ChangelogService(store, s, LLM()).targets({"team": PIK, PIK: PIK}) == [fun]


# ── WhatsApp (2026-12-09: a project team talks on WhatsApp, and its main branch deploys staging) ──

class WA:
    def __init__(self, *outcomes):
        self.outcomes, self.sent = list(outcomes), []

    async def __call__(self, chat, text, cdp, account=""):
        o = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(o, Exception):
            raise o
        self.sent.append((chat, text))


def staged(tmp_path, monkeypatch, wa, *notes):
    svc, gh = service(tmp_path, LLM(*notes), feeds="Crew: acme/app (whatsapp)")
    gh.path = ".github/workflows/deploy-staging.yml"
    monkeypatch.setattr(deploys.whatsapp, "send", wa)

    async def no_signal():
        raise AssertionError("a WhatsApp feed does not ask signal-cli")
    svc.groups = no_signal
    return svc, gh


def push(gh, before, after):
    gh.runs = {"main": after}
    gh.compares[f"{before}...{after}"] = {"status": "ahead", "files": [{"filename": "src/a.ts"}],
                                          "commits": [commit(after + "c", "feat: favourites on the home screen")]}


def test_whatsapp_feed_and_staging_workflow_are_read():
    f = parse_feeds("Crew: crewco/market (whatsapp)\nTeam: acme/app (satire)")
    assert [(x.chat, x.repos, x.tone, x.channel) for x in f] == [
        ("Crew", ["crewco/market"], "plain", "whatsapp"), ("Team", ["acme/app"], "satire", "signal")]
    assert deploys.env_of(".github/workflows/deploy-staging-web.yml", "main") == "test"
    assert deploys.env_of(".github/workflows/deploy.yml", "main") == "prod"
    assert deploys.env_of(".github/workflows/deploy-prod.yml", "release") == "prod"
    assert deploys.env_of(".github/workflows/deploy.yml", "feature/x") is None


def test_a_main_to_staging_deploy_is_told_as_test_in_whatsapp(tmp_path, monkeypatch):
    wa = WA()
    svc, gh = staged(tmp_path, monkeypatch, wa, "• Les favoris sont sur l'accueil")
    gh.runs = {"main": "m1"}
    bot = Bot()
    assert asyncio.run(svc.look(bot)) == 0
    assert svc.store.get_setting("deploy:acme/app:main:test") == "m1"
    push(gh, "m1", "m2")
    assert asyncio.run(svc.look(bot)) == 1
    assert wa.sent == [("Crew", "🧪 app · test\n• Les favoris sont sur l'accueil")] and not bot.sent
    assert asyncio.run(svc.look(bot)) == 0 and len(wa.sent) == 1


def test_zapzap_closed_keeps_the_note_for_a_later_look(tmp_path, monkeypatch):
    from llmbot.whatsapp import WhatsAppError
    wa = WA(WhatsAppError("ZapZap is not running"), WhatsAppError("ZapZap is not running"))
    svc, gh = staged(tmp_path, monkeypatch, wa, "• Les favoris sont sur l'accueil")
    gh.runs = {"main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    push(gh, "m1", "m2")
    assert asyncio.run(svc.look(bot)) == 0 and not wa.sent
    assert svc.store.get_setting("deploy:acme/app:main:test") == "m2"     # the deploy is not written twice
    asyncio.run(svc.look(bot))                                            # still closed: it keeps waiting
    assert not wa.sent and len(svc._pending()) == 1
    asyncio.run(svc.look(bot))                                            # back: posted once
    assert wa.sent == [("Crew", "🧪 app · test\n• Les favoris sont sur l'accueil")] and svc._pending() == []


def test_a_note_maybe_posted_is_never_sent_again(tmp_path, monkeypatch):
    from llmbot.whatsapp import WhatsAppError
    wa = WA(WhatsAppError("sent but not seen in the chat", retry=False))
    svc, gh = staged(tmp_path, monkeypatch, wa, "• Les favoris sont sur l'accueil")
    gh.runs = {"main": "m1"}
    asyncio.run(svc.look(Bot()))
    push(gh, "m1", "m2")
    asyncio.run(svc.look(Bot()))
    assert svc._pending() == [] and not wa.sent


def test_the_posting_account_comes_from_the_settings(tmp_path, monkeypatch):
    got = {}

    async def wa(chat, text, cdp, account=""):
        got.update(chat=chat, account=account)
    svc, gh = staged(tmp_path, monkeypatch, WA(), "• Les favoris sont sur l'accueil")
    monkeypatch.setattr(deploys.whatsapp, "send", wa)
    monkeypatch.setenv("WHATSAPP_ACCOUNT", "+33 7 00 00 00 00")
    gh.runs = {"main": "m1"}
    asyncio.run(svc.look(Bot()))
    push(gh, "m1", "m2")
    assert asyncio.run(svc.look(Bot())) == 1 and got == {"chat": "Crew", "account": "+33 7 00 00 00 00"}


# ── mobile releases and what_changed (#24) ──────────────────────────────────

class ReleaseGH(GH):
    """Adds a release-android workflow (id 3): its successful runs and the jobs of each run."""

    def __init__(self):
        super().__init__()
        self.releases = []   # (run id, sha, created_at)
        self.jobs = {}       # run id -> [conclusion, ...] (default: all success)
        self.commit_list = []
        self.steps = {}      # run id -> name of its upload step

    async def get(self, path, params=None):
        if path.endswith("/actions/workflows") and "/acme/app/" in path:
            return Resp({"workflows": [{"id": 1, "state": "active", "path": self.path},
                                       {"id": 3, "state": "active", "path": ".github/workflows/release-android.yml"}]})
        if "/workflows/3/runs" in path:
            return Resp({"workflow_runs": [{"id": i, "head_sha": s, "head_branch": "main", "event": "workflow_run",
                                            "created_at": t} for i, s, t in self.releases]})
        if path.endswith("/jobs"):
            rid = int(path.split("/runs/")[1].split("/")[0])
            return Resp({"jobs": [{"conclusion": c, "steps": [{"name": step, "conclusion": c}]}
                                  for c, step in zip(self.jobs.get(rid, ["success", "success"]),
                                                     ["Preflight", self.steps.get(rid, "Upload to the Play production track")])]})
        if path.endswith("/commits"):
            return Resp(self.commit_list)
        return await super().get(path, params)


def release_service(tmp_path, llm):
    svc, _ = service(tmp_path, llm)
    gh = ReleaseGH()
    svc._client = lambda repo="": gh
    return svc, gh


def test_an_android_release_is_told_once_never_the_backlog(tmp_path):
    svc, gh = release_service(tmp_path, LLM("• Le scan des tickets marche hors ligne"))
    gh.runs = {"main": "m1"}
    gh.releases = [(10, "r0", "2026-11-29T10:00:00Z"), (11, "r1", "2026-11-30T10:00:00Z")]
    bot = Bot()
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent                     # the backlog is not told
    assert svc.store.get_setting("release:acme/app:.github/workflows/release-android.yml") == "11 r1"

    gh.releases.append((12, "r2", "2026-12-01T10:00:00Z"))
    gh.jobs[12] = ["success", "skipped"]                                          # decided not to ship
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent and not svc.llm.calls
    assert svc.store.get_setting("release:acme/app:.github/workflows/release-android.yml") == "12 r1"

    gh.releases.append((13, "r3", "2026-12-02T10:00:00Z"))
    gh.steps[13] = "Envoi sur la voie internal (Fastlane)"                       # testers only
    assert not deploys.TO_USERS.search("Build web (base de production, version Google Play)")
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent
    gh.releases.append((14, "r3", "2026-12-02T11:00:00Z"))
    gh.compares["r1...r3"] = {"status": "ahead", "commits": [commit("c1", "feat(scan): offline receipts")]}
    assert asyncio.run(svc.look(bot)) == 1                                        # r1...r3: since the last one users got
    assert bot.sent == [(PIK, "📱 app · nouvelle version Android\n• Le scan des tickets marche hors ligne")]
    assert "Google Play" in svc.llm.calls[0]["messages"][0]["content"]
    assert "offline receipts" in svc.llm.calls[0]["messages"][1]["content"]
    assert asyncio.run(svc.look(bot)) == 0 and len(bot.sent) == 1               # told once


@pytest.mark.parametrize("broken", ["/jobs", "/compare/r1...r2"])
def test_a_github_error_does_not_lose_a_release(tmp_path, broken):
    svc, gh = release_service(tmp_path, LLM("• Le scan"))
    gh.runs = {"main": "m1"}
    gh.releases = [(10, "r1", "2026-11-29T10:00:00Z")]
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.releases.append((11, "r2", "2026-12-02T10:00:00Z"))
    gh.compares["r1...r2"] = {"status": "ahead", "commits": [commit("c1", "feat: scan")]}
    get = gh.get

    async def failing(path, params=None):
        return Resp({}, 502) if path.endswith(broken) else await get(path, params)
    gh.get = failing
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent
    gh.get = get
    assert asyncio.run(svc.look(bot)) == 1 and len(bot.sent) == 1


NOW = 1796983200.0   # 2026-12-11 10:00 UTC


def test_a_long_report_says_what_it_leaves_out(tmp_path):
    svc, gh = release_service(tmp_path, LLM())
    gh.extra_runs = [{"head_branch": "main", "head_sha": s, "event": "push", "created_at": t}
                     for s, t in [("m0", "2026-11-20T10:00:00Z"), ("m1", "2026-12-08T10:00:00Z")]]
    commits = [commit(f"c{i}", f"feat: change {i}.\n\nwhy {i}.") for i in range(60)]
    docs = [commit(f"d{i}", f"docs: page {i}") for i in range(40)]
    gh.compares["m0...m1"] = {"status": "ahead", "commits": commits + docs, "total_commits": 100}
    text = asyncio.run(svc.report(["acme/app"], 168, now=NOW))
    assert text.count("- feat: change") == 60 and "docs:" not in text and "Incomplete" not in text
    assert "why 59." in text and "why 0." not in text                 # the oldest: title only
    gh.compares["m0...m1"] = {"status": "ahead", "total_commits": 300,
                              "commits": [commit(f"c{i}", f"feat: change {i}") for i in range(200)]}
    text = asyncio.run(svc.report(["acme/app"], 168, now=NOW))
    assert "50 older changes are not listed" in text and "did not give every commit" in text


def test_a_long_period_reads_every_page_of_runs(tmp_path):
    svc, gh = release_service(tmp_path, LLM())
    gh.extra_runs = [{"head_branch": "main", "head_sha": f"m{i}", "event": "push",
                      "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - i * 3600 - 60))} for i in range(250)]
    gh.compares["m240...m0"] = {"status": "ahead", "commits": [commit("c1", "feat: x")]}
    get, pages = gh.get, []

    async def paged(path, params=None):
        r = await get(path, params)
        if "/workflows/1/runs" in path:
            pages.append(params["page"])
            n = params["per_page"]
            r.data = {"workflow_runs": r.data["workflow_runs"][(params["page"] - 1) * n:params["page"] * n]}
        return r
    gh.get = paged
    assert "240 deploy(s)" in asyncio.run(svc.report(["acme/app"], 240, now=NOW)) and pages == [1, 2, 3]


def test_unreadable_releases_do_not_hide_the_deploys(tmp_path):
    svc, gh = release_service(tmp_path, LLM())
    gh.extra_runs = [{"head_branch": "main", "head_sha": "m1", "event": "push", "created_at": "2026-12-08T10:00:00Z"}]
    gh.commit_list = [commit("c1", "feat: invoices")]
    gh.releases = [(20, "r1", "2026-12-10T12:00:00Z")]
    get = gh.get

    async def failing(path, params=None):
        return Resp({}, 502) if path.endswith("/jobs") else await get(path, params)
    gh.get = failing
    text = asyncio.run(svc.report(["acme/app"], 168, now=NOW))
    assert "feat: invoices" in text and "mobile app versions: could not be read" in text


def test_the_chats_that_follow_deploys_are_saved_for_the_tool(tmp_path):
    svc, gh = service(tmp_path, LLM())
    asyncio.run(svc.look(Bot()))
    assert deploys.repos_of(svc.store, PIK) == ["acme/app"]
    assert deploys.repos_of(svc.store, AGENCY) == ["acme/agency"]
    assert deploys.repos_of(svc.store, "another chat") == []


def test_what_changed_reads_the_period_only(tmp_path):
    svc, gh = release_service(tmp_path, LLM())
    gh.runs = {}
    gh.extra_runs = [{"head_branch": "main", "head_sha": s, "event": "push", "created_at": t}
                     for s, t in [("m0", "2026-11-20T10:00:00Z"), ("m1", "2026-12-08T10:00:00Z"),
                                  ("m2", "2026-12-10T10:00:00Z")]] + [
        {"head_branch": "develop", "head_sha": "d1", "event": "push", "created_at": "2026-12-09T10:00:00Z"}]
    gh.compares["m0...m2"] = {"status": "ahead", "commits": [commit("c1", "feat: invoices in PDF"),
                                                             commit("c2", "fix: login on Safari")]}
    gh.commit_list = [commit("t1", "feat: new onboarding")]   # develop: no deploy before the period, its commits
    gh.releases = [(20, "r1", "2026-12-10T12:00:00Z"), (21, "r2", "2026-12-01T12:00:00Z")]
    now = time.mktime(time.strptime("2026-12-11 10:00", "%Y-%m-%d %H:%M")) - time.timezone
    text = asyncio.run(svc.report(["acme/app"], 7 * 24, now=now))
    assert "acme/app · prod (main): 2 deploy(s)" in text and "- feat: invoices in PDF" in text
    assert "- fix: login on Safari" in text
    assert "acme/app · test (develop): 1 deploy(s)" in text and "new onboarding" in text
    assert "Android app: 1 new version(s) sent to Google Play" in text           # the 01/12 one is before the week
    prod = asyncio.run(svc.report(["acme/app"], 7 * 24, env="prod", now=now))
    assert "test (develop)" not in prod and "prod (main)" in prod
    assert "Nothing was put online" in asyncio.run(svc.report(["acme/app"], 1, now=now))


def _one_deploy(svc, gh):
    gh.runs = {"main": "m1"}
    bot = Bot()
    asyncio.run(svc.look(bot))
    gh.runs = {"main": "m2"}
    gh.compares["m1...m2"] = {"status": "ahead", "files": [{"filename": "src/x.ts"}],
                              "commits": [commit("c", "feat: faster dashboard")]}
    return bot


def test_a_note_waits_while_the_gpu_is_busy_without_calling_the_model(tmp_path):
    """Ticket #33: during a render the note must not ask llama-swap to load a model that cannot fit."""
    svc, gh = service(tmp_path, LLM("• Le tableau de bord charge plus vite"))
    svc.settings = replace(svc.settings, chat_model="local-model")
    bot = _one_deploy(svc, gh)
    svc.gpu_pause = SimpleNamespace(paused=True)
    assert asyncio.run(svc.look(bot)) == 0 and svc.llm.calls == [] and not bot.sent
    assert svc.store.get_setting("deploy:acme/app:main") == "m1"      # retried at the next look
    assert [n["note"] for n in deploys.pending_notes(svc.store)] == ["deploy:acme/app:main"]
    svc.gpu_pause.paused = False
    assert asyncio.run(svc.look(bot)) == 1 and "plus vite" in bot.sent[0][1]
    assert deploys.pending_notes(svc.store) == []                     # no longer waiting


def test_a_note_uses_the_fallback_while_the_gpu_is_busy(tmp_path):
    svc, gh = service(tmp_path, LLM("• Le tableau de bord charge plus vite"))
    svc.settings = replace(svc.settings, chat_model="local-model", local_base_url="http://127.0.0.1:8089/v1",
                           openrouter_fallback=True, fallback_model="fb/model")
    bot = _one_deploy(svc, gh)
    svc.gpu_pause = SimpleNamespace(paused=True)
    assert asyncio.run(svc.look(bot)) == 1 and "plus vite" in bot.sent[0][1]
    assert svc.llm.calls[0]["model"] == "fb/model"                    # written without the local model


def test_a_note_waiting_too_long_is_flagged_for_the_admin_page(tmp_path):
    svc, _ = service(tmp_path, LLM())
    svc.store.set_setting(deploys.PENDING_PREFIX + "deploy:acme/app:main", str(time.time() - 3600))
    svc.store.set_setting(deploys.PENDING_PREFIX + "deploy:acme/app:main:alerted", "1")   # already logged once
    notes = deploys.pending_notes(svc.store)
    assert notes == [{"note": "deploy:acme/app:main", "waiting_minutes": 60, "waiting_too_long": True}]
    deploys.note_done(svc.store, "deploy:acme/app:main")
    assert deploys.pending_notes(svc.store) == []
    assert svc.store.get_setting(deploys.PENDING_PREFIX + "deploy:acme/app:main:alerted") is None


def test_the_tool_is_offered_only_in_a_chat_that_follows_deploys(tmp_path):
    from llmbot.agent import tools_for
    s = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k")
    names = lambda req: [t["function"]["name"] for t in tools_for(s, req)]
    assert "what_changed" not in names(SimpleNamespace(deploy_repos=[]))
    assert "what_changed" in names(SimpleNamespace(deploy_repos=["acme/app"]))
    off = Settings(signal_service="s", phone_number="+bot", openrouter_api_key="k", disabled_tools=frozenset({"what_changed"}))
    assert "what_changed" not in [t["function"]["name"] for t in tools_for(off, SimpleNamespace(deploy_repos=["acme/app"]))]


def test_repo_without_deploy_workflow_falls_back_to_main_branch(tmp_path):
    svc, gh = service(tmp_path, LLM("• Page d'accueil allégée"), feeds="Agency: acme/agency")
    gh.branches[("acme/agency", "main")] = "a1"
    bot = Bot()
    assert asyncio.run(svc.look(bot)) == 0 and not bot.sent
    assert svc.store.get_setting("deploy:acme/agency:main") == "a1"

    gh.branches[("acme/agency", "main")] = "a2"
    gh.compares["a1...a2"] = {"status": "ahead", "files": [{"filename": "index.html"}],
                              "commits": [commit("a2", "feat: simplify homepage copy")]}
    assert asyncio.run(svc.look(bot)) == 1
    assert bot.sent == [(AGENCY, "🚀 agency · prod\n• Page d'accueil allégée")]
    assert svc.store.get_setting("deploy:acme/agency:main") == "a2"
