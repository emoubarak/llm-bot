# Product: llm-bot admin

## Surface & Mode
- Platform: one browser page served by the bot itself (`llmbot/static/admin.html`, default 127.0.0.1:8450), installable as a PWA, standalone or framed inside a launcher (`in-hub`).
- Mode: Configure and operate one Signal bot: provider, tools, people photos, account and groups, behaviour, sign-in and restart.
- Theme follows the system; the in-page switch saves a light/dark override, and a framing hub can set it through `{hub: "theme"}`.

## Users & Job
- Primary user: the owner of one bot, on desktop and phone, who edits settings without touching the `.env` file.
- Core job: see that the bot is healthy, change a setting, apply or reset it, and restart only when a change needs it.
- Day 1: sign in with the admin password; Status shows provider, Signal connection, message counts, cost and any setting waiting for a restart; sections stay in the sidebar or the phone tab bar.

## Mental Model (<= 4 objects)
1. Status: where the bot stands (provider, Signal, database, cost, uptime, restart banner, tools that do not work).
2. Settings sections: Provider, Tools, People, Account and groups, Behaviour; each field says whether it applies now or after a restart and whether it came from the page or the `.env`.
3. Draft and save bar: edits stay in the browser until Save; Cancel discards; every changed key can also be reset to `.env`.
4. People: one row per person seen in a group, plus characters with a name and a photo for memes and images.

## Real Volume & Constraints (measured 2026-12-29)
- 6 sections, 49 editable fields, 23 tool rows (1 always-on + 22 switches), 5 security-key fields that never send the saved value back.
- Demo checks: 3 people, 1 restart pending, 7 limited tools; long names wrap, lists can hold hundreds of people (search appears above 8).
- Preserved capabilities: every endpoint and id (`/api/state`, `/api/config`, `/api/login`, `/api/logout`, `/api/signal`, `/api/signal/qr`, `/api/restart`, `/api/test/*`, `/api/models`, `/api/people*`, `/healthz`, `admin-theme`, `in-hub`, `__FRAME_ORIGINS__`), install prompt, keyboard shortcut handling and phone keyboard behaviour.
- Cut or folded: the full tool list folds under "All 23 tools"; tool tests open inline; how people photos work folds under "How it works"; secondary sections stay on their own page.

## Surfaces
- Desktop 1440 and touch 448 / 390: sidebar on desktop, bottom tab bar on phone, save bar above the tabs, native `<dialog>` for add/edit/remove and QR with Escape close and focus return.
- States: sign-in and lockout, loading, error with retry, empty people list, empty search, disabled switch with a reason, unsaved changes, save error, restart polling, toasts for success and failure.
