<div align="center">

# llm-bot

**Self-hosted AI assistant for Signal groups and WhatsApp project chats (chat summaries, voice transcription, image gen/edit, web search, reminders, GitHub issues) + deploy notifications.**

[![Tests](https://github.com/mahdidaemon/llm-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/mahdidaemon/llm-bot/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-3a9bff)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3a9bff)
![Engine](https://img.shields.io/badge/engine-OpenAI%20compatible%20%2F%20local-7c5cff)

<p>
  <a href="#install">Quick Start</a>
</p>

</div>

---

- **Zero commands to memorize:** mention the bot by name in Signal; it decides when to summarize the thread, transcribe voice notes, search history, or look up the web.
- **Action tools built in:** generate/edit images, set group reminders, and open GitHub issues from project chats.
- **Model agnostic:** plug in any OpenAI-compatible or local endpoint separately for chat, images, and transcription.
- **WhatsApp project chats:** posts release summaries and answers when called (by name, mention or reply) in your team's WhatsApp group, with its GitHub issue tools.

## Install

You need [uv](https://docs.astral.sh/uv/), Python 3.11+, ffmpeg (voice notes and image conversion), Docker or Podman, a phone number for the bot and a model endpoint.

1. Get the code:

   ```bash
   git clone https://github.com/mahdidaemon/llm-bot.git
   cd llm-bot
   ```

2. Run [signal-cli-rest-api](https://github.com/bbernhard/signal-cli-rest-api) (0.101 or newer) in json-rpc mode and link the bot's number:

   ```bash
   docker run -d --name signal-rest -p 127.0.0.1:8080:8080 \
     -v signal-data:/home/.local/share/signal-cli \
     -e MODE=json-rpc bbernhard/signal-cli-rest-api:latest
   ```

   Open http://127.0.0.1:8080/v1/qrcodelink?device_name=bot and scan the QR code from the Signal app signed in with the bot's number.

3. Configure, check and run:

   ```bash
   ./llm-bot install   # writes ~/.config/llm-bot/bot.env if absent
   $EDITOR ~/.config/llm-bot/bot.env
   ./llm-bot doctor
   ./llm-bot serve     # or the containers of deploy/local, or compose.yaml with a .env file
   ```

   With `LOCAL_BASE_URL` and `CHAT_MODEL` set, `doctor` prints (it checks that they are set, not that the server answers):

   ```text
   $ ./llm-bot doctor
   [ok] python: 3.14
   [ok] config: ~/.config/llm-bot/bot.env
   [ok] signal: set
   [ok] chat engine: set
   [ok] chat model: set
   [ok] uv: found
   ```

4. Add the bot to a group and call it by name.

## What it does

Say the bot's name (here `Jarvis`) anywhere in a message, mention it, reply to one of its messages, or write to it in private.

| You say | It does |
|---|---|
| "Jarvis, summarize what was said since last night" | Reads the history it needs and summarises, with names and times |
| "jarvis explain what he means" (replying to a message) | Answers about that message |
| "Jarvis roast him" (replying to someone) | Roasts the author of that message |
| "jarvis what did he say?" (replying to a voice note) | Quotes the transcription |
| "Jarvis make an image of a pirate cat in 16:9" | Generates the image |
| "jarvis put a hat on this photo" (replying to a photo, or attaching one) | Edits the photo |
| "Jarvis combine our two photos" | Picks the images it saw in the conversation and combines them |
| "Jarvis answer as a philosopher" | Adopts one of your personas (see below) |
| (a deploy of a followed project) | Tells the group what changed: "🧪 app · test" then one line per visible change, "🚀 app · prod" once it is live. In a `(whatsapp)` feed, the same note goes to the WhatsApp chat of that name instead; the bot also reads that chat and answers when called |
| (a new version of a followed app on Google Play or the App Store) | A "📱 app" note (in French) saying a new Android or iOS version is out, with what changed since the previous one. Only a `release-android*` / `release-ios*` run whose upload step names the production track or App Review: internal and TestFlight builds reach testers only |
| "Jarvis what changed in prod this week?" (in a group with deploy updates) | Reads that group's repositories on GitHub (`what_changed`): the deploys of the period with their changes, and the app versions sent to the stores |
| "Jarvis open issues?" / "Jarvis what's blocking?" (in a project group) | Lists/searches GitHub issues (`list_issues`) or reports open PRs, failed CI runs and top issues (`project_status`) |
| "Jarvis file an issue on this" (replying to a message, voice note or screenshot) | Checks for duplicate issues first; opens the issue on GitHub (or asks `"go"` / `"comment"` if a close duplicate exists) and posts the link |
| "Jarvis add this to #42" | Appends the details as a comment on an existing GitHub issue (`comment_issue`) |
| "Jarvis how much did you cost this month?" | Reports its spend |
| "Jarvis who won last night?", "Jarvis what is the weather in Lyon tomorrow?" | Searches the web or asks the weather service, then answers from what it found |
| "Jarvis who talked about a restaurant in Lyon?" | Searches the whole history by keywords, not only the latest messages |
| "Jarvis what words does each of us say most?", "who talks the most?" | Counts it in code (messages, words, expressions, laughs per member) instead of guessing |
| "Jarvis remind us to call the plumber tomorrow at 9" | Posts the reminder in the chat at that time, even after a restart. "What reminders are waiting?" lists them, and one can be cancelled |
| "Jarvis make a meme about Karim being late" | Picks a classic template (Drake, Distracted Boyfriend…), writes the captions and sends the meme |
| (the owner, in private, with a photo) "this is Karim" | Keeps it as Karim's photo: one per person, a new one replaces it, "forget Karim's photo" drops it |
| (the owner, in private) "make a meme of Karim saying he's never late" | Generates it with Karim's saved photo for the face, draws the captions in code (white capitals, black outline) and posts it in Karim's group, not in private, so the group does not see it coming. "Show me first" keeps it in private |
| "Jarvis who pays, between Karim, Lina and me?" | Draws at random (coin, dice, one of several options) instead of pretending to |
| "Jarvis read this" + a link | Reads the page and summarises it |
| "Jarvis we are 7, the bill is 214.60, how much each?" | Computes it exactly instead of guessing |
| "Jarvis who is the most into football?" | Reads everyone's messages by meaning (needs `EMBED_MODEL`) and answers with the share of each one's messages and a quote as proof, not with who writes most |
| "Jarvis limit yourself to two sentences per message" | Keeps to it in that chat until told "no limit"; "4 lines max" holds for that reply only |
| `/clear` (the owner, in any chat) | Forgets what was said before, so an old conversation stops colouring its answers |

Voice notes are transcribed when they arrive, so "summarize" covers them like any other message. If the name only comes up in passing ("Jarvis crashed yesterday"), the bot stays quiet.

Personas: copy `prompts_custom.example.py` to `prompts_custom.py`. Every uppercase string is a style the bot can be asked to adopt by name.

## Use

Call the bot by name in a chat (see above). On the machine:

| Command | What it does |
|---|---|
| `llm-bot install` | writes `bot.env` from the example if absent; writes no systemd unit |
| `llm-bot doctor` | checks the settings (`--json`) |
| `llm-bot config` | the settings, secrets hidden (`--path` for the file) |
| `llm-bot status` | the config file and the container units (`--json`) |
| `llm-bot serve` | runs the bot here without a container |
| `llm-bot uninstall` | nothing to disable; `--purge` deletes the config |

## Configuration

`serve` and the other commands read `~/.config/llm-bot/bot.env`, then `secrets.env` beside it, then the environment. `LLM_BOT_HOME` moves the folder, `LLM_BOT_CONFIG` names the file. The containers read the file their unit names (`bot.env`), and `compose.yaml` reads `.env`.

### Engines

| Job | Endpoint and key | Model |
|---|---|---|
| Chat and tools | `LOCAL_BASE_URL` (your server, no key) or `CHAT_BASE_URL` + `CHAT_API_KEY` | `CHAT_MODEL` (required) |
| Images | `IMAGE_BASE_URL` + `IMAGE_API_KEY` (OpenAI `/images/generations` and `/images/edits`) | `IMAGE_MODEL` (empty = off) |
| Voice notes | `TRANSCRIBE_BASE_URL` (`/audio/transcriptions`), and/or `AUDIO_BASE_URL` + `AUDIO_API_KEY` (chat with audio input) | `TRANSCRIBE_MODEL` |

`OPENROUTER_API_KEY` is a shortcut: whatever has no address of its own goes to [OpenRouter](https://openrouter.ai), with its routing, cost report and Image API.

A command line agent cannot be the chat engine: the bot needs OpenAI-style tool calls, and it reads messages from other people, which should never reach an agent that has tools on your machine.

Upgrading from a version with built-in models: set `CHAT_MODEL`, and `IMAGE_MODEL` and `TRANSCRIBE_MODEL` if you use images and voice notes, before updating.

### Running on a local model

Point `LOCAL_BASE_URL` at any OpenAI-compatible server to keep chat and tool use on your own machine:

```bash
LOCAL_BASE_URL=http://my-host.tailnet-name.ts.net:8089/v1   # llama-swap, llama-server, vLLM, Ollama…
CHAT_MODEL=qwen3.8                                          # whatever the server serves; a llama-swap selector (strategy: warm) answers with whichever target is loaded
IMAGE_MODEL=                                                # empty: a text server has no /images endpoint
TRANSCRIBE_MODEL=                                           # empty: it ignores audio input too
OPENROUTER_API_KEY=
```

The model must support tool calls, which is what the bot drives its history, image and spend tools with. With `IMAGE_MODEL` or `TRANSCRIBE_MODEL` empty the bot stops offering that capability and says so when asked, rather than promising something it cannot do. Keep `OPENROUTER_API_KEY` and the two models set to keep images and voice notes while chat stays local. Reasoning is switched off for a local model (`enable_thinking: false`), which cuts an answer from 7-14 s to 2-4 s on Qwen3.8; a model whose template ignores that option is unaffected.

### All variables

| Variable | Default | Description |
|---|---|---|
| `SIGNAL_SERVICE` | required | signal-cli-rest-api address, e.g. `127.0.0.1:8080` |
| `PHONE_NUMBER` | required | The bot's number |
| `OPENROUTER_API_KEY` | none | Serves whatever has no address of its own, on OpenRouter |
| `CHAT_BASE_URL`, `CHAT_API_KEY` | none | A hosted OpenAI-compatible chat endpoint |
| `IMAGE_BASE_URL`, `IMAGE_API_KEY`, `AUDIO_BASE_URL`, `AUDIO_API_KEY` | none | Endpoints for images and audio input |
| `TRANSCRIBE_API_KEY`, `TRANSCRIBE_SERVER_MODEL` | none | Key and model name of a hosted `TRANSCRIBE_BASE_URL` server |
| `LOCAL_BASE_URL` | none | OpenAI-compatible chat endpoint, e.g. `http://127.0.0.1:8089/v1`. Set = chat runs locally, no key needed |
| `BOT_NAME` | `Bot` | The bot's name; saying it in a message addresses the bot |
| `BOT_ALIASES` | none | Other names that address the bot, comma-separated |
| `CHAT_MODEL` | required | Chat model: a name your endpoint knows (a llama-swap selector works). `OPENROUTER_MODEL` is still read as the older name |
| `OPENROUTER_FALLBACK`, `FALLBACK_MODEL` | `false`, empty | When `LOCAL_BASE_URL` is unavailable (GPU paused or server error/down) and `OPENROUTER_API_KEY` is set, fail over across all chats to this OpenRouter model (e.g. `meta/muse-ember-1.1`) instead of pausing. Deploy and changelog notes use it too; without it they wait while the GPU is busy (the admin page flags a note waiting half an hour or more) instead of calling the local model |
| `IMAGE_MODEL` | empty | Image model. Empty = image generation off |
| `TRANSCRIBE_MODEL` | empty | Audio-input model for voice notes. Empty = transcription off (unless `TRANSCRIBE_BASE_URL` is set) |
| `TRANSCRIBE_BASE_URL` | empty | Local speech-to-text server (OpenAI `/audio/transcriptions`, e.g. NeMo Parakeet): voice notes go there first, free and on your machine; `TRANSCRIBE_MODEL` is then only the fallback. Notes over 90 s go in pieces cut on pauses |
| `TRANSCRIBE_RETRY_URL`, `TRANSCRIBE_LANGUAGE` | empty | A second local speech server that takes a language (e.g. Nemotron with `fr`), asked again when the first text comes out in another alphabet |
| `ALLOWED_GROUPS` | all | Group ids (or names) the bot listens to, comma-separated. Prefer the id (`group.…`, from `GET /v1/groups/<number>`): a name is resolved once at startup, so after a rename the bot would ignore the group from its next restart |
| `ALLOWED_NUMBERS` | all | Numbers, or Signal ids (for people who hide their number), allowed to write to it in private. When empty and `ALLOWED_GROUPS` is set, only the owner and the members of those groups can write in private |
| `OWNER_NUMBER` | none | Your number: the only one who can `/clear`, and who gets a private message on every restart saying which model it came back on |
| `ANNOUNCE_STARTUP` | `true` | Announce every restart in private to `OWNER_NUMBER` |
| `RATE_LIMIT_PER_HOUR` | `20` | Requests per person per hour (0 = unlimited) |
| `IMAGES_PER_DAY` | `10` | Images per person per day |
| `CONTEXT_MESSAGES` | `30` | Recent messages given to the model with every request |
| `MAX_OUTPUT_TOKENS` | `1000` | Reply budget, doubled once if the reply is cut |
| `TIMEZONE` | `Europe/Paris` | For the times shown to the model |
| `DATA_DIR` | `data` | SQLite database and attachments |
| `DESCRIBE_IMAGES` | `false` | Describe every incoming image with the chat model (one vision call each, up to 4 per album), so summaries and search cover photos. Local model: one that reads images, and only while it is already loaded |
| `LATE_REPLY_MINUTES` | `10` | A message delivered this long after Signal's server got it (the bot was off) is stored, not answered. 0 = answer anyway |
| `ADMIN_TOKEN` | empty | Password of the admin page; the page is off without it |
| `ADMIN_AUTH` | empty | `off`: the admin page needs no password (and starts without `ADMIN_TOKEN`); only on a private network you alone use, such as your own tailnet |
| `ADMIN_FRAME_ANCESTORS` | empty | Origins allowed to show the admin page in a frame, space separated. Framed by one of them, the page hides its own name and theme button and takes the theme it is sent (`{"hub": "theme", "theme": "light" \| "dark" \| null}` after it posts `{"hub": "ready"}`) |
| `ADMIN_PORT` / `ADMIN_HOST` | `8090` / `127.0.0.1` | Where the admin page listens (in Docker, compose sets the host; `ADMIN_BIND` picks the address on the machine) |
| `DISABLED_TOOLS` | empty | Tools switched off, comma separated (the admin page edits this) |
| `WEB_TOOLS` | `true` | Offer the free tools: web search, reading a link, weather, time in another timezone, calculator |
| `KLIPY_API_KEY` | empty | Free key from [partner.klipy.com](https://partner.klipy.com): turns on `send_gif`, reaction GIFs (empty = off) |
| `GPU_PAUSE` | `true` | While the GPU serves something other than a language model (a borrowed RTX, a render, a face swap), the bot does not call the model: every message addressed to it gets the pause message (`msg_gpu_pause`), and when the GPU is free again it says `msg_gpu_back` once in the chats it had paused in. Both messages and this switch are on the admin page |
| `GPU_BUSY_URL` | empty | Where the bot asks whether the GPU is busy (JSON `{"busy": true\|false}`, polled every 10 s, 2 identical answers to change state). Empty = never paused. |
| `LOCAL_ALSO_MODELS` | empty | Other models of the local llama-swap the bot may use when one of them is already loaded and `CHAT_MODEL` is not, instead of making llama-swap swap the GPU (e.g. `qwen3.8-27b-ablit` while another program uses it) |
| `EMBED_MODEL`, `EMBED_BASE_URL` | empty | An embedding model (e.g. `embeddinggemma-2` on llama-swap; base URL defaults to `LOCAL_BASE_URL`): turns on `rank_members`, which answers "who is the most X" from what each member's messages mean, as a share of their messages, so the one who writes most does not win. Embeddings are kept in the database |
| `CHANGELOG_REPO` | empty | A GitHub repository (`owner/name`, public): every ticket closed as done is announced in the groups with its link, as a satirical patch note in the bot's voice, within 10 minutes. Empty = off |
| `CHANGELOG_CHATS` | the groups where the bot spoke in the last 30 days | Chats that get the patch notes, comma-separated |
| `DEPLOY_FEEDS` | empty | Deploy updates and project groups: `Group: owner/repo, owner/repo` entries separated by `;` (one per line on the admin page; the first repository is the group's primary default). Linked Signal groups run in project mode (sober tone, GitHub issue/PR/CI tools, no fun-group faces or memes). After each successful run of a repository's `deploy*` workflow on `main` (prod) or `develop` (test), the bot tells that group what changed since the previous deploy, in plain French, within 3 minutes (a repository with no `deploy*` workflow falls back to tracking commits on `main`/`master`). Add `(satire)` to an entry for the bot's own voice. A prod deploy of what was already told in test is said in one or two lines; a deploy of docs, tests or CI alone is not told. Those groups never get the satirical ticket changelog. A workflow whose file name says `staging`, `test` or `preview` counts as a test deploy whatever its branch. Add `(whatsapp)` for a WhatsApp chat of that exact name instead: deploy notes go there and the bot reads it and answers when called (see `WHATSAPP_CDP`) |
| `PROJECT_ISSUE_ACCESS` | `members` | Who can create or comment GitHub issues in project groups: `members` (owner and group members), `owner`, or `off` (also editable on the admin page) |
| `WHATSAPP_CDP` | `http://127.0.0.1:9222` | For `(whatsapp)` feeds: the DevTools port of ZapZap (WhatsApp Web, `QTWEBENGINE_REMOTE_DEBUGGING`) on the same machine, reached through `Network=host`. Notes and replies go out from the WhatsApp account open there, and the bot reads the group from its store without marking it read. The bot never starts ZapZap: closed or logged out, the note waits and goes at a later look (10 at most) and new messages are read when it is back; a draft being typed in that chat makes a note wait |
| `WHATSAPP_ACCOUNT` | empty | The WhatsApp account that posts those notes, by phone number, when ZapZap has several open (one page per account; a hidden one is driven too). Empty = the first page |
| `GITHUB_TOKEN` | empty | Reads and writes the repositories of `DEPLOY_FEEDS`: a fine-grained token (`Actions` and `Contents` read for deploy notes; add `Issues` R/W and `Pull requests` read for project tools), or `owner=token,owner=token` when repositories belong to several owners |
| `KUMA_PUSH_URL` | empty | An [Uptime Kuma](https://github.com/louislam/uptime-kuma) push URL, called every minute with the state of signal-cli |
| `ATTACHMENT_RETENTION_DAYS` | `30` | Attachments older than this are deleted at startup |

Indicative costs (OpenRouter, October 2026): a request with DeepSeek V4.1 Flash ≈ $0.0001 (the cheapest provider is picked), a one-minute voice note ≈ $0.001, an image or an edit with Muse Image $0.010. A local chat model costs nothing and its requests are reported at $0.

### Admin page

A web page to change the bot's settings without editing `.env`: the provider (a local server or OpenRouter) and its models and keys, which tools the bot may use (each one can be switched off, and tried from the page), the Signal account, the bot's names, the groups it answers in, its limits. It also shows where the bot stands: model, Signal connection, messages stored, cost over 24 h and 30 days.

It is **off unless `ADMIN_TOKEN` is set** in `.env`; that value is the password. Then open `http://127.0.0.1:8090` on the host. To reach it from your other devices, set `ADMIN_BIND` in `.env` to the host's Tailscale address (the compose file publishes the page on that address only). The page speaks plain HTTP, so keep it on localhost or a private network, never on the open internet.

- **What applies at once, and what needs a restart.** Every field says which. Provider, models, keys, tools, names, limits and the timezone apply on save. The phone number, the allowed groups and people, the startup message and the attachment retention apply at the next start; the page then says a restart is pending. Its "Restart" button stops the bot the way a deploy does (answers in progress are finished first), and Docker brings it back.
- **Where it is saved.** In the bot's own database (`data/bot.sqlite3`), over the `.env`: a value saved from the page wins at every start until you reset it from the page ("Reset to .env"). The page shows which values come from where. `ADMIN_TOKEN`, `ADMIN_HOST`, `ADMIN_PORT` and the Signal service address stay in `.env` and cannot be changed from the page.
- **Secrets.** Keys are stored in that database in clear, like in `.env`, and are never sent back to the browser: the page only says whether one is set and its last four characters. An empty key box keeps the saved key; deleting a key is its own button.
- **Safety.** Sign-in is a session cookie (`HttpOnly`, `SameSite=Strict`); five wrong passwords lock the address for a minute; changes need a header a foreign website cannot send; the page has a strict content policy.
- **Signal account.** The page checks that signal-cli answers and that the number is registered, and can show the QR code to link a device. The page starts even when signal-cli is down, so it can be used to fix the account.

### Server and auto-deploy

On a PC with Podman instead of Docker (systemd user units, like the rest of the machine's services), follow `deploy/local/README.md`: Quadlet units, a timer that applies every push to `main` with an automatic rollback, and the admin page over HTTPS on port 8450 (`tailscale serve`).

`compose.yaml` runs signal-cli-rest-api and the bot. It expects an existing `signal-data` volume (`docker volume create signal-data`, or the one from step 2 after stopping that container), then `docker compose up -d`; the bot's data stays in `data/`. Set `SIGNAL_BIND` in `.env` to the address the link page should listen on (default `127.0.0.1`), then link the account at `http://<SIGNAL_BIND>:8086/v1/qrcodelink?device_name=bot`.

To deploy every push to `main`, add `deploy/autodeploy.sh` to the server's crontab:

```
*/5 * * * * /path/to/llm-bot/deploy/autodeploy.sh >> /path/to/llm-bot/deploy/autodeploy.log 2>&1
```

It fast-forwards to `origin/main` and rebuilds the bot; if the new version does not stay up for 30 seconds it goes back to the previous commit and skips the broken one until `main` moves again.

## Scope

- Owns: the bot in your Signal groups and private chats, its message history, reminders, spend report and admin page.
- Does not: register the Signal number (you link it in signal-cli-rest-api) or run a language model itself. On WhatsApp it only acts in the `(whatsapp)` project chats: reads them and posts deploy notes, notes and replies there.

## Works with

- Works with a local OpenAI-compatible server if `LOCAL_BASE_URL` is set. Without it, chat needs `CHAT_BASE_URL` or an OpenRouter key.
- Works with a local speech server if `TRANSCRIBE_BASE_URL` is set. Without it, voice notes go to `TRANSCRIBE_MODEL` on the audio engine, or are not transcribed if that is empty.
- Works with a GPU status URL (`GPU_BUSY_URL`) and an Uptime Kuma push URL if set. Without them, the bot never pauses and pushes no status.
- Works with ZapZap (WhatsApp Web) for `(whatsapp)` feeds. Closed or logged out, deploy notes wait and are tried again a limited number of times; messages posted meanwhile are read when ZapZap is back (old requests are not answered, see `LATE_REPLY_MINUTES`).

## Data sources

External pages checked 2026-12-24.

- Signal messages and attachments: [signal-cli](https://github.com/AsamK/signal-cli) through signal-cli-rest-api. signal-cli describes itself as unofficial, and no official Signal bot API was found. [Signal's terms](https://signal.org/legal/) forbid auto-messaging and bulk messaging and allow Signal to suspend an account: use a number you can afford to lose.
- History, photos, reminders, settings: local SQLite database and files.
- Models: the endpoints you configure (for OpenRouter, its [API](https://openrouter.ai/docs/quickstart)).
- Deploys, app releases and closed tickets: [GitHub REST API](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api). App releases are read from workflow runs, not from the stores.
- Web search: the [`ddgs`](https://pypi.org/project/ddgs/) package, unofficial. No official DuckDuckGo API for full web results was found.
- Web pages: fetched over HTTP when someone sends a link.
- Weather: [Open-Meteo API](https://open-meteo.com/en/terms), free for non-commercial use only.
- GIFs: [Klipy API](https://docs.klipy.com/) with your key (100 requests per hour while the key is in testing).
- Meme templates and images: [memegen.link API](https://api.memegen.link/docs/), called without a key.
- WhatsApp posting and reading (optional, off by default): WhatsApp Web driven inside ZapZap for the `(whatsapp)` project chats. The official [Groups API](https://developers.facebook.com/docs/whatsapp/cloud-api/groups) requires an Official Business Account and caps a group at 8 participants, and its docs do not say whether it can post to a group it did not create. The [WhatsApp terms](https://www.whatsapp.com/legal/terms-of-service) forbid auto-messaging, and the account can be suspended or banned.

## How it works

- Every message of every allowed chat goes into SQLite (`data/bot.sqlite3`) with its Signal identity (author, timestamp, replied-to message). Names come from Signal profiles, never numbers. History survives restarts.
- Nothing is lost while the bot is off (deploy, restart, crash) as long as signal-cli-rest-api runs with `JSON_RPC_RECEIVE_MODE=manual` (0.102 or newer, see `deploy/local/signal-rest.container`): signal-cli only fetches messages from Signal while the bot listens, so they wait on Signal's servers and arrive when it is back. Those that arrive more than `LATE_REPLY_MINUTES` late are stored and searchable but not answered. With the default mode (`on-start`), a message received while the bot is not connected is dropped.
- Voice notes are converted with ffmpeg and transcribed on arrival; the text is stored with a 🎤 prefix. Images are kept in `data/attachments/` so they can be edited later; view-once media is not kept.
- When the bot is addressed, the model receives: the last `CONTEXT_MESSAGES` messages with times and names, the reply chain with the bot as user/assistant turns, the message replied to as `[TARGET]`, the attached images, and its tools: `get_history` (more or older messages), `generate_image` (prompt, format, `img1`, `img2`… identifiers of images seen in the conversation as references, `people` whose saved photo is the reference for their face, and `top_text`/`bottom_text` captions drawn in code with the bundled Anton font, since an image model misspells the text it draws), `get_spend`, and, unless `WEB_TOOLS=false`, six free ones that need no account: `web_search` (DuckDuckGo through the `ddgs` package, unofficial so it can be rate limited), `read_page` (public http(s) pages only: localhost, private and link-local addresses are refused, redirects are re-checked), `get_weather` ([Open-Meteo](https://open-meteo.com), free for non-commercial use), `get_time`, `calculate` (arithmetic only, no code is evaluated, results are size-bounded) and `pick_random`, plus `make_meme` (a captioned classic template from [memegen.link](https://memegen.link), no key, one per reply, off with `WEB_TOOLS=false`; the captions are checked before generating: as many lines as the template takes, 60 characters each, about the subject of the request and not a replay of its own last jokes, so nothing is silently dropped and the meme stays on topic). Independently of `WEB_TOOLS`, the bot has `search_messages` (every word must match, accents and case ignored, never past a `/clear`), `remind` and `list_reminders` (reminders are stored in the database, checked every 15 s, at most 20 waiting per chat and a year ahead; one that came due while the bot was off is posted at the next start with an apology; a reminder that cannot be posted is retried with growing pauses for about an hour, then marked failed, dropped from the waiting list and reported to the owner; the posted reminder is stored as a bot message, so replying to it reaches the bot). With `KLIPY_API_KEY` it also gets `send_gif`, one animated GIF per reply from [Klipy](https://klipy.com) (the Tenor API closed on 30 June 2026); the GIF is sent as is, so it stays animated, and it does not use the daily image allowance. Models are set in `.env` or on the admin page. It can call tools up to five times before answering. `generate_image` is only offered when an image model is configured, so a bot without one says so instead of promising a picture.
- Photos of people (owner only): `remember_face` copies the photo to `data/people/` (outside `data/attachments/`, so the retention and a deleted message leave it alone) and keys it to the person's Signal id when the name designates one person the bot saw write, in any chat, else to the name. In the owner's private chat the model is told the people of every group, and gets `send_to_group`: the reply's image goes to the named group, or the only group, or the only group where the people in the image write; the owner gets a few words in private. Both are on the admin page's tool switches. The admin page's People section lists everyone the bot saw write in a group, with their nicknames and groups, and adds, replaces or removes their photo (resized to 1024 px in the browser). "Add a character" adds someone who is not a member (a celebrity, a pet, a running joke) with a name, other names and a photo: the bot finds them by any of those names in a request. Photos go to the image model (OpenRouter) like any photo the bot edits.
- Replies cut by the token limit are retried once with a bigger budget. Model errors are reported in the chat. Rate limits are per person: a request is counted before the model is called (so failed requests count), one request per person runs at a time, and of the requests a person sends in a chat while one of theirs is being answered only the last waits (the ones it replaced go to the model with it, so a burst costs one answer and nothing asked is lost), and "Slow down" is said once per window. The fixed messages the bot posts itself (loading notice, waiting in line, rate limit, /clear, errors, restart, late reminder) can be reworded on the admin page, Behavior tab. The image limit is also given to the model so it refuses politely. A message its author deletes for everyone is removed from the history and its files are deleted. A local model serves one request at a time: calls take turns by priority (the call of the earliest request first, image descriptions last), a 503 while it starts is retried once, a request with 3 or more requests before it is told how many at once, and otherwise the group is told once if nothing has come after 20 s.
- Messages typed from the bot's own phone are recognised and never answered, except when they call the bot by name in a group.
- On every start the bot says "I restarted, beep-boop, I am model X locally" in private to `OWNER_NUMBER` only, never in groups. On OpenRouter `X` is the model that really answers a one-token probe; if it does not answer in time the configured name is used, and the announcement still goes out. A local model is announced by its configured name without any request, so llama-swap does not load it at boot: it loads on the first real message. Set `ANNOUNCE_STARTUP=false` to silence it.
- `OWNER_NUMBER` can type `/clear` in a chat to reset its context: nothing said before is shown to the model any more, and `get_history` cannot reach past it either, so the bot stops being biased by an old conversation. It is per chat (a `/clear` in one group leaves the others alone), it survives restarts, and it deletes nothing: the messages stay in SQLite, so cost and history are intact and the floor can be moved again with another `/clear`. The bot confirms in the chat so it is visible that the command took.

## Layout

```
bot.py                  entry point
llmbot/
  config.py             settings from the environment
  store.py              SQLite: messages, usage, settings
  openrouter.py         chat with tools (OpenRouter or a local server), audio input, image generation (httpx)
  media.py              attachments on disk, ffmpeg conversions
  agent.py              tools and the model loop
  webtools.py           the free tools: search, read a page, weather, time, calculator, dice, GIF
  admin.py              the admin page's server (stdlib, own thread) and its API
  reminders.py          setting reminders and posting them when due
  faces.py              photos of people, meme captions drawn on an image (Pillow, fonts/Anton, OFL)
  runtime_config.py     which settings the page can change, validation, how they are saved
  static/admin.html     the admin page itself (one file, no build step)
  handler.py            the Signal handler: record, addressing, reply
  deploys.py            deploy and app release notes from GitHub workflows
  github_tools.py       project group GitHub tools: list/search/create/comment issues, PR/CI status
  changelog.py          a patch note for each closed ticket of a repository
  whatsapp.py           WhatsApp Web through ZapZap's DevTools protocol: deploy notes, reading a chat
  whatsapp_chat.py      two-way WhatsApp project chats: polls new messages, feeds the handler, replies
  checks.py             checks on a reply in code (addressee, language, length), one retry
  stats.py              per member counts, computed in code
  meaning.py            ranks members against a trait with embeddings
  gpu_pause.py          pauses while the GPU is busy with something else
  context.py            how messages are shown to the model
  prompts.py            shared prompt pieces
  personas.py           custom personas from prompts_custom.py
  syncflag.py           tells the bot's own (sync) messages apart
  startup.py            the restart announcement: which model it came back on
tests/                  pytest, with signal-cli-rest-api and OpenRouter stubbed
```

## Tests

```bash
uv sync && uv run pytest -q
```

signal-cli-rest-api, OpenRouter and the GitHub API are stubbed, so no account, key or network is needed. The deploy script has its own tests against throwaway git repositories and fake `podman` and `systemctl`. GitHub Actions runs the suite on every push.

## Design choices

- **SQLite holds the whole history.** The model receives a short window and asks for more through tools, which keeps a request small on any chat length.
- **Code does what models get wrong.** Arithmetic, random draws, counting words per member, reply length and meme captions are computed or drawn in Python.
- **The admin page is stdlib `http.server` and one HTML file.** No web framework and no build step, at the price of a single password and plain HTTP.
- **One bot process, one machine.** A local model serves one request at a time, so calls are queued by priority.

## Known limits

- Needs a phone number of its own and a running signal-cli-rest-api.
- Some built-in texts are French: the GPU pause messages and the deploy notes. The reply checks and length requests cover French and English only.
- Web search goes through the unofficial `ddgs` package and can be rate limited.
- API keys saved from the admin page are stored unencrypted in the SQLite database. The page speaks plain HTTP.
- With signal-cli-rest-api in its default receive mode, messages sent while the bot is offline are lost.

## License

MIT, see [LICENSE](LICENSE). The bundled Anton font has its own license in `llmbot/fonts/OFL.txt`.
