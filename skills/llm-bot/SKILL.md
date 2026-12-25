---
name: llm-bot
description: Set up, check and diagnose llm-bot, a language-model bot for Signal groups that also posts WhatsApp deploy notes. Use when asked to install it, change which model or provider serves chat, images or voice notes, or find out why it does not answer.
---

# llm-bot

`llm-bot --help` is the reference. Never print the config file: `llm-bot config` hides secrets.

| Need | Command |
|---|---|
| Check the settings | `llm-bot doctor --json` |
| See them, secrets hidden | `llm-bot config` |
| Are the containers up | `llm-bot status --json` |
| First setup | `llm-bot install`, edit the file, then `deploy/local/README.md` |

Engines: chat `LOCAL_BASE_URL` or `CHAT_BASE_URL` + `CHAT_API_KEY` with `CHAT_MODEL`; images `IMAGE_BASE_URL` with
`IMAGE_MODEL`; voice notes `TRANSCRIBE_BASE_URL` or `AUDIO_BASE_URL` with `TRANSCRIBE_MODEL`. See the README.
The bot posts to real groups: do not send test messages without the owner's go.
