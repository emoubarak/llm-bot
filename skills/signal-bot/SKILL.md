---
name: signal-bot
description: Set up, check and diagnose signal-bot, a language-model bot for Signal groups. Use when asked to install it, change which model or provider serves chat, images or voice notes, or find out why it does not answer.
---

# signal-bot

`signal-bot --help` is the reference. Never print the config file: `signal-bot config` hides secrets.

| Need | Command |
|---|---|
| Check the settings | `signal-bot doctor --json` |
| See them, secrets hidden | `signal-bot config` |
| Are the containers up | `signal-bot status --json` |
| First setup | `signal-bot install`, edit the file, then `deploy/local/README.md` |

Engines: chat `LOCAL_BASE_URL` or `CHAT_BASE_URL` + `CHAT_API_KEY` with `CHAT_MODEL`; images `IMAGE_BASE_URL` with
`IMAGE_MODEL`; voice notes `TRANSCRIBE_BASE_URL` or `AUDIO_BASE_URL` with `TRANSCRIBE_MODEL`. See the README.
The bot posts to real groups: do not send test messages without the owner's go.
