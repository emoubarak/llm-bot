# Run the bot on a PC with Podman (Quadlet)

`systemd --user` runs the containers, and they come back after a reboot (`loginctl enable-linger`).

    mkdir -p ~/.config/containers/systemd ~/.local/share/llm-bot ~/.config/llm-bot
    chmod 700 ~/.config/llm-bot
    git clone https://github.com/mahdidaemon/llm-bot.git ~/.local/share/llm-bot/src   # the running copy
    cd ~/.local/share/llm-bot/src
    cp deploy/local/*.container ~/.config/containers/systemd/
    cp deploy/local/llm-bot-update.* ~/.config/systemd/user/
    # settings: a plain .env file (see .env.example), never in the repository
    install -D -m 600 /path/to/bot.env ~/.config/llm-bot/bot.env
    systemctl --user daemon-reload
    deploy/local/update.sh      # builds the image
    systemctl --user enable --now signal-rest.service llm-bot.service llm-bot-update.timer
    tailscale serve --bg --https=8450 http://127.0.0.1:8450    # optional: the admin page over HTTPS on your tailnet

## Moving the settings file

The unit reads `~/.config/llm-bot/bot.env`. On an older install that kept it elsewhere, run once after updating:

    mkdir -p ~/.config/llm-bot && chmod 700 ~/.config/llm-bot
    mv <old location>/bot.env ~/.config/llm-bot/bot.env
    ln -s ~/.config/llm-bot/bot.env <old location>/bot.env   # a rollback to the old version still finds it
    cp deploy/local/*.container ~/.config/containers/systemd/   # the installed copy of the unit
    systemctl --user daemon-reload
    # at the next timer run: journalctl --user -u llm-bot-update -n 20, then systemctl --user status llm-bot

## Day to day

- Logs: `podman logs -f llm-bot`. State: `systemctl --user status llm-bot signal-rest`.
- Admin page: `https://<host>.<tailnet>.ts.net:8450` (password: `ADMIN_TOKEN` in `bot.env`).
- Backup: `podman volume export signal-data > signal-data.tar` (the linked Signal account) and `llm-bot-data`
  (the bot's database). Without `signal-data`, the device has to be linked again.
- The timer applies every push to `main`, with an automatic rollback (see `update.sh`). If the new unit asks for a
  settings file that is missing, the bot is left as it is, the commands to run are written to
  `journalctl --user -u llm-bot-update`, and it retries every 5 minutes.
  `signal-rest` is restarted only when its unit changed; if it stops answering, the rollback restores it too.
