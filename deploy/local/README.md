# Run the bot on a PC with Podman (Quadlet)

`systemd --user` runs the containers, and they come back after a reboot (`loginctl enable-linger`).

    mkdir -p ~/.config/containers/systemd ~/.local/share/signal-bot ~/.config/signal-bot
    chmod 700 ~/.config/signal-bot
    git clone https://github.com/emoubarak/signal-bot.git ~/.local/share/signal-bot/src   # the running copy
    cd ~/.local/share/signal-bot/src
    cp deploy/local/*.container ~/.config/containers/systemd/
    cp deploy/local/signal-bot-update.* ~/.config/systemd/user/
    # settings: a plain .env file (see .env.example), never in the repository
    install -D -m 600 /path/to/bot.env ~/.config/signal-bot/bot.env
    systemctl --user daemon-reload
    deploy/local/update.sh      # builds the image
    systemctl --user enable --now signal-rest.service signal-bot.service signal-bot-update.timer
    tailscale serve --bg --https=8450 http://127.0.0.1:8450    # optional: the admin page over HTTPS on your tailnet

## Moving the settings file

The unit reads `~/.config/signal-bot/bot.env`. On an older install that kept it elsewhere, run once after updating:

    mkdir -p ~/.config/signal-bot && chmod 700 ~/.config/signal-bot
    mv <old location>/bot.env ~/.config/signal-bot/bot.env
    ln -s ~/.config/signal-bot/bot.env <old location>/bot.env   # a rollback to the old version still finds it
    cp deploy/local/*.container ~/.config/containers/systemd/   # the installed copy of the unit
    systemctl --user daemon-reload
    # at the next timer run: journalctl --user -u signal-bot-update -n 20, then systemctl --user status signal-bot

## Day to day

- Logs: `podman logs -f signal-bot`. State: `systemctl --user status signal-bot signal-rest`.
- Admin page: `https://<host>.<tailnet>.ts.net:8450` (password: `ADMIN_TOKEN` in `bot.env`).
- Backup: `podman volume export signal-data > signal-data.tar` (the linked Signal account) and `signal-bot-data`
  (the bot's database). Without `signal-data`, the device has to be linked again.
- The timer applies every push to `main`, with an automatic rollback (see `update.sh`). If the new unit asks for a
  settings file that is missing, the bot is left as it is, the commands to run are written to
  `journalctl --user -u signal-bot-update`, and it retries every 5 minutes.
  `signal-rest` is restarted only when its unit changed; if it stops answering, the rollback restores it too.
