# Faire tourner le bot sur un PC avec Podman (Quadlet)

Même méthode que Kuma : `systemd --user` pilote les conteneurs, ils redémarrent seuls au boot (`loginctl enable-linger`).

    mkdir -p ~/.config/containers/systemd ~/.local/share/signal-bot ~/.config/signal-bot
    chmod 700 ~/.config/signal-bot
    git clone git@github.com:emoubarak/signal-bot.git ~/.local/share/signal-bot/src   # la copie qui tourne
    cp deploy/local/*.container ~/.config/containers/systemd/
    cp deploy/local/signal-bot-update.* ~/.config/systemd/user/
    # les réglages : un fichier .env classique (voir .env.example), jamais dans le dépôt
    install -D -m 600 /chemin/vers/bot.env ~/.config/signal-bot/bot.env
    systemctl --user daemon-reload
    ~/.local/share/signal-bot/src/deploy/local/update.sh      # construit l'image
    systemctl --user enable --now signal-rest.service signal-bot.service signal-bot-update.timer
    tailscale serve --bg --https=8450 http://127.0.0.1:8450    # la page d'administration en HTTPS sur le tailnet

## Migration de l'emplacement du fichier de réglages

L'unité lit désormais `~/.config/signal-bot/bot.env` (emplacement générique, indépendant du dossier de travail).
Sur un déploiement déjà en place, à faire une fois, après la mise à jour du dépôt :

    mkdir -p ~/.config/signal-bot && chmod 700 ~/.config/signal-bot
    mv <ancien emplacement>/bot.env ~/.config/signal-bot/bot.env
    ln -s ~/.config/signal-bot/bot.env <ancien emplacement>/bot.env   # un retour à l'ancienne version le retrouve
    cp deploy/local/*.container ~/.config/containers/systemd/   # la copie installée de l'unité
    systemctl --user daemon-reload
    # au prochain passage du minuteur : journalctl --user -u signal-bot-update -n 20 puis systemctl --user status signal-bot

- Journaux : `podman logs -f signal-bot` ; état : `systemctl --user status signal-bot signal-rest`.
- Page d'administration : `https://<machine>.<tailnet>.ts.net:8450` (mot de passe : `ADMIN_TOKEN` de `bot.env`).
- Sauvegarde : `podman volume export signal-data > signal-data.tar` (le compte Signal lié) et `signal-bot-data`
  (la base du bot). Sans `signal-data`, il faut relier l'appareil.
- Le minuteur applique chaque push sur `main` (voir `update.sh` : retour arrière automatique). Si la nouvelle unité demande un
  fichier de réglages absent, il ne touche pas au bot, écrit les commandes à lancer dans
  `journalctl --user -u signal-bot-update` et réessaie toutes les 5 minutes.
  `signal-rest` n'est redémarré que si son unité a changé ; s'il ne répond plus, le retour arrière le remet aussi.
