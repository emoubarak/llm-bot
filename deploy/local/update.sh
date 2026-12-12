#!/bin/bash
# Mise à jour de la copie qui tourne sur ce PC : quand origin/main a bougé, tire, reconstruit l'image et
# redémarre le bot. Si la nouvelle version ne reste pas démarrée 30 s, revient à la précédente et ignore la
# cassée jusqu'au prochain commit. Équivalent de deploy/autodeploy.sh (Docker, serveur) pour Podman + Quadlet.
# Avant de toucher au bot, vérifie que le fichier de réglages demandé par la nouvelle unité existe (ticket #30).
# Lancée par signal-bot-update.timer ; la copie est un clone à part (~/.local/share/signal-bot/src), pour ne pas
# se battre avec le dossier de travail.
set -u
SRC="${SIGNAL_BOT_SRC:-$HOME/.local/share/signal-bot/src}"
cd "$SRC" || exit 1
exec 9>"${SIGNAL_BOT_LOCK:-/tmp/signal-bot-update.lock}"
flock -n 9 || exit 0
log() { echo "$(date -Is) $*"; }
UNIT=deploy/local/signal-bot.container
INSTALLED="$HOME/.config/containers/systemd/signal-bot.container"

# L'unité que systemd lira une fois le dépôt sur le commit $1 : celle du commit, sauf si l'unité installée est une copie.
unit_at() {
  if [ -e "$INSTALLED" ] && ! [ "$INSTALLED" -ef "$UNIT" ]; then cat "$INSTALLED"; else git show "$1:$UNIT"; fi
}
# Ses fichiers de réglages obligatoires (« EnvironmentFile=-… » est facultatif).
env_files() { unit_at "$1" | sed -n 's/^EnvironmentFile=\([^-].*\)$/\1/p' | sed "s|%h|$HOME|g"; }

# Redémarre le bot sur l'unité du dépôt et dit s'il tient 30 s. Sans daemon-reload, systemd garde l'ancienne unité
# jusqu'à un rechargement sans rapport, et la panne tombe sur un déploiement suivant (11/12/2026).
restart_and_check() {
  systemctl --user daemon-reload
  systemctl --user reset-failed signal-bot.service 2>/dev/null   # remet aussi NRestarts à zéro
  systemctl --user restart signal-bot.service
  sleep "${SIGNAL_BOT_WAIT:-30}"
  [ "$(systemctl --user is-active signal-bot.service)" = "active" ] &&
    [ "$(systemctl --user show -p NRestarts --value signal-bot.service)" = "0" ]
}

git fetch -q origin main || { log "fetch failed"; exit 1; }
old=$(git rev-parse HEAD)
new=$(git rev-parse origin/main)
first=0
podman image exists localhost/signal-bot:latest || first=1
[ "$old" = "$new" ] && [ "$first" = 0 ] && exit 0
[ "$new" = "$(cat .failed 2>/dev/null)" ] && exit 0

# Avant le merge, et sans .failed : le passage suivant réessaie, et déploie dès que le fichier est en place.
# « settings file missing » est lu par l'alerte téléphone (notify-failure) : ne pas changer ces mots.
missing=0
while IFS= read -r file; do
  [ -r "$file" ] && continue
  missing=1
  log "settings file missing, ${new:0:7} not deployed, the bot keeps running on ${old:0:7}. Needed: $file"
  from=$(env_files "$old" | head -1)
  [ -r "$from" ] || from="<current bot.env>"
  # Déplacer et laisser un lien : un retour à l'ancienne version retrouve son fichier.
  echo "Run: mkdir -p -m 700 '$(dirname "$file")'"
  echo "Run: mv '$from' '$file' && ln -s '$file' '$from'"
done < <(env_files "$new")
[ "$missing" = 0 ] || exit 1

log "deploy ${old:0:7} -> ${new:0:7}"
git merge -q --ff-only origin/main || { log "fast-forward impossible"; exit 1; }
podman build -q -t localhost/signal-bot:new . >/dev/null || {
  log "build failed, staying on ${old:0:7}"; git reset -q --hard "$old"; echo "$new" > .failed; exit 1; }
podman tag localhost/signal-bot:latest localhost/signal-bot:previous 2>/dev/null
podman tag localhost/signal-bot:new localhost/signal-bot:latest
if restart_and_check; then
  log "ok"
  exit 0
fi
log "${new:0:7} does not stay up, back to ${old:0:7}"
# Le journal de l'unité, pas « podman logs » : un conteneur qui n'a jamais démarré n'a pas de logs.
journalctl --user -u signal-bot.service -n 20 -o cat --no-pager 2>&1 | sed 's/^/  | /'
echo "$new" > .failed
git reset -q --hard "$old"
if podman image exists localhost/signal-bot:previous; then podman tag localhost/signal-bot:previous localhost/signal-bot:latest; fi
# Dernière ligne du journal : c'est elle que l'alerte téléphone montre.
if restart_and_check; then
  log "rollback ok, the bot runs on ${old:0:7}"
else
  log "ROLLBACK FAILED, THE BOT IS DOWN: ${old:0:7} does not stay up either"
fi
exit 1
