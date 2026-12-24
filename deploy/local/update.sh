#!/bin/bash
# Updates the copy running on this machine: when origin/main has moved, pulls, rebuilds the image and restarts the
# bot. If the new version does not stay up 30 s, goes back to the previous one and skips the broken one until the
# next commit. Same as deploy/autodeploy.sh (Docker, server), for Podman + Quadlet.
# Before touching the bot, checks that the settings file the new unit asks for exists (ticket #30).
# Run by signal-bot-update.timer; the copy is a separate clone (~/.local/share/signal-bot/src), so as not to
# fight with the working folder.
set -u
SRC="${SIGNAL_BOT_SRC:-$HOME/.local/share/signal-bot/src}"
cd "$SRC" || exit 1
exec 9>"${SIGNAL_BOT_LOCK:-/tmp/signal-bot-update.lock}"
flock -n 9 || exit 0
log() { echo "$(date -Is) $*"; }

# The unit $2 systemd will read once the repository is at commit $1: the commit's, unless the installed one is a copy.
unit_at() {
  local unit="deploy/local/$2.container" installed="$HOME/.config/containers/systemd/$2.container"
  if [ -e "$installed" ] && ! [ "$installed" -ef "$unit" ]; then cat "$installed"; else git show "$1:$unit"; fi
}
# Its required settings files ("EnvironmentFile=-…" is optional).
env_files() { unit_at "$1" signal-bot | sed -n 's/^EnvironmentFile=\([^-].*\)$/\1/p' | sed "s|%h|$HOME|g"; }

# The signal-rest unit (the Signal account) without its comments: only a real change restarts it (ticket #31).
rest_at() { unit_at "$1" signal-rest 2>/dev/null | grep -vE '^[[:space:]]*(#|$)'; }
# Restarts signal-rest and waits for signal-cli to answer (120 s at most), before restarting the bot that needs it.
# Not "podman healthcheck run": a failure during startup would count among the three that kill the container.
restart_rest() {
  systemctl --user reset-failed signal-rest.service 2>/dev/null
  systemctl --user restart signal-rest.service
  for _ in {1..40}; do
    curl -fsS -m 5 -o /dev/null http://127.0.0.1:8086/v1/accounts 2>/dev/null && return 0
    sleep "${SIGNAL_REST_STEP:-3}"
  done
  log "signal-rest does not answer"
  return 1
}

# Restarts the bot (and signal-rest if its unit changed) on the repository's units and says whether it holds 30 s.
# Without daemon-reload, systemd keeps the old unit until an unrelated reload, and the breakage falls on a later
# deployment (2026-12-11). The bot is restarted even if signal-rest does not answer: on rollback it has to leave
# the broken version in any case.
restart_and_check() {
  local rest_ok=1
  systemctl --user daemon-reload
  if [ "$rest_changed" = 1 ]; then restart_rest || rest_ok=0; fi
  systemctl --user reset-failed signal-bot.service 2>/dev/null   # also resets NRestarts
  systemctl --user restart signal-bot.service
  sleep "${SIGNAL_BOT_WAIT:-30}"
  [ "$rest_ok" = 1 ] && [ "$(systemctl --user is-active signal-bot.service)" = "active" ] &&
    [ "$(systemctl --user show -p NRestarts --value signal-bot.service)" = "0" ] &&
    { [ "$rest_changed" = 0 ] || { [ "$(systemctl --user is-active signal-rest.service)" = "active" ] &&
      [ "$(systemctl --user show -p NRestarts --value signal-rest.service)" = "0" ]; }; }
}

git fetch -q origin main || { log "fetch failed"; exit 1; }
old=$(git rev-parse HEAD)
new=$(git rev-parse origin/main)
first=0
podman image exists localhost/signal-bot:latest || first=1
[ "$old" = "$new" ] && [ "$first" = 0 ] && exit 0
[ "$new" = "$(cat .failed 2>/dev/null)" ] && exit 0

# Before the merge, and without .failed: the next pass tries again, and deploys as soon as the file is there.
# « settings file missing » is read by the phone alert (notify-failure): do not change these words.
missing=0
while IFS= read -r file; do
  [ -r "$file" ] && continue
  missing=1
  log "settings file missing, ${new:0:7} not deployed, the bot keeps running on ${old:0:7}. Needed: $file"
  from=$(env_files "$old" | head -1)
  [ -r "$from" ] || from="<current bot.env>"
  # Move and leave a link: a return to the old version finds its file.
  echo "Run: mkdir -p -m 700 '$(dirname "$file")'"
  echo "Run: mv '$from' '$file' && ln -s '$file' '$from'"
done < <(env_files "$new")
[ "$missing" = 0 ] || exit 1

rest_changed=0
if [ -e "$HOME/.config/containers/systemd/signal-rest.container" ] && [ "$(rest_at "$old")" != "$(rest_at "$new")" ]; then
  rest_changed=1
  # Downloaded before anything is stopped: systemd only allows 45 s to start, download included.
  image=$(rest_at "$new" | sed -n 's/^Image=//p')
  podman image exists "$image" || podman pull -q "$image" >/dev/null || {
    log "cannot download $image, ${new:0:7} not deployed, the bot keeps running on ${old:0:7}"; exit 1; }
  log "signal-rest changes too, it will be restarted"
fi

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
# The unit's journal, not "podman logs": a container that never started has no logs.
units=(-u signal-bot.service)
[ "$rest_changed" = 1 ] && units+=(-u signal-rest.service)
journalctl --user "${units[@]}" -n 20 -o cat --no-pager 2>&1 | sed 's/^/  | /'
echo "$new" > .failed
git reset -q --hard "$old"
if podman image exists localhost/signal-bot:previous; then podman tag localhost/signal-bot:previous localhost/signal-bot:latest; fi
# Last line of the log: it is the one the phone alert shows.
if restart_and_check; then
  log "rollback ok, the bot runs on ${old:0:7}"
else
  log "ROLLBACK FAILED, THE BOT IS DOWN: ${old:0:7} does not stay up either"
fi
exit 1
