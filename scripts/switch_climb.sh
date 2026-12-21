#!/usr/bin/env bash
# Wait until the running climb finishes generation G (its state file moves past it), stop it,
# and start it again with new settings.   PID=... G=31 STATE=logs/x.state scripts/switch_climb.sh run-exp NAME env ... run_climb.sh
set -u
cd "$(dirname "$0")/.."
while :; do
  read -r g _ < "$STATE" 2>/dev/null
  [[ ${g:-0} -gt $G ]] && break
  kill -0 "$PID" 2>/dev/null || { echo "climb $PID ended on its own"; break; }
  sleep 30
done
if kill -0 "$PID" 2>/dev/null; then
  scope=$(sed -n 's|.*/\(run-[^/]*\.scope\).*|\1|p' /proc/$PID/cgroup | head -1)
  echo "stopping climb $PID (scope $scope) at $(date '+%T'), state: $(cat "$STATE")"
  systemctl --user stop "$scope"
  sleep 5
fi
echo "starting: $*"
"$@"
