#!/usr/bin/env bash
# battery_guard.sh <run-exp name>: keep a run-exp job from draining the battery.
#
# Every 30 s it reads the battery. If the charger is out or the stored charge fell
# over two readings in a row, it freezes the job's whole process group (SIGSTOP: no
# work is lost). It thaws it (SIGCONT) once the charger is in, the charge has been
# rising for RESUME_AFTER seconds, and the battery is at least MIN_PCT percent.
# Exits when the job ends. Start it with run-exp so it survives the session:
#   run-exp battery-guard scripts/battery_guard.sh climb2-seq
set -u
name=${1:?usage: battery_guard.sh <run-exp name>}
BAT=${BAT:-/sys/class/power_supply/BAT0} AC=${AC:-/sys/class/power_supply/AC}
EVERY=${EVERY:-30} RESUME_AFTER=${RESUME_AFTER:-600} MIN_PCT=${MIN_PCT:-15}
state=${XDG_STATE_HOME:-$HOME/.local/state}/run-exp

job_pid() {  # pid of the newest unfinished run-exp job with this name
  local f
  for f in $(ls -t "$state"/"$name"-* 2>/dev/null); do
    grep -q '^end=' "$f" && continue
    sed -n 's/^pid=//p' "$f" | head -1; return
  done
}
say() { echo "$(date '+%F %T') $*"; notify-send "battery guard: $*" 2>/dev/null || true; }

frozen=0 rising_since=0 drops=0 last=$(cat "$BAT/charge_now")
pid=$(job_pid)
[[ -n $pid && $(ps -o stat= -p "$pid") == T* ]] && frozen=1   # already frozen by hand
echo "$(date '+%F %T') guarding $name (pid $pid, frozen=$frozen)"
while :; do
  pid=$(job_pid)
  if [[ -z $pid ]] || ! kill -0 "$pid" 2>/dev/null; then
    echo "$(date '+%F %T') job $name is not running; guard exits"; exit 0
  fi
  sleep "$EVERY"
  now=$(cat "$BAT/charge_now") pct=$(cat "$BAT/capacity") ac=$(cat "$AC/online") st=$(cat "$BAT/status")
  # A full battery stops rising without draining: count it as rising.
  if ((ac == 1)) && { ((now > last)) || [[ $st == Full ]] || ((pct >= 98 && now >= last)); }; then ((rising_since)) || rising_since=$SECONDS; else rising_since=0; fi
  ((now < last)) && drops=$((drops + 1)) || drops=0   # two falls in a row = draining, not noise
  if ((!frozen)) && ((ac == 0 || drops >= 2)); then
    kill -STOP -- "-$pid" && frozen=1 && say "froze $name (charger $ac, battery $pct%, charge $last -> $now)"
  elif ((frozen && rising_since && SECONDS - rising_since >= RESUME_AFTER && pct >= MIN_PCT)); then
    kill -CONT -- "-$pid" && frozen=0 && say "resumed $name (battery $pct%)"
  fi
  last=$now
done
