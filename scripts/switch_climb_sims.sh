#!/usr/bin/env bash
# Wait until the running climb finishes generation AFTER_GEN, stop it, and resume the same
# climb (same OUT, state and champion) with self-play and matches at NEW_SIMS looks.
#   AFTER_GEN=21 NEW_SIMS=400 PGID=450119 scripts/switch_climb_sims.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${AFTER_GEN:?}" "${NEW_SIMS:?}" "${PGID:?}"
OUT=${OUT:-climb2_seq} STATE=logs/${OUT}.state
until (( $(cut -d' ' -f1 "$STATE") > AFTER_GEN )); do sleep 30; done
echo "gen $AFTER_GEN done ($(cat "$STATE")); stopping process group $PGID $(date '+%F %T')"
kill -TERM -- "-$PGID" || true
while kill -0 -- "-$PGID" 2>/dev/null; do sleep 2; done
OUT=$OUT NET=seq SEED=100000 MAX_GAMES=40000 SIMS=$NEW_SIMS \
  run-exp "${OUT//_/-}-sims$NEW_SIMS" scripts/gentle.sh scripts/run_climb.sh
