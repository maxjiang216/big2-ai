#!/usr/bin/env bash
# 1. Confirm the value-scale fix on fresh deals. 2. Opponent-model and win-estimate
# calibration. 3/4. Wide search and root rules, with BOTH sides on the fixed scale.
set -euo pipefail
cd "$(dirname "$0")/.."
shards() {  # script pairs seed0 arm...
  local script=$1 pairs=$2 seed0=$3; shift 3
  for ((o = 0; o < pairs; o += 50)); do
    for arm in "$@"; do echo "$arm 50 $((seed0 + o))"; done
  done | nice -n 10 xargs -P "${JOBS:-10}" -L 1 node "web/$script"
}
shards ab_scale.mjs 1000 500000 mix;  echo "STAGE 1 DONE"
shards calib.mjs 1000 300000 self greedy;  echo "STAGE 2 DONE"
shards ab_wide.mjs 600 100000 wide100g wide400g wide400gr1 wide400gd2;  echo "STAGE 3 DONE"
shards ab_root.mjs 600 100000 sims400 cpuct3 soft cover3 value;  echo "STAGE 4 DONE"
