#!/usr/bin/env bash
# Self-play time of threshold settings "LINE_CUT MOVE_CUT GAP", against breadth at 200 looks.
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
go() { AZ_PROF=1 bin/az_selfplay --model models/climb_seq_champ_group.pt --games 2048 --slots 2048 --depth2 1 --blocks 1 \
  --fuser 0 --device cuda --seed 5 --player-out $T/p --opp-out $T/o --games-out $T/g "$@" 2>&1 | grep -E "TOTAL|PROF nn (block|leaf) f[eo][ar]"; }
echo "== breadth 200"; go --sims 200 --broad 1
for s in "$@"; do read -r c m g <<< "$s"; echo "== line $c, our moves $m, gap $g"; go --sims 3000 --line-cut $c --move-cut $m --gap $g; done
