#!/usr/bin/env bash
# Self-play time and peak memory for settings "GAMES_AT_ONCE BATCH_TRIGGER THREADS".
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for s in "$@"; do
  read -r n b t <<< "$s"
  AZ_PROF=1 bin/az_selfplay --model models/climb_seq_champ_group.pt --games "${GAMES:-4096}" --slots $n --batch-target $b --threads $t \
    --sims 200 --depth2 1 --blocks 1 --broad 1 --fuser 0 --device cuda --seed 5 --player-out $T/p --opp-out $T/o --games-out $T/g > $T/log 2>&1 &
  pid=$! peak=0 gpu=0
  while kill -0 $pid 2>/dev/null; do
    m=$(awk '/VmHWM/{print int($2/1024)}' /proc/$pid/status 2>/dev/null); peak=${m:-$peak}
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); ((u > gpu)) && gpu=$u
    sleep 1
  done
  wait $pid; rc=$?
  echo "games at once $n, trigger $b, threads $t: $(awk '/TOTAL/{print $5, $6} /batches, whole/{print "| batches", $7, "rows", $9}' $T/log | paste -sd' ') | peak RAM $peak MB, GPU $gpu MB, exit $rc"
  ((rc == 0)) || tail -5 $T/log
done
