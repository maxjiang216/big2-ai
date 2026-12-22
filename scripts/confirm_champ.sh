#!/usr/bin/env bash
# Confirm a promotion on fresh deals: A vs B at several looks (both sides), new seeds.
#   A=models/climb2_seq_gen29.pt B=models/climb2_seq_gen20.pt scripts/confirm_champ.sh 1600 200
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
A=${A:?} B=${B:?} DEALS=${DEALS:-3000} SEED=${SEED:-777000}
for looks in "$@"; do
  slots=$((2048 * 400 / looks)); ((slots > 2048)) && slots=2048; ((slots < 128)) && slots=128
  echo "== $A vs $B, $looks looks each, $DEALS deals, seed $((SEED + looks))  $(date '+%T')"
  bin/eval_az_match --model-a "$A" --model-b "$B" --deals "$DEALS" --sims "$looks" --sims-b "$looks" \
    --seed $((SEED + looks)) --fuser 0 --slots "$slots" --threads 8 --device cuda \
    --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 2>&1 | grep -E "A wins|[Ss]weep|SWEEPS"
done
