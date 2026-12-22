#!/usr/bin/env bash
# How much do more looks and less pruning buy? Gen 20 at N looks (A) against gen 20 at 200 (B),
# 1500 paired deals each, depth-2 search as in the climb. Judge by A's sweep share.
#   run-exp ladder scripts/looks_ladder.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
N=models/climb2_seq_champ.pt DEALS=${DEALS:-1500}
run() {  # run LABEL LOOKS [extra A flags]
  local label=$1 looks=$2; shift 2
  echo "== $label: A $looks looks $*, B 200 looks  $(date '+%T')"
  MEM=12G scripts/gentle.sh bin/eval_az_match --model-a $N --model-b $N --deals "$DEALS" --sims "$looks" --sims-b 200 \
    --seed 777 --fuser 0 --slots 2048 --threads 8 --device cuda \
    --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 "$@" 2>&1 \
    | grep -E "A wins|sweep share|SWEEPS|not significant"
}
run looks400 400
run looks800 800
run looks1500 1500
run looks1500-noprune 1500 --skip-moves-a 0 --skip-replies-a 0
run looks3000 3000
run looks3000-noprune 3000 --skip-moves-a 0 --skip-replies-a 0
echo "LADDER DONE $(date '+%T')"
