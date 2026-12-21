#!/usr/bin/env bash
# A/B of second-phase allocation / stopping flags against the plain search, same net both sides.
#   LOOKS=400 DEALS=4000 scripts/frontier_ab.sh "--frontier-a 1" "--frontier-a 1 --mid-err-a 2" ...
# Each argument is the extra flags for side A; side B is the plain search. Uses $BIN (default bin-x/).
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=${M:-models/climb2_seq_gen29.pt} LOOKS=${LOOKS:-400} DEALS=${DEALS:-4000} SEED=${SEED:-616000} THREADS=${THREADS:-4}
slots=$((2048 * 400 / LOOKS)); ((slots > 2048)) && slots=2048; ((slots < 128)) && slots=128
for flags in "$@"; do
  echo "== A: $flags | B: plain ${BFLAGS:-} | $M, $LOOKS looks, $DEALS deals, seed $SEED  $(date '+%T')"
  ${BIN:-bin-x}/eval_az_match --model-a "$M" --model-b "$M" --deals "$DEALS" --sims "$LOOKS" --sims-b "$LOOKS" \
    --seed "$SEED" --fuser 0 --slots "$slots" --threads "$THREADS" --device cuda \
    --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 $flags ${BFLAGS:-} 2>&1 |
    grep -E "looks [AB]|A wins|[Ss]weep|SWEEPS"
done
echo "done $(date '+%T')"
