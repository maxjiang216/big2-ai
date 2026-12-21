#!/usr/bin/env bash
# Depth-2 and wide search again, on a net trained with clean labels and forced turns.
# Each arm plays the usual 100-look search with the same net on both sides.
#   MODEL=models/hf_full.onnx DEALS=600 JOBS=12 ARMS="..." scripts/run_search_retest.sh
# wide400g, d2* use more evaluations than the usual search: a win needs an equal-cost check.
set -uo pipefail
cd "$(dirname "$0")/.."
export MODEL=${MODEL:-models/hf_full.onnx} OMP_NUM_THREADS=1
DEALS=${DEALS:-600} JOBS=${JOBS:-12} ARMS=${ARMS:-"d2eval d2blend d2visits wide100g wide400g wide400q"} SEED=${SEED:-700000}
CHUNK=${CHUNK:-20}
for arm in $ARMS; do
  tool=web/ab_wide.mjs; [[ $arm == d2* ]] && tool=web/ab_d2.mjs
  for ((i = 0; i < DEALS; i += CHUNK)); do echo "$tool $arm $CHUNK $((SEED + i))"; done
done | xargs -P "$JOBS" -L 1 nice -n 10 node || echo "SOME CHUNKS FAILED"
echo "SEARCH RETEST DONE"
