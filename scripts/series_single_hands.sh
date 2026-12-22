#!/usr/bin/env bash
# Single hands (no score) of several series nets against gen 33, on the decks run_series.sh
# uses for its final single-hand check, so the shares can be compared with each other.
#   scripts/series_single_hands.sh 0 2 4 8 12
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
for g in "$@"; do
  echo "== gen $g vs gen 33, single hands"
  bin-ser/eval_az_match --model-a "models/${OUT:-series1}_gen$g.pt" --model-b models/climb2_seq_gen33.pt --deals 2000 \
    --sims 400 --sims-b 400 --seed 7072000 --fuser 0 --slots 2048 --threads 8 --device cuda \
    --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 2>&1 | grep -E 'sweep share|A wins' ||
    { echo "ABORT: match failed"; exit 1; }
done
