#!/usr/bin/env bash
# Depth 2 by line probability (A) against breadth at 200 looks (B), same net.
#   CUT=0.05 DEALS=1500 SEED=76000 scripts/line_match.sh [more eval_az_match flags]
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=${MODEL:-models/climb_seq_champ_group.pt}
bin/eval_az_match --model-a "$M" --model-b "$M" --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 \
  --line-cut-a "${CUT:-0.05}" --sims "${CAP:-3000}" --broad-b 1 --sims-b "${SIMS_B:-200}" --fuser 0 \
  --deals "${DEALS:-1500}" --slots 2048 --seed "${SEED:-76000}" "$@"
