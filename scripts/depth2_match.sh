#!/usr/bin/env bash
# Depth-2 search (A) against the usual search (B), same net, same look budget.
#   MODEL=models/climb_seq_champ.pt DEALS=1500 SEED=70000 scripts/depth2_match.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=${MODEL:-models/climb_seq_champ.pt}
bin/eval_az_match --model-a "$M" --model-b "$M" --depth2-a 1 --deals "${DEALS:-1500}" \
  --sims "${SIMS:-200}" --slots 2048 --seed "${SEED:-70000}"
