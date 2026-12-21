#!/usr/bin/env bash
# Margin tie-break (A) against none (B): depth 2 + breadth on both sides, same net.
#   TIE=0.01 DEALS=3000 SEED=81000 scripts/tie_match.sh [more eval_az_match flags]
# BIN=bin-tie runs a copy built apart from bin/ (make BIN_DIR=bin-tie BUILD_DIR=build-tie).
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=${MODEL:-models/climb2_seq_champ.pt}
"${BIN:-bin}"/eval_az_match --model-a "$M" --model-b "$M" --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 \
  --broad-a 1 --broad-b 1 --sims 200 --sims-b 200 --fuser 0 --deals "${DEALS:-3000}" \
  --slots 2048 --seed "${SEED:-81000}" --tie-margin-a "${TIE:-0.01}" "$@"
