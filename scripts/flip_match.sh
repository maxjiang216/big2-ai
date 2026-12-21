#!/usr/bin/env bash
# Flip-weighted second phase (SearchConfig::flip_spread / flip_group) vs top-4/2 turns.
# Built into bin-flip/: make BUILD_DIR=build-flip BIN_DIR=bin-flip eval_az_match
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=models/climb2_seq_champ.pt
for sims in 200 500; do for g in 0 1; do echo "#### sims $sims flip 0.2 group $g vs top-4/2 turns"
bin-flip/eval_az_match --model-a $M --model-b $M --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 \
  --broad-a 1 --broad-b 1 --sims $sims --sims-b $sims --fuser 0 --deals 3000 --slots 2048 --seed 86000 \
  --flip-a 0.2 --flip-group-a $g
done; done
