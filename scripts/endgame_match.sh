#!/usr/bin/env bash
# Exact single-game endgame (SearchConfig::endgame, rule us + 2*opp <= 10) vs the normal search.
# Built into bin-flip/: make BUILD_DIR=build-flip BIN_DIR=bin-flip eval_az_match
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=models/climb2_seq_champ.pt
for sims in 200 500; do echo "#### sims $sims endgame 10 vs off"
bin-flip/eval_az_match --model-a $M --model-b $M --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 \
  --broad-a 1 --broad-b 1 --sims $sims --sims-b $sims --fuser 0 --deals 3000 --slots 2048 --seed 87000 \
  --endgame-a 10
done
