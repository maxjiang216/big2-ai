#!/usr/bin/env bash
# endgame_match_big.sh with opp1 off: one-card positions ask the net too (calls cap 2000).
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
M=models/climb2_seq_champ.pt
bin-flip/eval_az_match --model-a $M --model-b $M --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 \
  --broad-a 1 --broad-b 1 --sims 200 --sims-b 200 --fuser 0 --deals 30000 --slots 2048 --seed 89000 \
  --endgame-a 10 --endgame-opp1 0 --endgame-calls 2000
