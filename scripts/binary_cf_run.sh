#!/usr/bin/env bash
# Overnight: pass-or-play counterfactual playouts over gen-20 self-play (gens 21-23), then report.
#   run-exp bcf scripts/binary_cf_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
O=data/bcf/g20 N=models/climb2_seq_champ.pt
[[ -s ${O}_pos.txt ]] || MEM=12G scripts/gentle.sh .venv/bin/python -m scripts.binary_cf make $O \
  data/climb2_seq_gen23 data/climb2_seq_gen22 data/climb2_seq_gen21
MEM=12G scripts/gentle.sh bin-cf/eval_az_match --positions ${O}_pos.txt --model-a $N --model-b $N --sims 200 --sims-b 200 \
  --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 \
  --fuser 0 --slots 2048 --threads 8 --device cuda --dump ${O}_dump.txt
MEM=12G scripts/gentle.sh .venv/bin/python -m scripts.binary_cf report $O | tee ${O}_report.txt
