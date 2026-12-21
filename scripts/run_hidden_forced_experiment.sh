#!/usr/bin/env bash
# Does training the opponent model on hidden forced passes / winning plays help?
# One set of champion self-play games, two fine-tunes that differ only in those rows.
# Writes models/hf_{full,control}.{pt,onnx}; never touches models/az_seq.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib"
GAMES=${GAMES:-20000} EPOCHS=${EPOCHS:-30} DEALS=${DEALS:-1500} CALIB=${CALIB:-500} TAG=${TAG:-hf}
D=data/${TAG}
bin/az_selfplay --games "$GAMES" --sims 200 --slots 2048 --device cuda --seed 1234 \
  --model models/az_seq.pt --player-out ${D}_player.parquet --opp-out ${D}_opp.parquet \
  --games-out ${D}_games.parquet --stats-out ${D}_stats.parquet
echo "SELFPLAY DONE"
uv run python -m nn.selfplay_report --stats ${D}_stats.parquet --player ${D}_player.parquet \
  --games ${D}_games.parquet --gen 0 --append logs/${TAG}_metrics.jsonl
uv run python scripts/split_hidden_forced.py ${D}_opp.parquet ${D}_control.parquet
for v in full control; do
  opp=${D}_opp.parquet; [[ $v == control ]] && opp=${D}_control.parquet
  uv run python -m nn.train_az_seq --games-data ${D}_games.parquet --player-data ${D}_player.parquet \
    --opp-data "$opp" --init models/az_seq.pt --out models/${TAG}_$v.pt \
    --epochs "$EPOCHS" --batch-games 256 --seed 0 2>&1 | grep -E '\[seq\]'
  uv run python -m nn.export_az_seq_onnx --model models/${TAG}_$v.pt --out models/${TAG}_$v.onnx | tail -2
  echo "TRAINED $v"
done
match() {
  echo "== $1 vs $2"
  OMP_NUM_THREADS=1 nice -n 10 bin/eval_az_match --model-a "$1" --model-b "$2" --deals "$DEALS" --sims 200 --seed 99
}
match models/${TAG}_full.pt models/${TAG}_control.pt
match models/${TAG}_full.pt models/az_seq.pt
for v in full control; do
  for ((o = 0; o < CALIB; o += 50)); do echo "self 50 $((300000 + o))"; done |
    MODEL="$PWD/models/${TAG}_$v.onnx" nice -n 10 xargs -P 8 -L 1 node web/calib.mjs > runs/${TAG}_calib_$v.txt
  echo "== calibration: $v"; python3 web/calib_summary.py runs/${TAG}_calib_$v.txt
done
echo "EXPERIMENT DONE"
