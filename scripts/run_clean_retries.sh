#!/usr/bin/env bash
# Rerun the June experiments whose training labels were scrambled, on clean data.
# Starts from the games and nets of run_hidden_forced_experiment.sh (TAG, its log in
# $HF_LOG). Writes models/${OUT}_*; never touches models/az_seq.pt.
#   1. self-play generations 2..GENS (gen 1 is ${TAG}_full)
#   2. auxiliary heads on/off     3. memory on/off, from scratch (loss only)
#   4. az_ii self-play fine-tune, against az_ii_gen1
# A failed stage is reported and the rest still run.
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib"
export OMP_NUM_THREADS=1
TAG=${TAG:-hf} OUT=${OUT:-clean} GENS=${GENS:-4} GAMES=${GAMES:-20000} EPOCHS=${EPOCHS:-30}
DEALS=${DEALS:-1500} PAIRS=${PAIRS:-300} HF_LOG=${HF_LOG:-runs/hidden-forced.log}
VII=data/series_v_pi.csv
mkdir -p logs
grep -q "EXPERIMENT DONE" "$HF_LOG" || { echo "ABORT: $HF_LOG did not finish"; exit 1; }

match() {  # match A B OUTFILE: prints the result, keeps it in OUTFILE
  echo "== $1 vs $2"
  bin/eval_az_match --model-a "$1" --model-b "$2" --deals "$DEALS" --sims 200 --seed "${SEED:-99}" 2>&1 | tee "$3"
}
beats() { python3 - "$1" <<'P'
import re, sys
m = re.search(r"A wins.*?Wilson 95% CI \[([0-9.]+)", open(sys.argv[1]).read(), re.S)
sys.exit(0 if m and float(m.group(1)) > 0.5 else 1)
P
}
train() { uv run python -m nn.train_az_seq --batch-games 256 --seed 0 --epochs "$EPOCHS" "$@" 2>&1 | grep -E '\[seq\]|Error'; }

generations() {
  local champ=models/${OUT}_champ.pt E=runs/${OUT}_eval.txt g i G P O
  cp models/az_seq.pt "$champ"
  SEED=101 match models/${TAG}_full.pt models/az_seq.pt "$E"
  beats "$E" && { cp models/${TAG}_full.pt "$champ"; echo "PROMOTED gen1"; }
  cp models/${TAG}_full.pt models/${OUT}_gen1.pt
  for x in games player opp; do ln -sf "${TAG}_$x.parquet" "data/${OUT}_gen1_$x.parquet"; done
  for ((g = 2; g <= GENS; g++)); do
    local d=data/${OUT}_gen$g m=models/${OUT}_gen$g.pt
    echo "######## generation $g  $(date '+%F %T')"
    bin/az_selfplay --games "$GAMES" --sims 200 --slots 2048 --device cuda --seed $((5000 + g)) --model "$champ" \
      --player-out ${d}_player.parquet --opp-out ${d}_opp.parquet --games-out ${d}_games.parquet \
      --stats-out ${d}_stats.parquet || return 1
    uv run python -m nn.selfplay_report --stats ${d}_stats.parquet --player ${d}_player.parquet \
      --games ${d}_games.parquet --gen "$g" --append logs/${OUT}_metrics.jsonl
    uv run python -m scripts.move_ledger "$d" "$champ"
    G=() P=() O=()
    for ((i = g; i >= 1 && i > g - 3; i--)); do
      G+=(data/${OUT}_gen${i}_games.parquet); P+=(data/${OUT}_gen${i}_player.parquet); O+=(data/${OUT}_gen${i}_opp.parquet)
    done
    train --games-data "${G[@]}" --player-data "${P[@]}" --opp-data "${O[@]}" --mix-decay 0.5 --init "$champ" --out "$m"
    [[ -f $m ]] || return 1
    SEED=$((200 + g)) match "$m" "$champ" "$E"
    if beats "$E"; then cp "$m" "$champ"; echo "PROMOTED gen$g"; else echo "gen$g not promoted"; fi
    SEED=$((300 + g)) match "$m" models/az_seq.pt "$E"
  done
}
aux_heads() {  # the heads are on in ${TAG}_full
  train --games-data data/${TAG}_games.parquet --player-data data/${TAG}_player.parquet --opp-data data/${TAG}_opp.parquet \
    --init models/az_seq.pt --lam-margin 0 --lam-ohand 0 --out models/${OUT}_noaux.pt
  match models/${TAG}_full.pt models/${OUT}_noaux.pt runs/${OUT}_eval.txt
}
memory() {
  for v in "" --no-memory; do
    echo "-- from scratch ${v:-with memory}"
    train --games-data data/${TAG}_games.parquet --player-data data/${TAG}_player.parquet --opp-data data/${TAG}_opp.parquet \
      $v --out models/${OUT}_scratch${v:+_nomem}.pt
  done
}
az_ii() {
  local d=data/${OUT}_ii
  bin/az_selfplay --games $((GAMES / 2)) --sims 200 --slots 2048 --device cuda --seed 6001 --model models/az_ii_gen1.ts.pt \
    --no-explore --series-v $VII --player-out ${d}_player.parquet --opp-out ${d}_opp.parquet --games-out ${d}_games.parquet || return 1
  uv run python -m nn.train_az_ii --data $d --series-v $VII --init models/az_ii_gen1.pt --epochs "$EPOCHS" \
    --out models/${OUT}_ii.pt 2>&1 | grep -E '\[ii\]|Error'
  uv run python -m nn.export_az_ii --ckpt models/${OUT}_ii.pt --out models/${OUT}_ii.ts.pt || return 1
  for b in models/az_ii_gen1.ts.pt models/az_seq.pt; do
    echo "== models/${OUT}_ii.ts.pt vs $b (series)"
    bin/eval_az_series --model-a models/${OUT}_ii.ts.pt --model-b $b --series-v $VII --pairs "$PAIRS" --sims 100 --seed 77
  done
}
for stage in ${STAGES:-generations aux_heads memory az_ii}; do
  echo "######## STAGE $stage  $(date '+%F %T')"
  if $stage; then echo "STAGE DONE $stage"; else echo "STAGE FAILED $stage"; fi
done
echo "ALL DONE"
