#!/usr/bin/env bash
# Train one net by self-play until it stops improving: PATIENCE generations in a row
# that fail to beat the champion (Wilson lower bound > 0.5). Resumable: run it again with
# the same OUT and it redoes only the unfinished generation.
#   OUT=climb_seq NET=seq FROM=clean FROM_GEN=4 scripts/run_climb.sh   # go on from clean-retries
#   OUT=climb_nohist NET=nohist scripts/run_climb.sh                   # from typed_search games
# 10 epochs at 1e-4: scripts/finetune_check.py; the old 30 at 3e-4 stopped helping after one.
# Every generation also plays the fixed reference net models/az_seq.pt, the scale for "how high".
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1
OUT=${OUT:?} NET=${NET:-seq} FROM=${FROM:-} FROM_GEN=${FROM_GEN:-0} PATIENCE=${PATIENCE:-3} MAX_GEN=${MAX_GEN:-40}
GAMES=${GAMES:-20000} TEACHER_GAMES=${TEACHER_GAMES:-50000} EPOCHS=${EPOCHS:-10} LR=${LR:-1e-4} DEALS=${DEALS:-1500} CHAMP_DEALS=${CHAMP_DEALS:-3000}
TEACHER_EPOCHS=${TEACHER_EPOCHS:-30}
PY=.venv/bin/python CHAMP=models/${OUT}_champ.pt STATE=logs/$OUT.state
mkdir -p logs

match() {  # match A B SEED [DEALS]: prints the result; succeeds if A is significantly better
  echo "== $1 vs $2"
  local r; r=$(bin/eval_az_match --model-a "$1" --model-b "$2" --deals "${4:-$DEALS}" --sims 200 --seed "$3" 2>&1 | grep "A wins")
  [[ -n $r ]] || { echo "ABORT: match failed"; exit 1; }
  echo "$r"
  python3 -c 'import re,sys; sys.exit(float(re.search(r"CI \[([0-9.]+)", sys.argv[1])[1]) <= 0.5)' "$r"
}
train() {  # train OUTFILE ARGS...; writes OUTFILE only when finished
  local out=$1; shift
  # Later --epochs/--lr win, so the from-scratch start can ask for its own.
  rm -f "$out.part"
  $PY -m nn.train_az_seq --net "$NET" --batch-games 256 --seed 0 --epochs "$EPOCHS" --out "$out.part" "$@" 2>&1 | grep -E '\[seq\]|Error'
  grep -q . "$out.part" 2>/dev/null || { echo "ABORT: no $out"; exit 1; }
  mv "$out.part" "$out"
}

if [[ ! -f $STATE ]]; then
  if [[ -n $FROM ]]; then
    cp "models/${FROM}_champ.pt" "$CHAMP" || exit 1
    for ((i = FROM_GEN > 2 ? FROM_GEN - 2 : 1; i <= FROM_GEN; i++)); do
      for x in games player opp; do
        [[ -e data/${FROM}_gen${i}_$x.parquet ]] || { echo "ABORT: no ${FROM} generation $i"; exit 1; }
        ln -sf "${FROM}_gen${i}_$x.parquet" "data/${OUT}_gen${i}_$x.parquet"
      done
    done
  else
    T=data/${OUT}_teacher
    bin/az_selfplay --teacher typed_search --games "$TEACHER_GAMES" --seed 9000 \
      --player-out ${T}_player.parquet --opp-out ${T}_opp.parquet --games-out ${T}_games.parquet || exit 1
    train "$CHAMP" --games-data ${T}_games.parquet --player-data ${T}_player.parquet --opp-data ${T}_opp.parquet --epochs "$TEACHER_EPOCHS"
    cp "$CHAMP" models/${OUT}_gen0.pt
  fi
  echo "$((FROM_GEN + 1)) 0" > "$STATE"
fi
read -r g misses < "$STATE"
while ((misses < PATIENCE && g <= MAX_GEN)); do
  d=data/${OUT}_gen$g m=models/${OUT}_gen$g.pt
  echo "######## $OUT generation $g, $misses without progress  $(date '+%F %T')"
  bin/az_selfplay --games "$GAMES" --sims 200 --slots 2048 --device cuda --seed $((20000 + g)) --model "$CHAMP" \
    --player-out ${d}_player.parquet --opp-out ${d}_opp.parquet --games-out ${d}_games.parquet \
    --stats-out ${d}_stats.parquet || { echo "ABORT: self-play failed"; exit 1; }
  $PY -m nn.selfplay_report --stats ${d}_stats.parquet --player ${d}_player.parquet --games ${d}_games.parquet \
    --gen "$g" --append logs/${OUT}_metrics.jsonl
  OMP_NUM_THREADS=8 $PY -m scripts.move_ledger "$d" "$CHAMP"
  $PY scripts/wasted_strength.py "$d" 3000
  G=() P=() O=()
  for ((i = g; i >= 1 && i > g - 3; i--)); do
    [[ -e data/${OUT}_gen${i}_games.parquet ]] || continue
    G+=(data/${OUT}_gen${i}_games.parquet); P+=(data/${OUT}_gen${i}_player.parquet); O+=(data/${OUT}_gen${i}_opp.parquet)
  done
  train "$m" --games-data "${G[@]}" --player-data "${P[@]}" --opp-data "${O[@]}" --mix-decay 0.5 --lr "$LR" --init "$CHAMP"
  match "$m" models/az_seq.pt $((40000 + g))
  if match "$m" "$CHAMP" $((30000 + g)) "$CHAMP_DEALS"; then
    cp "$m" "$CHAMP"; misses=0; echo "PROMOTED gen$g"
  else
    misses=$((misses + 1)); echo "gen$g not promoted"
  fi
  g=$((g + 1)); echo "$g $misses" > "$STATE"
done
echo "CLIMB DONE: $OUT stopped before generation $g after $misses without progress"
