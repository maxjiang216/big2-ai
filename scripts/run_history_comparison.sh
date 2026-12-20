#!/usr/bin/env bash
# Does seeing the game history help? Two nets, same typed_search games to start from,
# same number of self-play generations, games and looks per move:
#   nohist  hand, possible opponent cards, play on the table   (step 1: az_search)
#   seq     the same plus every move so far                    (step 2: az_seq)
# After each generation they play each other on new deals. Writes models/${OUT}_*.
# The newest net always continues, win or lose, so both get equal training; the
# match against its own previous generation is reported.
#   OUT=hist GENS=4 GAMES=20000 TEACHER_GAMES=50000 EPOCHS=30 DEALS=1500
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1
OUT=${OUT:-hist} GENS=${GENS:-4} GAMES=${GAMES:-20000} TEACHER_GAMES=${TEACHER_GAMES:-50000} EPOCHS=${EPOCHS:-30} DEALS=${DEALS:-1500}
PY=.venv/bin/python
mkdir -p logs

match() {
  echo "== $1 vs $2"
  bin/eval_az_match --model-a "$1" --model-b "$2" --deals "$DEALS" --sims 200 --seed "$3" 2>&1 | grep -E "A wins|rror" || return 1
}
train() {  # train NET OUT ARGS...
  local net=$1 out=$2; shift 2
  $PY -m nn.train_az_seq --net "$net" --batch-games 256 --seed 0 --epochs "$EPOCHS" --out "$out" "$@" 2>&1 | grep -E '\[seq\]|Error'
  [[ -f $out ]] || { echo "ABORT: no $out"; exit 1; }
}

T=data/${OUT}_teacher
echo "######## teacher games  $(date '+%F %T')"
bin/az_selfplay --teacher typed_search --games "$TEACHER_GAMES" --seed 9000 \
  --player-out ${T}_player.parquet --opp-out ${T}_opp.parquet --games-out ${T}_games.parquet || exit 1
for net in nohist seq; do
  echo "######## $net generation 0  $(date '+%F %T')"
  train $net models/${OUT}_${net}0.pt --games-data ${T}_games.parquet --player-data ${T}_player.parquet --opp-data ${T}_opp.parquet
done
match models/${OUT}_nohist0.pt models/${OUT}_seq0.pt 9100
for ((g = 1; g <= GENS; g++)); do
  for net in nohist seq; do
    d=data/${OUT}_${net}$g prev=models/${OUT}_${net}$((g - 1)).pt m=models/${OUT}_${net}$g.pt
    echo "######## $net generation $g  $(date '+%F %T')"
    bin/az_selfplay --games "$GAMES" --sims 200 --slots 2048 --device cuda --seed $((9200 + g)) --model "$prev" \
      --player-out ${d}_player.parquet --opp-out ${d}_opp.parquet --games-out ${d}_games.parquet \
      --stats-out ${d}_stats.parquet || exit 1
    $PY -m nn.selfplay_report --stats ${d}_stats.parquet --player ${d}_player.parquet --games ${d}_games.parquet \
      --gen "$g" --append logs/${OUT}_${net}_metrics.jsonl
    $PY -m scripts.move_ledger "$d" "$prev"
    $PY scripts/wasted_strength.py "$d" 3000
    G=() P=() O=()
    for ((i = g; i >= 1 && i > g - 3; i--)); do
      G+=(data/${OUT}_${net}${i}_games.parquet); P+=(data/${OUT}_${net}${i}_player.parquet); O+=(data/${OUT}_${net}${i}_opp.parquet)
    done
    train $net "$m" --games-data "${G[@]}" --player-data "${P[@]}" --opp-data "${O[@]}" --mix-decay 0.5 --init "$prev"
    match "$m" "$prev" $((9300 + g))
    match "$m" models/az_seq.pt $((9400 + g))
  done
  match models/${OUT}_nohist$g.pt models/${OUT}_seq$g.pt $((9100 + g))
done
echo "ALL DONE"
