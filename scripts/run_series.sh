#!/usr/bin/env bash
# Train a net to win series (first to 50 points) instead of hands, by self-play.
#   STOP_AT="07:10 tomorrow" OUT=series1 scripts/run_series.sh
# Needs models/OUT_gen0.pt (a single-game net taught the scores: scripts/series_relabel.py) and
# data/OUT_table0.csv (analysis/series_table.py). Each generation:
#   1. the champion plays GAMES hands against itself, half from scores as they come up in a
#      series, half going evenly round all 2451 scores;
#   2. checks on the labels; training on the last three generations; a check that the net
#      follows the score;
#   3. whole series against the champion (promoted if it sweeps more pairs than it loses) and,
#      always on the same decks, against BASE, which plays every hand only to win it;
#   4. a new table of series chances from the champion's hands.
# Series search has no endgame or early-stop shortcuts (SearchConfig::series).
# Resumable: the same OUT redoes only the unfinished generation. One line per generation in
# logs/OUT_progress.tsv; shares are of swept pairs.
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
OUT=${OUT:?} BASE=${BASE:-models/climb2_seq_gen33.pt} BIN=${BIN:-bin-ser}
GAMES=${GAMES:-40000} LOOKS=${LOOKS:-400} LOOKS_HIGH=${LOOKS_HIGH:-1600} MAX_GEN=${MAX_GEN:-60}
PAIRS=${PAIRS:-1000} FINAL_PAIRS=${FINAL_PAIRS:-2000} HIGH_PAIRS=${HIGH_PAIRS:-500}
EPOCHS=${EPOCHS:-10} LR=${LR:-1e-4} PLAY_TAU=${PLAY_TAU:-0.015} SEED=${SEED:-7000000}
PY=.venv/bin/python STATE=logs/$OUT.state PROGRESS=logs/${OUT}_progress.tsv
mkdir -p logs
slots() { local s=$((2048 * 400 / $1)); ((s > 2048)) && s=2048; ((s < 128)) && s=128; echo $s; }
match() {  # match A B SEED PAIRS LOOKS [MORE FLAGS]: sets score "share [low, high] (sweeps)" and share
  local a=$1 b=$2 seed=$3 pairs=$4 looks=$5; shift 5
  local r; r=$($BIN/eval_az_match --model-a "$a" --model-b "$b" --deals "$pairs" --sims "$looks" --sims-b "$looks" --seed "$seed" \
    --fuser 0 --slots "$(slots "$looks")" --threads 8 --device cuda \
    --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 "$@" 2>&1)
  score=$(sed -nE 's/.*A sweep share ([0-9]+)\/([0-9]+) = ([0-9.]+).*CI (\[[^]]*\]).*/\3 \4 \1 of \2/p' <<< "$r")
  [[ -n $score ]] || { echo "ABORT: match failed: $(tail -5 <<< "$r")"; exit 1; }
  share=${score%% *}
  echo "== $a vs $b, $looks looks, $pairs pairs $*: sweep share $score"; grep -E "^hands:|A wins" <<< "$r"
}
[[ -f $STATE ]] || echo "1 0" > "$STATE"
read -r g champ < "$STATE"   # next generation, champion's generation
table=data/${OUT}_table$((g - 1)).csv
if [[ ! -f $PROGRESS ]]; then
  match "models/${OUT}_gen0.pt" "$BASE" $((SEED + 60000)) "$PAIRS" "$LOOKS" --series-v "$table" --hand-b 1
  printf 'gen\tminutes\tvs champion\tpromoted\tvs gen 33 playing for the hand\n0\t-\t-\t-\t%s\n' "$score" > "$PROGRESS"
fi
deadline=$([[ -n ${STOP_AT:-} ]] && date -d "$STOP_AT" +%s || echo 0) longest=0
while ((g <= MAX_GEN)); do
  if ((deadline > 0 && $(date +%s) + longest > deadline)); then echo "STOP_AT: no time for generation $g"; break; fi
  began=$SECONDS d=data/${OUT}_gen$g m=models/${OUT}_gen$g.pt c=models/${OUT}_gen$champ.pt table=data/${OUT}_table$((g - 1)).csv
  echo "######## $OUT generation $g from gen $champ, $GAMES hands, $LOOKS looks  $(date '+%F %T')"
  $BIN/az_selfplay --games "$GAMES" --sims "$LOOKS" --depth2 1 --blocks 1 --broad 1 --fuser 0 --slots "$(slots "$LOOKS")" --threads 8 --device cuda \
    --series-v "$table" --natural-frac 0.5 --seed $((SEED + 20000 + g)) --model "$c" --play-tau "$PLAY_TAU" \
    --player-out ${d}_player.parquet --opp-out ${d}_opp.parquet --games-out ${d}_games.parquet || { echo "ABORT: self-play failed"; exit 1; }
  $PY -m analysis.series_check --data "$d" --table "$table" || { echo "ABORT: bad self-play data"; exit 1; }
  G=() P=() O=()
  for ((i = g; i >= 1 && i > g - 3; i--)); do
    G+=(data/${OUT}_gen${i}_games.parquet); P+=(data/${OUT}_gen${i}_player.parquet); O+=(data/${OUT}_gen${i}_opp.parquet)
  done
  rm -f "$m.part"
  # No --series-v here: that would weight the hands back to how often their scores come up.
  $PY -m nn.train_az_seq --batch-games 256 --seed "$g" --epochs "$EPOCHS" --lr "$LR" --init "$c" --mix-decay 0.5 --out "$m.part" \
    --games-data "${G[@]}" --player-data "${P[@]}" --opp-data "${O[@]}" 2>&1 | grep -E '\[seq\]|Error' || { echo "ABORT: training failed"; exit 1; }
  [[ -s $m.part ]] && mv "$m.part" "$m" || { echo "ABORT: no net from training"; exit 1; }
  $PY -m analysis.series_check --data "$d" --table "$table" --model "$m" || { echo "ABORT: the net ignores the score"; exit 1; }
  match "$m" "$c" $((SEED + 30000 + g)) "$PAIRS" "$LOOKS" --series-v "$table"; vs=$score better=$share
  match "$m" "$BASE" $((SEED + 60000)) "$PAIRS" "$LOOKS" --series-v "$table" --hand-b 1; base=$score
  $PY -m analysis.series_table --games "${G[@]}" --out "data/${OUT}_table$g.csv" || { echo "ABORT: table failed"; exit 1; }
  promoted=no
  if awk "BEGIN{exit !($better > 0.5)}"; then champ=$g promoted=yes; fi
  echo "gen $g promoted: $promoted"
  printf '%s\t%s\t%s\t%s\t%s\n' "$g" $(((SECONDS - began + 30) / 60)) "$vs" "$promoted" "$base" >> "$PROGRESS"
  ((SECONDS - began > longest)) && longest=$((SECONDS - began))
  ((g > 3)) && rm -f data/${OUT}_gen$((g - 3))_{games,player,opp}.parquet
  g=$((g + 1)); echo "$g $champ" > "$STATE.part" && mv "$STATE.part" "$STATE"
done
[[ ${FINAL:-1} == 0 ]] && { echo "SERIES PAUSED before generation $g"; exit 0; }
c=models/${OUT}_gen$champ.pt table=data/${OUT}_table$((g - 1)).csv
echo "######## final checks of $c on fresh decks  $(date '+%F %T')"
match "$c" "$BASE" $((SEED + 70000)) "$FINAL_PAIRS" "$LOOKS" --series-v "$table" --hand-b 1
((champ > 0)) && match "$c" "models/${OUT}_gen0.pt" $((SEED + 71000)) "$PAIRS" "$LOOKS" --series-v "$table"
match "$c" "$BASE" $((SEED + 72000)) "$FINAL_PAIRS" "$LOOKS"   # single hands
match "$c" "$BASE" $((SEED + 73000)) "$HIGH_PAIRS" "$LOOKS_HIGH" --series-v "$table" --hand-b 1
echo "SERIES DONE: $OUT, champion gen $champ of $((g - 1))"
