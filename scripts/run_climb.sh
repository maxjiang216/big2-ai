#!/usr/bin/env bash
# Train one net by self-play until it stops improving: PATIENCE generations in a row
# that fail to beat the champion. A net is promoted when its share of swept deals (both games
# won) has a Wilson lower bound > 0.5: the two games of a deal are not independent.
# Resumable: run it again with the same OUT and it redoes only the unfinished generation.
#   OUT=climb2_seq NET=seq FROM=climb_seq FROM_GEN=6 SEED=100000 scripts/run_climb.sh   # go on from a champion
#   OUT=climb_nohist NET=nohist scripts/run_climb.sh                   # from typed_search games
# Starting FROM a champion copies the net only: its old games are not trained on.
# SEED shifts every seed, so that a new climb gets new games and deals.
# 10 epochs at 1e-4: scripts/finetune_check.py; the old 30 at 3e-4 stopped helping after one.
# Every generation also plays the fixed reference net models/az_seq.pt, the scale for "how high".
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
OUT=${OUT:?} NET=${NET:-seq} FROM=${FROM:-} FROM_GEN=${FROM_GEN:-0} PATIENCE=${PATIENCE:-3} MAX_GEN=${MAX_GEN:-40} SEED=${SEED:-0}
GAMES=${GAMES:-20000} TEACHER_GAMES=${TEACHER_GAMES:-50000} EPOCHS=${EPOCHS:-10} LR=${LR:-1e-4} DEALS=${DEALS:-1500} CHAMP_DEALS=${CHAMP_DEALS:-3000}
TEACHER_EPOCHS=${TEACHER_EPOCHS:-30}
PY=.venv/bin/python CHAMP=models/${OUT}_champ.pt STATE=logs/$OUT.state
mkdir -p logs

match() {  # match A B SEED [DEALS]: prints the result; succeeds if A sweeps significantly more deals
  echo "== $1 vs $2"
  local r; r=$(bin/eval_az_match --model-a "$1" --model-b "$2" --deals "${4:-$DEALS}" --sims 200 --slots 2048 --seed "$3" 2>&1 | grep -E "A wins|[Ss]weep|SWEEPS")
  [[ $r == *"A wins"*"sweeps: A="* ]] || { echo "ABORT: match failed"; exit 1; }
  echo "$r"
  [[ $r == *"A SWEEPS significantly more than B"* ]]
}
train() {  # train OUTFILE ARGS...; writes OUTFILE only when finished
  local out=$1; shift
  # Later --epochs/--lr win, so the from-scratch start can ask for its own.
  rm -f "$out.part"
  $PY -m nn.train_az_seq --net "$NET" --batch-games 256 --seed 0 --epochs "$EPOCHS" --out "$out.part" "$@" 2>&1 | grep -E '\[seq\]|Error'
  # The trainer saves after every improvement, so a crash can leave a usable-looking file.
  local rc=${PIPESTATUS[0]}
  ((rc == 0)) && [[ -s $out.part ]] || { echo "ABORT: training $out failed (exit $rc)"; exit 1; }
  mv "$out.part" "$out" || { echo "ABORT: cannot write $out"; exit 1; }
}
promote() {  # promote MODEL: the champion is either the old file or the complete new one
  cp "$1" "$CHAMP.part" && mv "$CHAMP.part" "$CHAMP" || { echo "ABORT: cannot promote $1"; exit 1; }
}

if [[ ! -f $STATE ]]; then
  if [[ -n $FROM ]]; then
    promote "models/${FROM}_champ.pt"
  else
    T=data/${OUT}_teacher
    bin/az_selfplay --teacher typed_search --games "$TEACHER_GAMES" --seed $((SEED + 9000)) \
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
  bin/az_selfplay --games "$GAMES" --sims 200 --slots 2048 --device cuda --seed $((SEED + 20000 + g)) --model "$CHAMP" \
    --player-out ${d}_player.parquet --opp-out ${d}_opp.parquet --games-out ${d}_games.parquet \
    --stats-out ${d}_stats.parquet || { echo "ABORT: self-play failed"; exit 1; }
  # Nothing is on the table at the start of a game, so nobody may open with a pass.
  $PY -c 'import sys, pyarrow.parquet as pq
m = pq.read_table(sys.argv[1], columns=["moves"])["moves"].to_pylist()
bad = sum(x[0] == 0 for x in m)
print(f"opening check: {bad} of {len(m)} games start with a pass")
sys.exit(bad > 0 or not m)' ${d}_games.parquet || { echo "ABORT: illegal openings"; exit 1; }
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
  match "$m" models/az_seq.pt $((SEED + 40000 + g))
  if match "$m" "$CHAMP" $((SEED + 30000 + g)) "$CHAMP_DEALS"; then
    promote "$m"; misses=0; echo "PROMOTED gen$g"
  else
    misses=$((misses + 1)); echo "gen$g not promoted"
  fi
  g=$((g + 1)); echo "$g $misses" > "$STATE"
done
echo "CLIMB DONE: $OUT stopped before generation $g after $misses without progress"
