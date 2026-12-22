#!/usr/bin/env bash
# Train one net by self-play until it stops improving. After PATIENCE generations in a row
# that fail to beat the champion, later ones get twice the games, up to MAX_GAMES; the climb
# ends when PATIENCE generations of MAX_GAMES fail too. A net is promoted when its share of swept deals (both games
# won) has a Wilson lower bound > 0.5: the two games of a deal are not independent.
# Resumable: run it again with the same OUT and it redoes only the unfinished generation.
# Search everywhere: depth 2 with breadth, SIMS looks (SearchConfig::broad).
# logs/OUT_progress.tsv has one line per generation: column -t -s $'\t' logs/OUT_progress.tsv
# Every HEADROOM_EVERY generations the champion also plays itself with 1500 looks against
# SIMS: a growing gain means that a better net makes more search worth its time.
#   OUT=climb2_seq NET=seq FROM=climb_seq FROM_GEN=6 SEED=100000 scripts/run_climb.sh   # go on from a champion
#   OUT=climb_nohist NET=nohist scripts/run_climb.sh                   # from typed_search games
# Starting FROM a champion copies the net only: its old games are not trained on.
# LOOKS_MAX > SIMS: on a plateau double the looks (up to LOOKS_MAX) instead of the games; the state
# file keeps the current looks, so a resumed climb carries on at them.
# STOP_AT (a date, e.g. "08:00 tomorrow"): start no generation that would end after it, judging by
# the last one's length (doubled after the looks double).
#   LOOKS_MAX=6400 STOP_AT="08:00 tomorrow" OUT=climb2_seq SIMS=400 GAMES=40000 scripts/run_climb.sh
# SEED shifts every seed, so that a new climb gets new games and deals.
# 10 epochs at 1e-4: scripts/finetune_check.py; the old 30 at 3e-4 stopped helping after one.
# Every generation also plays the fixed reference net models/az_seq.pt, the scale for "how high".
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive
OUT=${OUT:?} NET=${NET:-seq} FROM=${FROM:-} FROM_GEN=${FROM_GEN:-0} PATIENCE=${PATIENCE:-3} MAX_GEN=${MAX_GEN:-40} SEED=${SEED:-0}
GAMES=${GAMES:-20000} MAX_GAMES=${MAX_GAMES:-80000} SIMS=${SIMS:-200} HEADROOM_EVERY=${HEADROOM_EVERY:-5} TEACHER_GAMES=${TEACHER_GAMES:-50000} EPOCHS=${EPOCHS:-10} LR=${LR:-1e-4} DEALS=${DEALS:-1500} CHAMP_DEALS=${CHAMP_DEALS:-3000}
TEACHER_EPOCHS=${TEACHER_EPOCHS:-30}
# Self-play samples the played move at PLAY_TAU (sharper); the policy target keeps tau 0.0455.
# At 0.0455 gen 9 played the best move 65% of the time (scripts/selfplay_move_loss.py).
PLAY_TAU=${PLAY_TAU:-0.015}
# SP_BIN / SP_FLAGS: self-play binary dir and extra search flags (e.g. "--stop-k 1.5 --frontier 1").
PY=.venv/bin/python CHAMP=models/${OUT}_champ.pt STATE=logs/$OUT.state PROGRESS=logs/${OUT}_progress.tsv
REF=models/az_seq_group.pt
# Games played at once shrink as the looks grow (the user asked for it after the laptop went down at
# 800 looks on 2026-12-20): slots x looks stays at 2048 x 400, so 1024 at 800, 512 at 1600, floor 128.
search() {  # search LOOKS: the shared search flags for that many looks
  local s=$((2048 * 400 / $1)); ((s > 2048)) && s=2048; ((s < 128)) && s=128
  echo "--fuser 0 --slots $s --threads 8 --device cuda"
}
mkdir -p logs
# The same net as models/az_seq.pt, saved with the entry point for shared rows.
[[ -s $REF ]] || $PY -m scripts.reexport_seq models/az_seq.pt "$REF" || { echo "ABORT: no reference net"; exit 1; }

match() {  # match A B SEED [DEALS] [LOOKS OF A]: prints the result; succeeds if A sweeps significantly more deals
  echo "== $1 vs $2${5:+, $5 looks against $SIMS}"
  local r; r=$(bin/eval_az_match --model-a "$1" --model-b "$2" --deals "${4:-$DEALS}" --sims "${5:-$SIMS}" --sims-b "$SIMS" --seed "$3" $(search $((${5:-$SIMS} > SIMS ? ${5:-$SIMS} : SIMS))) \
    --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 2>&1 | grep -E "A wins|[Ss]weep|SWEEPS")
  [[ $r == *"A wins"*"sweeps: A="* ]] || { echo "ABORT: match failed"; exit 1; }
  echo "$r"
  # For the progress table: win rate and deals swept, as 0.515 (138-94).
  score=$(sed -nE 's/.*A wins [0-9]+ \/ [0-9]+ = ([0-9.]+).*/\1/p; s/^sweeps: A=([0-9]+) +B=([0-9]+).*/(\1-\2)/p' <<< "$r" | paste -sd' ')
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
save_state() {  # save_state FIELDS...: replaced whole, never half written
  echo "$*" > "$STATE.part" && mv "$STATE.part" "$STATE" || { echo "ABORT: cannot write $STATE"; exit 1; }
}

if [[ ! -f $STATE ]]; then
  if [[ -n $FROM ]]; then
    $PY -m scripts.reexport_seq "models/${FROM}_champ.pt" "models/${OUT}_start.pt" || { echo "ABORT: cannot load $FROM"; exit 1; }
    promote "models/${OUT}_start.pt"
  else
    T=data/${OUT}_teacher
    bin/az_selfplay --teacher typed_search --games "$TEACHER_GAMES" --seed $((SEED + 9000)) \
      --player-out ${T}_player.parquet --opp-out ${T}_opp.parquet --games-out ${T}_games.parquet || exit 1
    train "$CHAMP" --games-data ${T}_games.parquet --player-data ${T}_player.parquet --opp-data ${T}_opp.parquet --epochs "$TEACHER_EPOCHS"
    cp "$CHAMP" models/${OUT}_gen0.pt
  fi
  save_state "$((FROM_GEN + 1)) 0 $GAMES"
  printf 'gen\tgames\tminutes\tvs champion (swept)\tvs reference (swept)\tpromoted\t1500 looks (swept)\n' > "$PROGRESS"
fi
read -r g misses games looks pending < "$STATE"
# A promotion is recorded (next generation plus the winning model) before the champion file
# changes, so an interruption in between finishes the promotion here instead of training the
# same generation again from the new champion (audit 2, finding 2).
if [[ -n ${pending:-} ]]; then
  echo "finishing the promotion of $pending"; promote "$pending"; save_state "$g $misses $games $looks"
fi
games=${games:-$GAMES} SIMS=${looks:-$SIMS} LOOKS_MAX=${LOOKS_MAX:-0} last_len=0
deadline=$([[ -n ${STOP_AT:-} ]] && date -d "$STOP_AT" +%s || echo 0)
while :; do
  if ((misses >= PATIENCE && LOOKS_MAX > SIMS)); then
    SIMS=$((SIMS * 2 < LOOKS_MAX ? SIMS * 2 : LOOKS_MAX)) misses=0 last_len=$((last_len * 2))
    echo "no progress: $SIMS looks from here on"
    save_state "$g $misses $games $SIMS"
  fi
  ((misses < PATIENCE && g <= MAX_GEN)) || break
  if ((deadline > 0 && $(date +%s) + last_len > deadline)); then
    echo "STOP_AT: generation $g would end after $(date -d @$deadline '+%F %T')"; break
  fi
  d=data/${OUT}_gen$g m=models/${OUT}_gen$g.pt
  echo "######## $OUT generation $g, $games games, $SIMS looks, $misses without progress  $(date '+%F %T')"
  began=$SECONDS more_looks=-
  ${SP_BIN:-bin}/az_selfplay --games "$games" --sims "$SIMS" --depth2 1 --blocks 1 --broad 1 $(search "$SIMS") ${SP_FLAGS:-} --seed $((SEED + 20000 + g)) --model "$CHAMP" --play-tau "$PLAY_TAU" \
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
  $PY scripts/selfplay_move_loss.py ${d}_stats.parquet | head -4
  $PY scripts/wasted_strength.py "$d" 3000
  G=() P=() O=()
  for ((i = g; i >= 1 && i > g - 3; i--)); do
    [[ -e data/${OUT}_gen${i}_games.parquet ]] || continue
    G+=(data/${OUT}_gen${i}_games.parquet); P+=(data/${OUT}_gen${i}_player.parquet); O+=(data/${OUT}_gen${i}_opp.parquet)
  done
  train "$m" --games-data "${G[@]}" --player-data "${P[@]}" --opp-data "${O[@]}" --mix-decay 0.5 --lr "$LR" --init "$CHAMP"
  match "$m" "$REF" $((SEED + 40000 + g)); vs_ref=$score
  if match "$m" "$CHAMP" $((SEED + 30000 + g)) "$CHAMP_DEALS"; then
    vs_champ=$score promoted=yes
    misses=0; save_state "$((g + 1)) 0 $games $SIMS $m"; promote "$m"; echo "PROMOTED gen$g"
  else
    vs_champ=$score promoted=no
    misses=$((misses + 1)); echo "gen$g not promoted"
  fi
  if ((HEADROOM_EVERY > 0 && g % HEADROOM_EVERY == 0 && SIMS < 1500)); then
    match "$CHAMP" "$CHAMP" $((SEED + 50000 + g)) "$DEALS" 1500; more_looks=$score
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$g" "$games@$SIMS" $(((SECONDS - began + 30) / 60)) "$vs_champ" "$vs_ref" "$promoted" "$more_looks" >> "$PROGRESS"
  last_len=$((SECONDS - began))
  if ((misses >= PATIENCE && LOOKS_MAX <= SIMS && games < MAX_GAMES)); then
    games=$((games * 2 < MAX_GAMES ? games * 2 : MAX_GAMES)) misses=0
    echo "no progress: $games games per generation from here on"
  fi
  g=$((g + 1)); save_state "$g $misses $games $SIMS"
done
echo "CLIMB DONE: $OUT stopped before generation $g after $misses without progress"
