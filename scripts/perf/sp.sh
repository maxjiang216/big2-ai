#!/bin/bash
# sp.sh BIN TAG GAMES SLOTS [extra]
b=$1 t=$2 g=$3 s=$4; shift 4

time nice $b --games $g --sims 200 --slots $s --device cuda --seed 555 --model ${MODEL:-models/clean_gen3.pt} --player-out ${OUT:?}/${t}_player.parquet --opp-out ${OUT:?}/${t}_opp.parquet --games-out ${OUT:?}/${t}_games.parquet --stats-out ${OUT:?}/${t}_stats.parquet "$@"
