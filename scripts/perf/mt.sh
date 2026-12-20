#!/bin/bash
# mt.sh BIN TAG DEALS [extra]: one match, prints tag, wall, cpu, result
export LD_LIBRARY_PATH=.venv/lib/python3.13/site-packages/nvidia/cu13/lib OMP_NUM_THREADS=1
b=$1 t=$2 d=$3; shift 3
/usr/bin/time -f "%e %U %S %M" -o ${OUT:?}/$t.time nice $b --model-a models/clean_gen3.pt --model-b models/clean_gen2.pt --sims 200 --seed 777 --deals $d --dump ${OUT:?}/$t.txt "$@" > ${OUT:?}/$t.out 2>${OUT:?}/$t.err
read w u s m < ${OUT:?}/$t.time
printf "%-12s wall %6.1f s  cpu %6.1f s  rss %5d MB  %s\n" $t $w $(python3 -c "print($u+$s)") $((m/1024)) "$(grep 'A wins' ${OUT:?}/$t.out)"
