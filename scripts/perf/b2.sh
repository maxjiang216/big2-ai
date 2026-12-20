export OMP_WAIT_POLICY=passive
who() { ps aux | grep -E "[b]in/(az_self|eval)|[m]ove_ledger|[t]rain_az" | grep -vE "bash|uv run" | awk '{print "   other job:", $11, $12, $13, $14}' | head -2; }
for r in 1 2 3; do
for c in "f1 --fuser 1" "f0 --fuser 0" "f1h --fuser 1 --fp16 1" "f0h --fuser 0 --fp16 1" "f0hs --fuser 0 --fp16 1 --split 600"; do set -- $c; t=$1; shift; who
AZ_PROF=1 ${OUT:?}/mt.sh ${OUT:?}/match_f z$t-$r 1500 --slots 2048 $@; done; done
python3 ${OUT:?}/same.py ${OUT:?}/base1500.txt ${OUT:?}/z*.txt
