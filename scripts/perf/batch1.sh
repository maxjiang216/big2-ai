export OMP_WAIT_POLICY=passive
for r in 1 2; do
for sl in 512 1024 2048 3000; do ps aux | grep -E "bin/(az_self|eval)|python.*(nn|scripts)[./]" | grep -vE "grep|review_server" | cut -c66-120; ${OUT:?}/mt.sh ${OUT:?}/match_new n$sl-$r 1500 --slots $sl; done
${OUT:?}/mt.sh ${OUT:?}/match_new n3000fp-$r 1500 --slots 3000 --fp16 1
${OUT:?}/mt.sh ${OUT:?}/match_new n3000fps-$r 1500 --slots 3000 --fp16 1 --split 600
done
${OUT:?}/mt.sh ${OUT:?}/match_base base1500 1500
python3 ${OUT:?}/same.py ${OUT:?}/base1500.txt ${OUT:?}/n*-*.txt
