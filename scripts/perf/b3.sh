export OMP_WAIT_POLICY=passive
${OUT:?}/mt.sh bin/eval_az_match y1 1500 --slots 2048
${OUT:?}/mt.sh ${OUT:?}/match_base yb 1500
${OUT:?}/mt.sh bin/eval_az_match y2 1500 --slots 2048
${OUT:?}/mt.sh bin/eval_az_match y3000 3000 --slots 2048
python3 ${OUT:?}/same.py ${OUT:?}/yb.txt ${OUT:?}/y1.txt ${OUT:?}/y2.txt
