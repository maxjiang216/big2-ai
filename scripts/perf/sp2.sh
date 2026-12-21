export LD_LIBRARY_PATH=.venv/lib/python3.13/site-packages/nvidia/cu13/lib OMP_NUM_THREADS=1 AZ_PROF=1
m() { tag=$1; shift; o=$(ps aux | grep -E '[b]in/(az_self|eval)|[n]n.train|[m]ove_ledger' | grep -vE 'bash|uv run' | awk '{print $11,$12,$13}' | head -1); ${OUT:?}/sp.sh ${OUT:?}/sp_fix $tag $@ > ${OUT:?}/$tag.log 2>&1; echo "$tag $(grep -E 'TOTAL' ${OUT:?}/$tag.log) | $(grep 'batches, whole' ${OUT:?}/$tag.log) | $(grep -E '^user' ${OUT:?}/$tag.log) | other at start: $o"; }
for r in 1 2; do
m Lold-$r 5000 2048 --trim 0
m Ltrim-$r 5000 2048
m Lt16-$r 5000 2048 --fp16 1
m Lt16B-$r 5000 2048 --fp16 1 --batch-target 1500
MODEL=${OUT:?}/pk3.pt m Lpack-$r 5000 2048 --fp16 1
MODEL=${OUT:?}/pk3.pt m LpackB-$r 5000 2048 --fp16 1 --batch-target 1500
done
