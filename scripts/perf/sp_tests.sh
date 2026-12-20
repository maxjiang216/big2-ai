export LD_LIBRARY_PATH=.venv/lib/python3.13/site-packages/nvidia/cu13/lib OMP_NUM_THREADS=1 AZ_PROF=1
m() { tag=$1; shift; ${OUT:?}/sp.sh $1 $tag ${@:2} > ${OUT:?}/$tag.log 2>&1; echo "$tag $(grep -E 'TOTAL' ${OUT:?}/$tag.log) | batches $(grep 'batches, whole' ${OUT:?}/$tag.log) | $(grep -E '^user' ${OUT:?}/$tag.log) | other: $(ps aux | grep -E '[b]in/(az_self|eval)|[p]ython3 -m' | awk '{print $11,$12,$13}' | head -1)"; }
for r in 1 2; do
m old-$r ${OUT:?}/sp_base 2000 1024
m trim-$r ${OUT:?}/sp_f 2000 1024
m trimB-$r ${OUT:?}/sp_f 2000 1024 --batch-target 1000
m trim16-$r ${OUT:?}/sp_f 2000 1024 --fp16 1
m trim16B-$r ${OUT:?}/sp_f 2000 1024 --fp16 1 --batch-target 1000
MODEL=${OUT:?}/pk3.pt m pack16B-$r ${OUT:?}/sp_f 2000 1024 --fp16 1 --batch-target 1000
done
