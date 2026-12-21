#!/usr/bin/env bash
# Interpretability snapshot of one net on self-play it never trained on.
#   scripts/interp_gen.sh MODEL DATA_PREFIX OUTDIR
#   e.g. scripts/interp_gen.sh models/climb2_seq_gen20.pt data/climb2_seq_gen23 runs/interp/g20
# Writes OUTDIR/{acts.npz, probes.txt, probes.json, ablate_attn.txt}. ~3 min, mostly CPU (probes).
# Run under scripts/gentle.sh during training. Read probes.txt: a concept the previous net
# had and this one lost (trick state, lead, opp passes) points at a pipeline fault first.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1 DATA=$2 OUT=$3
PY=.venv/bin/python
mkdir -p "$OUT"
$PY -m nn.interp.collect --model "$MODEL" --data "$DATA" --frac 0.5 --out "$OUT/acts.npz"
$PY -m nn.interp.probes "$OUT/acts.npz" --rows 30000 2>&1 | grep -v -e LinAlgWarning -e 'linalg.solve' > "$OUT/probes.txt"
$PY -m nn.interp.ablate_attn --model "$MODEL" --data "$DATA" --games 4000 > "$OUT/ablate_attn.txt"
echo "interp snapshot -> $OUT"
