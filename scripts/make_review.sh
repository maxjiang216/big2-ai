#!/usr/bin/env bash
# Build a review queue: self-play with a net, then pick its oddest decisions.
#   scripts/make_review.sh [model.onnx] [games] [positions per reason]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$(realpath "${1:-web/model.onnx}") GAMES=${2:-80} PER=${3:-3} SEED=${SEED:-$RANDOM}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
for ((i = 0; i < 8; i++)); do
  nice -n 10 node web/review_pick.mjs play "$MODEL" $(((GAMES + 7) / 8)) $((SEED * 1000 + i * 100)) > "$tmp/$i" &
done
wait
node web/review_pick.mjs pick "$PER" "$tmp"/* > web/review-data.json.tmp
mv web/review-data.json.tmp web/review-data.json
node -e "const d=JSON.parse(require('fs').readFileSync('web/review-data.json'));console.log(d.items.length+' positions from '+d.games.length+' games')"
