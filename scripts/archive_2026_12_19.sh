#!/usr/bin/env bash
# Archive every run of the clean-data reruns started 2026-12-19.
cd "$(dirname "$0")/.."
N=../big2-ai-nohist
python3 scripts/archive_results.py 2026-12-clean-reruns \
  runs/{hidden-forced,clean-retries,labels-only,label-2x2,search-retest}.log $N/runs/history-comparison.log \
  runs/{net-metrics-v2,instinct-only,d2-search,d2-raw-search,scale-fixed-queue,mixc-confirm}.log \
  --models 'models/az_seq.pt' 'models/hf_*' 'models/hfscr_*' 'models/clean_*' 'models/hist_*' \
  --metrics 'logs/clean_*metrics.jsonl' "$N/logs/hist_*metrics.jsonl" 'data/review/verdicts.jsonl'
