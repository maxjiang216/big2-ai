# Task: find what still makes a training generation slow

You are looking for speedups in a 2-player Big 2 AlphaZero-style loop: a network plus tree search
plays itself, the games become training data, a new network is trained, and matches decide whether it
replaces the old one. Find changes that cut the wall time of one generation **without making the
data, the network or the match verdicts worse**. Measure; do not guess. "I tried X and it saves
nothing" is a useful result.

The repository is `/home/max/projects/big2-ai-nohist`. Other people are editing it, so work on a
fixed copy of commit `2fa0285`:

```
P=$(mktemp -d /tmp/big2perf.XXXX) && cd /home/max/projects/big2-ai-nohist
git archive 2fa0285 | tar -x -C $P && cd $P
ln -sfn /home/max/projects/big2-ai-nohist/.venv .venv
```

Read data and nets from `/home/max/projects/big2-ai-nohist/data` and `.../models`; never write there.

## Read first

1. `scripts/run_climb.sh`: the loop, with its exact settings. Only what it runs matters.
2. `worklog/2026-12-20-generation-performance.md`: the last speed study. It lists what was sped up,
   what was tried without gain, and untested ideas. Its changes 1 to 3 are already in this code.
3. `scripts/perf/` and `worklog/results/perf-2026-12-20/`: its benchmark scripts and logs.

The study estimated about 35 minutes per generation before its changes and about 20 after. That
second figure was never measured on a whole generation, and several numbers were taken while other jobs were
running. Trust your own measurements over it, and say where you disagree.

## Scope, in order

1. **A fresh time budget.** Time every stage of a generation at the script's real settings: self-play,
   `selfplay_report`, `move_ledger`, `wasted_strength`, training, both matches. Run shorter versions
   and scale up, but say so, and separate startup cost from per-game cost. Include the slow tail,
   when the last games finish and batches get small. Then rank the stages.
2. **Self-play**: `src/datagen/az_selfplay.cpp`, `src/players/az_search/` (`az_search.cpp`,
   `nn_eval.cpp`, `features.h`), `nn/model_az_seq.py`. GPU waiting for CPU or the reverse, batch
   sizes, copies between CPU and GPU, padding, the history cache, precision, locks, memory
   allocation, repeated legal-move generation, work done and then thrown away.
3. **Matches**: `src/datagen/eval_az_match.cpp`. The same questions, plus whether both matches are
   needed at their present size and whether they can share work or stop early.
4. **Training**: `nn/train_az_seq.py`, `nn/dataset_seq.py`. Loading, batch building, GPU use.
5. **The loop itself**: stages that could overlap on one GPU, reports that could run beside other
   work, files written and read again.

Out of scope: `web/`, `az_pi`, `az_ii`, older trainers, series play, buying hardware, cloud machines,
style, and correctness bugs. If you do find a correctness bug, put it in a short separate section.

## Sort every idea into one of three kinds

- **Identical**: the same games, data or verdicts. Show it by comparing outputs.
- **Equivalent**: rounding or ordering differs, the statistics do not. Show the comparison, and
  first measure how much two runs of the *unchanged* program differ from each other.
- **Changes the experiment**: fewer simulations, fewer games, smaller matches, reuse of old visits.
  Report these separately. Say what would have to be tested before adopting them, and never
  count their savings in the main total.

## How to measure

- Machine: 20 CPU threads, RTX 3060 laptop GPU with 6 GB. Before each benchmark run `nvidia-smi` and
  check CPU load; if something else is busy, wait or record it. Never stop a process you did not start.
- It is a laptop: heat changes clock speeds. Alternate old and new runs (A B A B), use at least three
  of each for any claim under 20%, and give the spread, not only the mean.
- Profile before changing anything. `AZ_PROF=1` prints timers; `AZ_PROF=sync` waits for the GPU
  after each step, which makes the split right and the total slower.
- Build prototypes of the most promising ideas in your copy. A measured gain in the real program
  outranks an estimate or a small stand-in test.
- Savings overlap. Measure the best ones together before giving a total.

## Limits

- Do not edit, commit or push anything in the repository. The only files to create there are
  `worklog/PERF-AUDIT-REPORT.md` and, next to it, `worklog/PERF-AUDIT.patch` with your prototypes.
- Build inside your copy with its Makefile. Use `.venv/bin/python`. Do not install anything.
- Do not run a whole climb. Keep each benchmark under about 10 minutes. Short training runs are fine
  if their output stays in your copy.

## Report

Write `worklog/PERF-AUDIT-REPORT.md`:

1. The measured time budget, with the settings and what else was running.
2. Ranked changes. For each: what to change with `file:line`, minutes saved per generation with the
   spread, *measured* or *estimated*, which of the three kinds it is and the evidence, effort and risk,
   and whether it is in the patch.
3. The total with the best changes combined, measured together, and what limits speed after that.
4. Ideas that change the experiment, with the test each one needs.
5. What you tried without gain, and what you did not look at.
6. The exact commands to repeat the main measurements.

**Show your proof in the report.** The reader will act on it without repeating your measurements, so
each change needs:

- the exact old and new commands, the commit or patch section they were built from, and the seeds;
- every individual timing in run order, not only averages, with the GPU and CPU load at the time;
- for *identical* or *equivalent* claims: what was compared, over how many games or rows, how many
  differed, and how much two unchanged runs differ by the same comparison;
- one check that the comparison can fail: break something on purpose and show that it is noticed;
- what you did to try to disprove the gain, and anything still uncertain.

Copy the key output into the report and put the logs and comparison scripts in
`worklog/results/perf-audit-2026-12/` (small text files only), because `/tmp` gets cleared. This
folder is a third allowed place to write. Mark anything without this proof as *unproven*.
