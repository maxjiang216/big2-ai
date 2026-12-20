# Web CPU: value-scale bug, and do different search rules help?

## TL;DR

- Added a post-game replay to the web UI (`web/replay.js`, `Search.explain()`).
- **Found:** the web search mixes scales. The net outputs P(win this hand) and ignores the
  score (its score inputs have zero weight), but terminals are series win chances
  (~0.545 for a typical win at 0-0). Nonterminal lines can look better than winning.
- Fix candidate `convertNet` in `web/mcts.js` (off by default, not shipped yet): map net
  output p to `V(lose now) + p*(V(win now) - V(lose now))`. First test, 160 deals:
  series value 0.5097 +/- 0.0071, hand wins 0.494 +/- 0.034. Using hand wins only
  (`hand`) was worse: 0.4936 +/- 0.0048.
- The first root-rules screen ran on the mixed scale, so it was stopped and is invalid
  (`runs/root-rules-screen.mixed-scale-INVALID.log`).

## Details

Run: `run-exp scale-fixed-queue web/ab_queue.sh`, log `runs/scale-fixed-queue.log`.

1. `ab_scale.mjs mix`: fixed vs shipped, 1000 fresh deals (seed 500000+).
2. `calib.mjs`: 1000 games each vs itself and greedy; opponent-move prediction and
   hand-win estimates against outcomes.
3. `ab_wide.mjs` and 4. `ab_root.mjs`: search rules, 600 deals, **both sides fixed**.
   Compare `wide400*` with `sims400` (same budget).

Read with `python3 web/ab_summary.py LOG` and `python3 web/calib_summary.py LOG`.
Nine rules are compared, so a winner is a candidate: rerun on fresh deals first.

The shipped net predates series mode (trained on 1/0), so its training was consistent.
The June series generations did use it as the self-play player with series terminals, so
"the series objective is inert" rests on mixed-scale play as well as the known zero
columns and no-op weights. Treat that verdict as untested.

`mix` converts values but keeps cPuct 1.5, which lets the prior swamp the now-narrow
values: at 556 fresh deals it was even on series value (0.5022 +/- 0.0035) but won fewer
hands (0.468 +/- 0.017). `mixc` (= `convertNet`) also scales cPuct by the value range.
Run: `run-exp mixc-confirm`, log `runs/mixc-confirm.log`, same deals as stage 1.
Stages 2-4 of the queue use the scaled version. **Ship on `mixc`, not `mix`.**

## Next steps

- If stage 1 confirms, turn `convertNet` on in `web/worker.js` and fix the replay's labels.
- Star1-style pruning: search every root move, prune when the best case for its unseen
  replies cannot beat the leader. Needs the single scale; bounds are V(win now)/V(lose now).
- Retraining: root exploration (none today), occasional random moves played to the end,
  policy target not raw visits if looks are equalised, live score inputs, fixed bombs.

## Full depth-2 search

`web/depth2_cost.mjs`, 965 self-play decisions: net evaluations per decision average 82 for
the shipped search, 356 for every move x every possible reply, 73 with equivalent replies
merged, 38 with Star1 pruning as well (median 31, max 170; same move as unpruned 100%).

`web/ab_d2.mjs` plays that first, then the usual search up to 100 evaluations, and compares
picking by estimate, by a prior/estimate blend, and by phase-2 visits. Both sides use
`convertNet`. Run `d2-search`, log `runs/d2-search.log`, 1000 deals per arm (seed 100000+).

## Depth 2 + eval loses

**See the correction at the end: the overrating below is at least partly a selection effect.**

Picking by estimate after full depth 2: 0.367 +/- 0.039 hands (207 deals); blend and visits
about even. 98 disagreements played out both ways: where the estimate's pick had instinct
under 1%, it claimed 0.62 and won 0.52, the usual pick won 0.79. From 1% up: no difference.

`web/net_metrics.mjs MODEL GAMES SEED` + `net_metrics_summary.py`: per-net health check
(claimed vs real by instinct on forced moves, unlooked moves, opponent prediction, score
sensitivity). Baseline run `net-metrics-v2`, 3000 games (v1 lacked move classes).

Next: fine-tune trial from the shipped net. A = self-play as today, B = depth 2 + eval with
pause-and-resume pruning, C = B + one forced rare move per game. Compare on these metrics.

`mixc` confirmed on 1000 fresh deals: series value 0.5044 +/- 0.0026, hands 0.4925 +/- 0.0127.
`convertNet` is now on in `web/worker.js`, so the replay's series percentages are on one scale.
The disagreement sample grew to 663: under 1% instinct, estimate's pick claimed 0.65 / won
0.59, usual pick claimed 0.54 / won 0.71. Smaller gap than the first 98 suggested, still real.

**Correction.** The disagreement sample only contains moves chosen *because* their estimate
was highest, so "claimed > real" is expected from noise alone (winner's curse) and does not
show that a class of moves is biased. On moves forced at random (`net-metrics-shipped`, first
487 probes) claimed minus real is +0.02, -0.05, -0.06, -0.01, -0.03 across instinct bands, all
within about +/-0.1. So: noise plus selection, not demonstrated bias. The final 777
disagreements (bombs claim 0.72 / win 0.51, unanswerable plays 0.80 / 0.58) carry the same
caveat; bombs and unanswerable plays need their own random-probe rows.

## Interim results when stopped (21:47, 2026-12-19)

Stopped because the opponent model was mistrained (next section).
```
# d2-search
arm        pairs        hand win (95% CI)      series value (95% CI)      z
d2blend      500      0.4940 ±0.0144            0.5023 ±0.0026      1.70
d2visits     478      0.4937 ±0.0156            0.5014 ±0.0027      1.02
d2eval       499      0.3587 ±0.0250            0.4755 ±0.0046    -10.49
# d2-raw-search
arm        pairs        hand win (95% CI)      series value (95% CI)      z
d2blend_raw   244      0.5102 ±0.0238            0.5051 ±0.0046      2.16
d2eval_raw   251      0.3566 ±0.0366            0.4756 ±0.0062     -7.73
# instinct-only
arm        pairs        hand win (95% CI)      series value (95% CI)      z
instinct     507      0.4832 ±0.0158            0.4943 ±0.0032     -3.49
# scale-fixed-queue
arm        pairs        hand win (95% CI)      series value (95% CI)      z
mix         1000      0.4750 ±0.0127            0.5031 ±0.0026      2.31
wide100g     223      0.5112 ±0.0228            0.5024 ±0.0042      1.12
wide400g     180      0.5056 ±0.0299            0.4981 ±0.0064     -0.59
wide400gd2   186      0.4839 ±0.0358            0.4923 ±0.0071     -2.12
wide400gr1   138      0.3623 ±0.0481            0.4690 ±0.0084     -7.21
```

## Root cause candidate: the opponent model never saw forced passes

`az_seq_record.h` recorded no opponent sample when the mover's pass was forced or a play
emptied the hand. The observer cannot see either, so its search does query the net there.
47% of replies in `az_games_gen4` are passes; 22% of those were in the training rows. Result,
1000 self-play games: pass predicted 0.149 / actual 0.351, bomb 0.112 / 0.019.

Fix: record them unless public information leaves one possible move. Also added
`az_selfplay --stats-out` (one row per legal root move) and `nn/selfplay_report.py`, run by
the training loop every generation (`logs/az_metrics.jsonl`).

Test: `scripts/run_hidden_forced_experiment.sh`, run `hidden-forced`, log
`runs/hidden-forced.log`. Same 20k games, two fine-tunes from the champion differing only in
those rows: full vs control, full vs champion, and calibration of each.
