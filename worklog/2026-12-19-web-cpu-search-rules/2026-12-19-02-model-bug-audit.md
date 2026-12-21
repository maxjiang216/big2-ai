# Which models were trained on bad data (2026-12-19)

Checked by comparing saved labels with winners per game (`SeqData` now asserts this) and by
tracing each training set in the notes and logs. Evaluation matches do not use these labels.

Bugs:
- **L, scrambled results.** `backfill_values` stamped a finished game's result on every row
  from that game's start to the end of the worker's shared list, including other games' rows.
  Present since the first search self-play commit (4a32c93, 2026-05-31). Value, q_a, margin.
- **P, hidden forced turns missing.** Opponent rows skipped forced passes and winning plays.
- **W, proven wins missing.** No value row at leads with a proven win, though the search asks
  the net about them inside the tree. Minor.
- **B, bomb rule.** J/Q/K bombs unbeatable, 10s only beaten by A. Fixed e1f1e02, 2026-08-08.

Everything below predates the B fix. Value-label consistency per game in brackets.

| Model / run | Training data | L | P, W | Verdict |
|---|---|---|---|---|
| `az_seq` = `az_seq_gen0` = web model | typed_search games (100%) | no | yes | valid, weak opponent model |
| `az_seq_gen0_nomem` (memory ablation) | same | no | yes | fair for these labels; retry after P |
| May MLP self-play, 10 gens x 2 (EXPERIMENT_V1) | self-play, same code | yes (by code; data gone) | yes | conclusion void |
| `az_seq_gen1..3` | self-play gens (16-17%) + gen0 | yes | yes | conclusion void, retry first |
| `az_seq_gen5`, `gen5_warm` (series) | gen5 (5%) + older | yes | yes | conclusion void |
| `az_seq_seriesv` | 100k boundary games (2%) | yes | yes | conclusion void; val loss = coin flip is what L produces |
| margin / opponent-hand aux heads | `az_aux` (23%), `az_champ_sp` (4%) | yes | yes | margin void; hand target itself was right |
| `az_ii_gen1` | PI distillation (100%) | no | yes | valid |
| `az_ii_gen2`, `_noaux` | `az_ii_sp_gen2` (5%) | yes | yes | "self-play regresses" void |
| `az_ii_c`, `_noaux` | `az_champ_sp` (4%) | yes | yes | "aux heads are neutral" void |
| `az_ii_belief` / `az_pimc` | `pimc_belief` (17%) | no, belief target only | yes (P) | roughly valid; hands that had to pass under-represented |
| `az_pi` gens 1-16, `az_pi_series` gens 1-11 | own per-game rows | no | n/a, sees both hands | valid apart from B |
| `gen120` (no-search net) | stores winner once per game | no | not checked | not affected by L |

Also void: "value is confidently wrong off-distribution (0.49 -> 1.03 loss)"; the script's
documented input is gen1 self-play, whose labels were random. Same for "equal players make near coin-flip
outcomes" (gen1 value loss 0.639 against a ceiling of 0.693).

Still standing: 24x more search gave no gain on gen0 (a match result, though with P in the net).

Retry order:
1. `az_seq` self-play from gen0, clean data (run `hidden-forced`).
2. Memory ablation and aux heads on that clean data: training only, no new games.
3. Series objective, also fixing the zeroed score inputs and mixed value scale.
4. `az_ii` self-play fine-tune from `az_ii_gen1`.
Not worth repeating for L: `az_pi`, `az_pimc`, `az_ii_gen1`.

Check after the fix, 1000 fresh games (`scripts/audit_training_rows.py`): labels match the winner
100%. The gen0 net, scored on every opponent reply to a single, pass expected / real: 3 0.05/0.04,
10 0.09/0.17, Q 0.13/0.36, K 0.21/0.49, A 0.32/0.77, 2 0.33/0.97. Its win estimate after leading
an A is 0.41 (real 0.58), after a 2 0.37 (real 0.66). Proven wins: estimate 0.90, should be 1.

Run `hidden-forced`: `scripts/run_hidden_forced_experiment.sh`, 20k games, 30 epochs per net.
Both nets have clean labels; they differ only in P. Read full vs champion for "does clean
self-play improve", full vs control for "does P matter".

Randomly forced moves, gen0 net (`runs/net-metrics-v2.log`, 2559 moves, claimed minus real win
rate): reply possible -0.062 +-0.018, no reply possible +0.003 +-0.075, passing +0.034 +-0.038.
Passing against the usual move from the same deal: +0.115 +-0.046. Fits P: plays are underrated
when the opponent might be stuck. Rerun on the `hidden-forced` nets to confirm.

Result: full vs champion 0.592 [0.574, 0.609]; full vs control 0.581 [0.563, 0.598]. Calibration,
500 games each: reply log loss 1.283 full, 1.492 control, 1.803 gen0. Full overpredicts passes
(0.427 / 0.356) and its searched estimates are +0.151 high (control +0.079, gen0 +0.028).
Control vs champion was not played: run `labels-only`, queued after `clean-retries`.

Run `clean-retries`: `scripts/run_clean_retries.sh`, starts when `hidden-forced` finishes. Generations
2-4, auxiliary heads on/off, memory on/off (loss only), `az_ii` self-play fine-tune. Look for
PROMOTED lines and each generation against `models/az_seq.pt`. Series nets not included.

Equally safe plays (`scripts/wasted_strength.py data/hf 3000`, gen0 at 200 sims): where the favourite
had a weaker same-shape alternative beaten by exactly the same cards, the stronger one was the
favourite 18.0% of the time (chance 51%): full house 41%, triple 40%, pair 32%, single 9%. 1,753
cases in 3,000 games. Idea from a user verdict in the review queue. Baseline for later generations.

Note: gen 1's rematch in `clean-retries` (0.592 again, 1776/3000) is NOT an independent
confirmation. Seeds 99 and 101 shared 1,498 of 1,500 deals. Fixed before gen 2's match.
Bombs (`scripts/broken_bombs.py data/hf 20000`, gen0): with a bomb in hand and another option, the
favourite breaks it 1.3% of the time when leading, 2.7% when answering (instinct 12.5%, 10.7%).
