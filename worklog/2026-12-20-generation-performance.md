# Making a training generation faster

Branch `perf-investigation` (not merged). RTX 3060 laptop, 20 CPU threads.

## Read this first: a data bug

About 90% of the games in every multi-slot self-play generation start from a wrong
position. `Game::shuffle_deal` did not clear the last move, and `az_selfplay` reuses
its `Game` objects. From the second game in a slot on, the opener had to beat the
winning move of the previous game, or pass. The recorded history does not show it.

| data/clean_gen4 (2,048 slots) | games | opening recorded as "free to lead" | starts with a pass (illegal) |
|---|---|---|---|
| first game in each slot | 2,048 | 99.9% | 0.1% |
| all later games | 17,952 | 0.01% | 32.4% |

- clean_gen2 and clean_gen3 show the same: 33.0% and 34.1% of later games start with a pass.
  `climb_seq` was started with the unfixed program.
- `eval_az_match`, `eval_az_series`, `az_regret` and `az_pi_selfplay` reset the game, so
  match results are not affected. The typed_search teacher builds a new simulator per game.
- Not checked: the old `generate_nn_selfplay`, which has the same pattern.
- How much strength it costs has not been measured.
- Fixed by one line in `src/core/game.cpp`. The new test fails without it. With the fix,
  0 of 5,000 games start with a pass, and 99.7% of games repeat exactly between two
  2,048-slot runs (before: 72% in a 1,024-slot test).

It was found because faster and slower versions did not play the same games.
Check for it with `scripts/perf/stale_openings.py data/TAG:2048`.

## Where the time goes now

| Stage | Minutes | Basis |
|---|---|---|
| Self-play, 20,000 games | 15.1 to 16.0 | measured: file times of clean gen 2 and 3 |
| selfplay_report | 0.1 | measured (4 s) |
| move_ledger, 8 threads | 2.8 | estimated from 52,353 of 363,504 rows (22.8 s) plus loading. With 1 thread: about 10 |
| wasted_strength | 0.2 to 0.5 | measured: 28 s on a busy CPU |
| Training, 10 epochs | about 1.3 | estimated: 5 s loading, 5.5 to 5.8 s per epoch measured, plus validation |
| Matches, 4,500 deals | about 15 | estimated from 4 min 49 s to 5 min 24 s per 1,500 deals in the logs |
| **Total** | **about 35** | |

**Self-play waits for the GPU.** The inference thread was busy 98 to 99% of the time and
the 19 search threads mostly waited. In a 3,000-game run: net on leaves 67%, encoding game
histories 18%, copying cached histories 9%. The average batch was 650 to 770 rows.
- Every leaf carried 66 history positions; the longest real one in a batch averaged 18 to 22,
  the mean about 7. The rest was masked out but still computed.
- Search paths are padded too: mean 5.8 moves, longest in the batch 13 to 15.

**Matches wait for one CPU thread that makes many tiny GPU calls.** In an 800-game match
of 101 s, 20 s went to encoding one history at a time and 13 s to the forced-line check at
the end of each decision, also one position at a time. Tree search took roughly 16 s.
The low GPU use seen earlier is consistent with this.

## Ranked changes

Minutes are per generation. Other jobs shared the machine, so treat them as ranges.

| # | Change | Minutes saved | Output | Effort, risk | State |
|---|---|---|---|---|---|
| 0 | Clear the table on a new deal | none | **changed: bug fix** | one line | done, tested |
| 1 | Match: batch the tiny calls, 8 search threads, 2,048 slots, drop unused history | about 8 to 11 (estimated from measured runs) | **identical**: 3,000 of 3,000 games, every run | done; medium code change | on branch |
| 2 | Self-play: drop unused history (`--trim 1`) | 3 to 4.6 (estimated; measured 20% and 30% on 5,000 games) | same maths, rounding differs: 99.7% of games identical, as between two old runs | small | on branch |
| 3 | move_ledger: read each game once | about 2.5 (new: 14 s measured) | **identical report**, all 46 lines; probabilities within 1e-6 | small | on branch |
| 4 | Self-play: half precision (`--fp16 1`), on top of 2 | 1 to 2 (estimated; measured 9% and 17%) | statistically equivalent, not identical | small | on branch, off by default |
| 5 | Self-play: no work on path padding, batches of 1,500, on top of 4 | 0.6 to 1.4 (estimated; measured 6% and 16%) | statistically equivalent | small to medium; net must be re-exported | test script only |
| 6 | Judge matches by deals, not games | 0 to 5 (estimated) | **changed decision rule** | small | simulated only |

Changes 1 to 3 would take a generation from about 35 to about 20 minutes; with 4 and 5,
about 17. Both totals are estimates.

### Measurements

Match, 1,500 deals, same nets and seed:

| Version | Seconds | Other GPU jobs |
|---|---|---|
| old | 392, 454 | yes |
| new, 2,048 slots | 94, 121, 115, 137, 115, 135, 203 | yes; self-play during the last |
| new, 3,000 slots | 91, 108 | yes |

In the one back-to-back comparison: 135 s, then old 454 s, then 203 s. A 3,000-deal match
took 378 s while the climb's self-play was using the GPU.

Self-play, 5,000 games, 2,048 slots, bug fixed:

| Version | Run 1 | Run 2 (CPU also busy) |
|---|---|---|
| old | 233 s | 227 s |
| 2: drop unused history | 164 s | 182 s |
| 2 + 4 | 136 s | 166 s |
| 2 + 4, batches of 1,500 | 130 s | 171 s |
| 2 + 4 + 5 | 115 s | 156 s |

### How equivalence was checked

- Match: every move of every game compared, with different slot counts.
- Self-play: same seed. The first decision of a game is the same position in every run.
  Half precision moved 0.9% of the visits there and changed 3% of first moves. Game
  length (17.9), rows, mean value and visit concentration agree; so do the loader's checks.
- Half precision on both sides of a match left 94 to 95% of 3,000 games fully identical and
  changed at most 7 results: 1,501 or 1,502 wins against 1,502. A half against full
  precision match was not played; do one before adopting 4 or 5.

## The promotion rule is too strict (a decision, not a speedup)

The climb promotes when the Wilson interval over games is above 50%. It treats the two
games of a deal as independent, but most deals split 1-1, so the real error is about half
as large (variance 3.4 to 4.5 times smaller in the champion matches).

- clean gen 2 was rejected at 51.0%. Counted by deals it won 100 and lost 69, which is
  2.4 standard errors above even.
- Simulated, 13% of deals decisive, a net that truly wins 51.0%:

| Rule | Promotes the 51.0% net | Promotes an equal net | Deals |
|---|---|---|---|
| now | 25% | under 0.1% | 3,000 |
| by deals, fixed size | 61% | 2.4% | 1,500 |
| by deals, fixed size | 89% | 2.5% | 3,000 |
| sequential test, looks every 300 deals | 74% | 1.0% | 2,079 on average |

With a patience of 3, the present rule can stop the climb while nets are still improving.
The sequential test (SPRT on decisive deals) may be checked after every block; repeating the
ordinary test may not. Blocks must be judged in deal order, because short games finish first.

## Tried, little or no gain

- Keeping search-tree nodes in the GPU cache, so only the newest move is computed: in a
  timing stand-in about as fast as change 5 (9.2 against 9.6 ms for 2,000 rows), for far
  more work and memory.
- Half precision in matches: 91 to 188 s against 115 to 137 s. No reliable gain.
- Splitting batches by path length: no reliable gain.
- Turning off TorchScript's kernel fuser: no clear difference.
- More than 2,048 match slots: a few percent, and 3.4 GB of memory instead of 2.8 GB.
- Training: 2 of every 5.5 s is building batches. At about a minute in total, not worth work now.

## Ideas not tested

- Stop counting reused visits as free: the search adds 200 new simulations to a reused tree.
  A cap on the total would save time but **changes the training data**.
- Playing the two matches at once, or a smaller reference match against `az_seq.pt`.
- Forced moves are already skipped, and the tree is already reused. Sharing evaluations
  between equal positions is wrong here, because the net also reads the move history.

## Recommended order

1. Decide about the affected data, apply the bug fix, then rebuild.
2. Apply 1, 2 and 3. Run matches with `--slots 2048` and `OMP_WAIT_POLICY=passive`.
3. Choose the promotion rule before the next climb, not during one.
4. Play half against full precision, then consider 4 and 5.

## Reproduce

Logs: `worklog/results/perf-2026-12-20/`. Scripts: `scripts/perf/` (set OUT to an empty
folder; they expect the binaries named there). `AZ_PROF=1` prints timers; `AZ_PROF=sync` also
waits for the GPU after each step. `--batch-small 0 --trim 0` gives the old match path and
`--trim 0` the old self-play path. Benchmarks used `clean_gen3` and `clean_gen2`, 200 sims.
