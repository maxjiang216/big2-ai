# Big 2 climb correctness audit

> **Note added after the audit (2026-12-20).** Finding 1 is not a bug. In a series the last winner
> opens, so the opener is close to random, and single games model that on purpose: a fixed seat with
> random hands is the same as a random opener. Only a series' first game needs the 3 of spades rule,
> and the user expects its inferential value to be very low. Findings 2 to 7 are fixed.

Audited `no-history` at `2fa0285`, including the active paths changed in `64bc849`. Measurements refer to the 5,000 games in `data/smoke_climb_gen7_*.parquet` unless stated otherwise. I used the saved champion for inference. I ran no training or climb.

**The clearest rules error is who opens.** Two search errors also change the value of a reply that empties the opponent's hand. The large average search bias mainly follows from maximizing at every player node while sampling in actual play. The excess pass prediction is real model miscalibration. Independent replay found no new corruption of the game outcomes or joins.

Tests below use `D=/tmp/big2audit.ehmL` and `PY=.venv/bin/python` from the checkout root, with `D`, `PYTHONPATH=$PWD`, `PYTHONDONTWRITEBYTECODE=1` and `OMP_NUM_THREADS=1` exported. The temporary tests are local and may disappear when /tmp is cleared. Each finding includes a regression case that can be recreated without those files.

## Findings in priority order

### 1. The lead is independent of the hand — confirmed

`src/core/game.cpp:24-42` discards suit identity and sets seat 0 to move, `src/datagen/az_selfplay.cpp:339-345` selects seat 0 whenever the series sampler is off, and both `src/simulation/game_simulator.cpp:42` and `src/datagen/eval_az_match.cpp:233-240` accept that default despite `RULES.md:27`.

**Evidence and effect.** `$PY $D/replay.py`, `$PY $D/extra.py` and `$PY $D/info.py` gave 5,000/5,000 neural and 500/500 fresh teacher games opened by seat 0. Seat 1 held **all four threes in 43 neural games**, including game 28, where seat 0 opened with a single ten. These openings are impossible for any suit assignment. For the rest we cannot recover the actual suits. Weighting each rank's seat-1 count by 1/4 and by the probability that every lower spade was unused gives 2,496.06 expected seat-1 openings through K alone. This is an expectation, not a count of provable errors.

Renaming seat 0 as the opener does not reproduce the distribution. The observed opener averaged 1.337 threes, the follower 1.323. Under the rule the opener should average `(2/3)(1+15×3/47)+(1/3)(16×3/47) = 1.645`. This affects the information conveyed by the first move throughout bootstrap, self-play and evaluation. Both nets still get each seat in the paired match. I found no evidence of credit favoring net A.

**Fix and test.** Determine the opener as part of dealing, retain it in all three callers and use the same opener on both swaps. Either retain suit identities or sample them conditional on the rank counts. The existing helper at `src/core/series.cpp:72-98` only scans 3 through K. Specify which A and 2 suits survive before relying on it for the rare fallback. Force all threes into seat 1, then test an unused 3♠ and a dealt 4♠. Check the conditional opener count over many deals. Keep the separate empty-table reset.

### 2. Search merges a game-ending bomb with a continuing bomb — confirmed

`src/players/typed_search/move_grouping.cpp:131-144` groups all bombs of a rank and `src/players/az_search/az_search.cpp:225-265,399-409` gives their full probability to one representative even when only some members empty the opponent's hand.

**Evidence.** `$D/bin/probe` used a searcher holding AAA after KK, facing five cards. Assign 0.4 to bare 3333 and 0.2 each to 3333 with a 4, 5 or 6. After the bare bomb AAA wins immediately. Every attached bomb ends the game before AAA can answer. The exact win probability under these synthetic logits is 0.4. After 200 simulations the output was `bomb train=0 expected .4 got 1` and `bomb train=1 expected .4 got 0` (seed 1). The latter is a single random draw. Sampling representatives can average out across draws, but the search freezes that draw. The match always picks the largest individual probability.

**Effect.** Replay found 2,259/83,999 public turns in 1,600 games admitting such a mixture, counting AAA at four cards too. The champion assigned about 90.45 expected moves in total to the affected groups (`$PY $D/metrics.py`). This measures exposure, not 2,259 changed choices. A real player with five cards including a quad will take the immediate win. The test deliberately gives a learned model some probability on the bare move. Equivalent response ranks cannot justify skipping terminal detection.

**Fix and test.** Split bomb groups by cards spent, at least by whether the move goes out, before selecting a representative. Assert separate continuation and terminal probabilities in the fixture, repeat with AAA plus a kicker, and check both search modes.

### 3. Known terminal losses retain a positive learned value until visited — confirmed

`src/players/az_search/az_search.cpp:261-266,452-461` uses the network's per-move estimate for every unexpanded opponent edge even if the public card count proves the opponent wins immediately.

**Evidence.** In `$D/bin/probe` the searcher has a 3 left after playing an ace. The opponent has one card, with pass probability .75 and 2 probability .25. A pass lets us go out, a 2 ends the game. Supplying q(pass)=1 and q(2)=.8 gave `endgame 2 0.95` and `endgame 200 0.75`. The correct answer is .75 as soon as those alternatives are known. Visiting the 2 fixes the error locally. Many interior nodes never receive that visit.

**Effect.** In the 1,536-root experiment below, 118,705 expanded opponent nodes had 74,125 unvisited hand-emptying edges. Recomputing only those edges as losses on the frozen trees lowered 1,108 root values by over 0.00001. Mean reduction was **0.099 percentage points**, max 1.51 points. This cannot explain eight points on that sample. Changes to the subsequent search path were not measured.

**Fix and test.** After separating terminal groups, set the baseline for an opponent move spending `opp_size` to the known loss value at expansion. Assert .75 at two and 200 simulations even with an intentionally wrong q head.

### 4. An interrupted trainer can publish a candidate — confirmed with failure injection

`scripts/run_climb.sh:12,28-35` ignores the trainer pipeline's exit status and accepts any nonempty partial checkpoint, which `nn/train_az_seq.py:244-246` can already have written after the first validation.

**Evidence and effect.** `bash $D/check.sh` ran the extracted shell function in /tmp with a stand-in that wrote an epoch-one file and exited 1 in epoch two. Output was `RuntimeError: failure in epoch2` followed by `status=0 published=epoch1`. A valid earlier checkpoint can thus enter matches and promotion after failed training. No such failure was observed in the rehearsal. A separate suspected failure path is that the promotion copy at line 74 is unchecked, so a failed copy could still reset patience and print PROMOTED.

**Fix and test.** Explicitly abort on trainer pipeline failure under the existing pipefail setting, require successful rename and champion copy, and update state only after success. Inject a late failure with a nonempty .part file and assert that the previous candidate and champion stay unchanged and no match starts.

### 5. The bootstrap teacher can discard a proven win — confirmed

`src/core/tablebase_peek.h:35-74` returns the one-card fallback before checking the forced win, while `src/datagen/az_seq_record.h:76-89` classifies the position as proven and `src/datagen/az_selfplay.cpp:157-177` records what the teacher actually did.

**Evidence and effect.** A fresh 500-game typed_search run at seed 9000 and `$PY $D/end.py` found one such loss in 314 non-instant one-card-opponent leads. In game 418 at hist_idx 17 the teacher held `3 444 5 6 7 8 99 J` against an ace. It played 444 (27), then 99, then J and lost. Instead 345678 (336), 44, 99, J wins against **every** opposing single. The player row has empty visits, value 0 and margin −5. The label faithfully records a loss in a position the neural generator wins by construction. A second fixture, `333346` against A, produced `teacher 3333 forced 33334` because `src/core/tablebase_opp1.cpp:73-84` prefers the bare bomb. Only the teacher path uses this fallback in the climb.

**Fix and test.** Run the existing lead proof before the teacher's one-card heuristic. Replay both hands against all feasible last ranks and require wins. Do not flip recorded losses into wins.

### 6. Long opponent straights get extra probability in search — confirmed, negligible here

`src/players/az_search/considered_moves.h:54-73` shares one slot per long family, `nn/dataset_seq.py:472-476` masks a slot once, and `src/players/az_search/az_search.cpp:209-223` exponentiates it once per feasible concrete move.

**Evidence and effect.** An observer can see several feasible five-triple runs across the unseen pile even though a single hand can hold only one. In `$D/bin/probe`, holding four each of J/Q/K, AAA and 2 leaves four feasible runs. Equal logits for a single 3 and slot 456, all others −100, yielded `1 prior 0.2` and `456 prior 0.8` instead of .5 each. The same issue applies to slot 457. There were 2,444 rows with duplicate slots, but the two slots together had only 0.00041 expected plays on those rows. This does not explain the pass gap.

**Fix and test.** Normalize over unique slots and divide each shared mass among its feasible realizations, or subtract log multiplicity before softmax. Assert total mass .5 for one through four feasible variants.

### 7. Unvisited moves can be falsely marked answerable — confirmed, diagnostics only

`src/datagen/az_selfplay.cpp:411-417` stores `e.fused_pass` as `no_reply` even though `src/players/az_search/az_search.cpp:399-409` sets it only when creating the child.

**Evidence and effect.** `$PY $D/replay.py` found 16,535 false negatives among 576,709 edge rows, all unvisited, versus 14,853 correctly marked. Every visited flag matched. This column is outside training. The visited-only breakdown in the report and the separate answer calculation in wasted_strength avoid this error.

**Fix and test.** Compute answerability from the public hand bound and opponent size when writing unseen edges, or store unknown. Test an unvisited lead of 2 with no feasible opponent bomb.

## The two reported symptoms

### Search optimism is mostly a consequence of the backup and playing policy

On **all 60,659 decisions**, the observed win rate was 56.186%. The mean net error was +0.748 points and the root error +8.205. Every stored root value equaled the maximum visited child. Weighting the children by visits gave +5.929 points. The actual played child on visited plays gave +5.911. Thus about 2.28 points arise at the root alone. The root describes the best evaluated continuation while self-play samples moves.

To test deeper levels I sampled 1,536 decisions with pandas random_state 111, reconstructed their deals and histories, and ran fresh 200-simulation C++ searches with the champion. I recomputed the same trees with visit-weighted player backups, leaving opponent probabilities, unexpanded baselines, visited children and selection fixed. Commands were `$PY $D/roots.py` and `OMP_NUM_THREADS=4 $D/bin/control <$D/roots`. Observed wins were 57.29%, saved roots 64.54%.

| Simulations | Normal maximum | Weight only root | Weight every player node |
|---:|---:|---:|---:|
| 1 | 57.31% | 57.31% | 57.31% |
| 10 | 61.05% | 58.42% | 57.70% |
| 50 | 63.05% | 60.08% | 57.68% |
| 200 | 64.45% | 62.04% | 58.57% |

This accounts for 5.88 points of the 7.16-point sample gap with the same leaves. It does not prove a different search would play better. The remaining bias is unresolved. Search uses the root owner's perspective throughout, including after fused passes. I found no sign reversal. Training uses actual game outcomes for value, never the optimistic root estimate.

### Pass overprediction is a calibration error

`$PY $D/metrics.py` reproduced **20,652.35 expected vs 19,993 played** on 83,999 observer rows. The excess was 659.35 with an estimated standard error of 79.46 using independent games as clusters. Singles accounted for +325.59 and pairs +208.84. Bomb replies contributed −2.38. The missing 4,468 publicly forced passes add exactly one each to both totals. Including them gives 25,120.35 vs 24,461. No omitted hidden pass or illegal masked target was needed to reproduce the gap.

On the same 500 validation games, `$PY $D/val.py` gave 2,079.26 expected for the generating champion and 2,041.08 for the saved generation-7 net against 1,997 actual. The gap moves with the model on fixed data. It is too large to dismiss as ordinary counting noise, but I found no recording or inference bug that explains it. The precise cause of the model error remains open.

## Checks that passed and limitations

- **Rules and replay.** `rules.py` independently enumerated rank multisets and beating rules, taking AAA to follow the bomb attachment rule. `probe.cpp` checked all 468 encodings, counts, costs and beating lists, then 145,504 turns across 5,000 random games with a reused Game. Full and partial hands, legal and possible moves, pass transitions, public reply detection, discards, termination and winners matched. The token JSON and all composition paths agreed. Apart from opener selection I found no rules discrepancy in play.
- **Concurrency and labels.** I recovered seed 920007 by matching the opening hands, regenerated all 5,000 distinct deals and independently replayed all 88,467 turns. Both seats' ranks, derived unseen counts, seat and history joins, turn indices, points, sizes, winners, margins, masks, behavior slots, visits and played flags matched. Replaying the post-shuffle random draws matched **60,659/60,659** choices. Flipping a player value in a temporary copy triggered `player: mixed game results`. No retained last move, stale hand, interleaved outcome overwrite or missing hidden forced pass surfaced. The deal seed formula gave 800,000 distinct seeds over 40 × 20,000 games for each of offsets 0 and 900000. Tree seeds share the deal seed formula with different indices, so streams are not all independent. I established no resulting outcome error.
- **Turn filters.** Player rows comprise 60,659 decisions, 1,307 proven leads and 571 one-card oracle turns. The latter two groups are value-only. The 20,930 forced passes and 5,000 immediate finishes have no player row. Observers saw every finish and 16,462 hidden forced passes. Only the 4,468 public passes were omitted.
- **Policy convention.** At `src/datagen/az_selfplay.cpp:391-407` a deliberate prior fallback applies even with 199–590 visits to a single child. This happened 2,565 times in 2,006 games. The sole visited move always had prior ≥.98006. Seven sampled moves had zero visits, including game 1460 turn 3 (move 9 instead of 11). The saved target matched the distribution used. These are prior targets, despite the visit column names. `nn/selfplay_report.py:72-73` drops those seven from root calibration. Including them changes the bias from .082049 to .082045. If literal visits are required whenever present, restrict fallback to an empty list and test a one-child 199-visit root.
- **Network and training.** SeqLoader encodings matched regenerated cards and pre-turn discards. Changing future and padding tokens left sampled hidden states unchanged in both architectures. Exact opponent cards enter auxiliary targets only. C++ az_nn_check and Python nn.az_nn_check agreed on three fixtures for the champion and a temporary untrained nohist model. The champion's largest observed absolute full-Python vs saved C++ errors were .000172 or less for root value and .000343 or less for played prior, consistent with cache precision. I found no new input, masking or loss-side bug. Validation-only `$PY $D/evalonly.py` reproduced the saved checkpoint's four-loss sum 3.48981 (log 3.4898). Default selection minimizes that sum and excludes auxiliary losses.
- **Files and split.** The script uses the current OUT and up to two preceding generation numbers, newest first, regardless of promotion. Existing triples are kept with probabilities 1, .5 and .25 by list position. FROM copies weights only with a fresh OUT. The rehearsal had only generation 7. A mixed-file test with overlapping game IDs gave 4,759 train and 500 disjoint newest-only validation games. Targets still matched the move at each local history index.
- **Matches and speed changes.** `bash $D/matches.sh` used 24 paired deals, 11 reused slots, 20 simulations, seed 123 and CPU. Fast threaded batching and the synchronous uncached path gave byte-identical dumps. Independent replay verified every move and credit. Champion vs az_seq gave 25/48, sweeps 3–2 and 19 splits. Reversing models swapped every paired trajectory and credit, giving 23/48 and 2–3. Identical models split all 24 deals. The script gates on the Wilson lower bound over decisive sweeps only, correctly ignoring the overall interval. The printed overall game interval at `src/datagen/eval_az_match.cpp:519-526` assumes independent games and should not be interpreted as paired uncertainty. No sweep or promotion comparison bug found.
- **Endgames.** An independent recursive solver tried every legal lead against a fixed last card, taking an immediate higher winning reply whenever available. Among 1,096 non-instant smoke leads, six chosen moves lost an available win against the actual hidden card. None of those six positions guaranteed a win against every rank. This is insufficient evidence of another oracle bug. Teacher results are in finding 5.
- **Limits.** I did not run CUDA kernels, a full climb, training, a large promotion match, exhaustive general imperfect-information solving, or crash recovery across every filesystem operation. The controlled searches started fresh and used CPU. I did not estimate playing-strength changes from any proposed fix. Series play, web, legacy paths and other trainers were excluded.

Build commands used the checkout Makefile with `make BUILD_DIR=$D/build BIN_DIR=$D/bin -j3 az_nn_check az_search_smoke`. The local extension `make -f $D/probe.mk BUILD_DIR=$D/build BIN_DIR=$D/bin $D/bin/probe $D/bin/control $D/bin/rng` links the audit harnesses against those objects. All generated tests, temporary data and binaries were kept outside the checkout.
