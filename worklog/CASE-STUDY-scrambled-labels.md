# Case study: six and a half months of training on coin flips

Draft, 2026-12-19. A one-line bookkeeping bug made self-play teach the nets random results.
It survived two architectures, several experiments and a lot of careful written analysis,
because every symptom had a believable explanation.

## The bug

Self-play runs about 100 games at once per worker and appends every position to one shared
list. When a game ended, its result was written to the rows from that game's start to the end
of the list:

    for (std::size_t i = p_from; i < ps.size(); ++i)
      ps[i].value = (ps[i].mover == winner) ? 1.0f : 0.0f;

Nothing checked that a row belonged to the game that had just ended. Rows of the other games in
progress were overwritten too. The fix is one line: skip rows with a different `game_id`.

The same loop is correct when games are played one after another, which is how the first two
callers (random and teacher games) use it. The concurrent caller reused it.

## Timeline

| Date | Event |
|---|---|
| 2026-05-31 | First search self-play commit, 4a32c93 (41 files, 7,029 added lines). Contains the bug |
| 2026-05-31 | EXPERIMENT_V1: two 10-generation runs. "Self-play does not help" |
| 2026-06-10 | Transformer net; gens 1-3 score 48.3%, 47.7%, 47.9% against gen 0 |
| 2026-06-11 | Series objective, 100,000 games. Value loss 0.694; always guessing 50% gives 0.693 |
| 2026-06-12/13 | `az_ii` fine-tunes on self-play: "regressed", "auxiliary heads are neutral" |
| 2026-06-17 | Rewrite, e405255 (86 files, 12,847 added lines). Bug carried over; gen 0 goes on the web |
| 2026-12-19 | Found, fixed (58ac25f), and the loader now rejects such data |

Labels matching the real winner: 100% in teacher data, 49.9-53.0% in every win/loss self-play set.
Per-model damage: `2026-12-19-web-cpu-search-rules/2026-12-19-02-model-bug-audit.md`.

## Why it was hard to catch

1. **Nothing crashed, and the average was right.** Half of all positions belong to the winner, so
   random labels also average 0.5. EXPERIMENT_V1 did suspect "self-play data corruption", and
   the check it proposed was "value-target mean (~0.5?)". Scrambled data passes that.
2. **The failure looked like a known difficulty.** Card games are noisy, so "equal players give
   coin-flip outcomes" explained a value net that learned nothing. MEMORY_V1 called it "a coin
   flip dominated by card luck". It was literally a coin flip.
3. **A real bug nearby took the blame.** Gen 1 collapsed in May because of a separate sims=1 bug.
   Fixing it brought results back to a tie, which read as "resolved".
4. **Most of the net kept learning.** Move choice and opponent prediction had correct targets.
   Only the win estimate was poisoned, so nets came out slightly worse, not broken.
5. **The safety gate hid it as well as containing it.** Weaker nets were never promoted, so the
   shipped player stayed good and the cost looked like a plateau.
6. **The small test was the safe case.** A recorded check ran self-play with one game slot and
   confirmed 10 of 10 winners. With one slot per worker there is nothing to overwrite.
7. **The validator checked structure, not meaning.** It replayed each game and checked hand
   sizes, history and winner format, but never compared a row's label with the winner.
8. **Evaluations were right, conclusions were not.** Matches honestly said "no better". Each one
   then became a premise: redesign the net, change the objective, add heads, abandon self-play.

## Which AI worked on what

From the co-author line on each commit. Only the model named on a squashed commit is known, not who
wrote each line or how much was the user's; session logs from before this one are gone.

| Model | Commits | Bugs that entered there |
|---|---|---|
| none recorded | April: rules engine, greedy, PIMC | none of those below |
| Sonnet 4.6 | May 3-6: first neural net pipeline | bomb ranks (393df5b) |
| Opus 4.7 | May 6-31: `typed_search`, web app, `az_search` | scrambled labels and missing forced turns (4a32c93); three-ace full house in the UI (850676c) |
| Opus 4.8 | June 17-19: transformer, `az_pi`, `az_ii`, new web player | mixed value scale (c2098f0); carried the label bug through a rewrite |
| Opus 5 | August 8: codebase audit | found and fixed the bomb bug; its notes cite `az_selfplay.cpp` but not the label bug |
| Opus 5.5 | December 19: replay view, measurements, label fix | none known yet; made the wrong diagnoses described below |

This does not measure how good each model is. The tasks differed, later models had the earlier
results to look at, and the December session was steered by the user's questions and by new
measurements. Opus 5.5 also read the faulty function that day without noticing the bug, and
wrote this table. What found it was an impossible number in a measurement, not reading code.

## Did AI-assisted coding contribute?

Both commits that carried the bug are co-authored with Claude. What the record supports:

- Large changes landed at once, so a subtle assumption in a helper was easy to miss in review.
- The analysis was fluent. Each negative result got a plausible cause and a follow-up project,
  and saved notes then repeated those causes to later sessions as facts.
- Tests were written by the same process as the code and shared its assumption.

What it does not show is that a person would have avoided it. Overwriting shared state is an
old kind of mistake, and label bugs in machine learning are quiet whoever writes them. There is
no comparison here, only one case.

The same pattern showed up on the day it was found. Before the labels were checked, the
assistant blamed, in turn, overrated rare moves (a selection effect, withdrawn after the user
questioned it) and then missing forced passes (a real bug, but not the main one).

## How it was found

0. It started with one ordinary game. The user asked for a replay view of the CPU's estimates,
   played a hand, and thought its choices looked odd. They had wanted such a view for a while but
   expected it would take a lot of combing to find subtle issues.
1. The user did not accept the plateau as an answer: they could usually beat the CPU, and said
   that good calculation should beat instinct "or else it's not really training anything".
2. Asked to measure opponent prediction, a test showed passes expected 15%, real 35%. That was
   the second bug: turns with no legal reply were never recorded.
3. The user asked which other moves were filtered out. The audit printed, for each kind of
   turn, how often the observer went on to win.
4. One row was impossible: when the opponent plays their last card, the observer had "won" 58%
   of the time. It must be 0%. Comparing labels with winners took one short script.

The decisive number came from a group whose right answer was known in advance.

The user then proposed the simplest test for the second bug: over many games, add up the
probability given to each move and compare with how often it was played. On 1,000 games:

| Opponent turns scored | Passes expected | Passes played | Bombs expected | Bombs played |
|---|---|---|---|---|
| All turns | 2,178 | 4,861 | 1,036 | 183 |
| Only turns the old recorder saved | 1,093 | 1,301 | 245 | 167 |

The second row matters. May's notes (TEACHER_BOOTSTRAP.md) did check this, and called it "aggregate-
calibrated to the decimal": passes 11.3% predicted, 11.3% actual. The real pass rate was far
higher. They scored the saved turns, so the check had the same hole
as the training data and reported that all was well.

## Lessons

- Never test a model only on data that went through the same filter as its training data.
- Look at the model's estimates on a few real examples early. It is cheap, and here it started everything.
- For every training target, find a subset where the right answer is certain, and assert it.
- Check labels against an independent record of the outcome, not against their own average.
- A loss equal to blind guessing means "suspect the labels" before "the problem is hard".
- Test concurrent code at real concurrency.
- Before explaining a negative result, show the pipeline can produce a positive one: for example
  a toy run that must improve.
- Record conclusions with the evidence they rest on, so they can be withdrawn together.

## Result after the fixes

One generation, 20,000 clean self-play games, 1,500 paired deals per match (3,000 games):

| Match | Games won | 95% interval |
|---|---|---|
| Both fixes vs the shipped net (gen 0) | 59.2% | 57.4-60.9% |
| Both fixes vs clean labels only | 58.1% | 56.3-59.8% |

This is the first self-play generation in the project to beat gen 0; the June ones scored about 48%.

It also complicates the story. The two trained nets differ only in the forced turns, so those turns
are worth about 8 points, given clean labels. These matches do not say what clean labels are worth:
gen 0 itself had clean labels, and no net here was trained on scrambled ones. The assistant first
read them as "labels matter less"; the user pointed out that this made no sense. Run `label-2x2`
trains the two missing nets, scrambled labels with and without the forced turns.

Not solved: the new net now expects too many passes (43% of replies against 36%), and its
estimates after searching run about 15 points too high.

## Evidence

- Old datasets, logs and the session transcript: `data/evidence_label_bug_2026-12/` (local,
  read-only, not in git). Checksums of the datasets: `2026-12-19-web-cpu-search-rules/evidence.sha256`.
- Buggy code: `git show 58ac25f^:src/datagen/az_seq_record.h`.
- Original reasoning: `src/players/az_search/EXPERIMENT_V1.md`, `MEMORY_V1.md`,
  `research/az_ii_2026-06-12.md`. Unedited apart from a notice at the top.
