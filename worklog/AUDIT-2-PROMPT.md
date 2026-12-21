# Task: second correctness sweep of a Big 2 self-play training pipeline

You are auditing a 2-player Big 2 engine with an AlphaZero-style loop: a network plus tree search
plays itself, the games become training data, a new network is trained, and a match decides whether
it replaces the old one. Find bugs that make the data, labels, search or match results **wrong**.
Such bugs do not crash; they just make the player mediocre. Do not invent any: "I checked X this way
and it holds" is a useful result.

An earlier audit (`worklog/AUDIT-REPORT.md`, at `2fa0285`) found seven issues. Its fixes landed in
`ebbcf3d`. Since then about 4,700 lines changed, mostly a new depth-2 root search. That new code
has had no independent review, so it is the focus of this sweep.

Work in `/home/max/projects/big2-ai-audit2`, a detached worktree pinned at `50ebfe0`. Audit that
commit. The live checkout `../big2-ai-d2` moves on; leave it alone.

## Read first

1. `RULES.md`: the rules.
2. `scripts/run_climb.sh`: the exact pipeline in use. Self-play and matches run with
   `--depth2 1 --blocks 1 --broad 1 --play-tau 0.015`, and the looks double on each plateau
   (200 → 400 → 800 → 1600 so far). Find out from the code which `SearchConfig` options those flags
   turn on. Code that no flag in the climb reaches is low priority.
3. `worklog/AUDIT-REPORT.md`: the first audit, its methods and what it checked.
4. `worklog/CASE-STUDY-scrambled-labels.md`: how an earlier silent bug looked.

Notes and comments may be wrong. Trust code and data over them.

## Scope, in priority order

1. **Depth-2 root search** (`src/players/az_search/az_search.cpp`, `az_search.h`, from `c0e0d49`
   on): how replies are enumerated, grouped and weighted; the 1% reply cut; breadth in the second
   phase; shared net rows for replies and forced passes; how the second phase's values combine into
   the root choice and the policy target; value side and sign at each level; paused moves. Does the
   recorded policy target still describe what the search believed? Does the played move come from
   the same numbers?
2. **Proofs and forced wins** (`7e0dfcf`, `9fba319`): proving a forced win at every node of ours,
   proofs that include moves the opponent can answer. Can a position be marked won when the opponent
   has an escape? Is a proof reused after the hidden hand it assumed is no longer consistent?
3. **Memory and tree changes** (`3cc1033`, `6103d58`, `98be343`, `ebd2acf`): smaller nodes, memory
   handed back, the reply list kept only below the root, answer buffers returned. Look for state
   that survives from one search, move, slot or game to the next, and for reads after release.
4. **Self-play recording** (`src/datagen/az_selfplay.cpp`, `az_seq_record.h`): `--play-tau`
   sampling versus the stored target, slot count and thread changes, and anything recorded from the
   depth-2 search. Rows must still join to the right turn and player.
5. **Matches and promotion** (`src/datagen/eval_az_match.cpp`, `scripts/run_climb.sh`): the new
   per-side flags (`--sims-b`, `--depth2-a/-b`, ...), each net answering for its own seat with its
   own settings, the looks change and resume logic in `run_climb.sh`, which files each generation
   trains on.
6. **Fixes from the first audit**: confirm findings 2–7 are fixed and that each fix has a test that
   fails without it. Finding 1 (opener) is by design: do not report it.
7. `src/core/util.cpp` (+120 lines) and `src/players/typed_search/move_grouping.cpp` changes.

Out of scope: `web/` (except as a second implementation to compare against; see below), the endgame
solver (`--endgame`, off in the climb), `az_pi`, `az_ii`, series play, style, refactoring, speed and
tuning ideas.

## Unexplained symptom

Overnight, gen 29 (`models/climb2_seq_gen29.pt`) beat the gen-20 champion at 1600 looks and was
promoted, sweeping 233 deals to gen 20's 155. Against the fixed reference net
(`models/az_seq_group.pt`) it did slightly worse than gen 20: 665–22 sweeps vs 697–18. Table:
`logs/climb2_seq_progress.tsv` in `../big2-ai-d2` (read only). It may be noise or
non-transitivity. Say whether anything in the match code could produce it. Low priority.

## How to work

- Read every in-scope file in full before concluding anything about it.
- Prefer tests to reading. Most valuable here: a slow, separate depth-2 implementation written from
  the code's intent, compared with the engine's root values and policy targets on many positions with
  a fixed fake net. `web/mcts.js` has a JS port and `5483c30` a parity check, so a three-way
  comparison is possible. Next: run the same position through depth 2 and depth 1 with a net where
  the right answer is known, and replay saved self-play games checking every stored column.
- Check your own test too: break something on purpose and confirm that the test notices.
- Try to disprove each finding before you report it.

## Limits

- Do not edit, commit or push anything in the repository. The only file to create there is
  `worklog/AUDIT-2-REPORT.md`. Put test code and other output in a new folder under `/tmp`.
- `data`, `models` and `.venv` are links shared with other checkouts: never write to them. To build,
  use `make BUILD_DIR=/tmp/<yours>/build BIN_DIR=/tmp/<yours>/bin <target>`.
- Python is `.venv/bin/python`. Do not install anything.
- The GPU is in use by other jobs and shares the display: use CPU only (`--device cpu`), and keep
  each run to a few minutes and at most 4 threads. Do not start a climb, training, or a large match.

## Report

Write `worklog/AUDIT-2-REPORT.md`, with the bugs most damaging to training first. For each:

- **What is wrong**, in one sentence, with `file:line`.
- **Evidence**: a command or test that shows it, and its output. Mark it *confirmed* if you
  reproduced it and *suspected* if you only read the code.
- **Effect**: which data, labels or results are wrong, and in what share of games or turns, measured
  where possible.
- **Fix**: the smallest change, and a test that fails without it.

Then list what you checked and found correct, with the method, and what you did not check. If you
found no bugs in an area, say so plainly.
