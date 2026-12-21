# Task: find correctness bugs in a Big 2 self-play training pipeline

You are auditing a 2-player Big 2 engine with an AlphaZero-style loop: a network plus tree search
plays itself, the games become training data, a new network is trained, and a match decides whether
it replaces the old one. Find bugs that make the data, labels, search or match results **wrong**.
Such bugs do not crash; they just make the player mediocre. Two serious ones have already been found
late, so assume there may be more, but do not invent any: "I checked X this way and it holds" is a
useful result.

Work in `/home/max/projects/big2-ai-nohist` (branch `no-history`).

## Read first

1. `RULES.md`: the rules. `src/core/` implements them; report where they disagree.
2. `scripts/run_climb.sh`: the exact pipeline in use. Anything it does not reach is low priority.
3. `worklog/CASE-STUDY-scrambled-labels.md`: how an earlier silent bug looked.
4. `worklog/GAME-AI-CHECKLIST.md` and `worklog/ENGINE-CHECKLIST.md`: useful checks and known open
   assumptions.

Notes and comments may be wrong. Trust code and data over them.

## Scope, in priority order

1. **Rules and legal moves**: `src/core/` (`game`, `move`, `util`, `partial_game`, `tablebase_opp1`).
   Move encoding and decoding, what beats what, card counts after each move, when passing is legal,
   who leads after a pass, who opens, win detection, state carried over between games.
2. **Self-play**: `src/datagen/az_selfplay.cpp`. Slot reuse, threads, random seeds, whose turn it is,
   forced and skipped turns, moves decided without search, exploration, how the played move is chosen.
3. **Training data**: what that file writes, and how `nn/dataset_seq.py` reads it. Are the winner,
   margin, policy target, opponent-move target, legal mask, hand and unseen cards right, from the
   right player's side, and joined to the right turn? Does an input reveal the opponent's hand or a
   later move? Which turns are dropped?
4. **Search**: `src/players/az_search/` (`az_search.cpp`, `considered_moves.h`, `nn_eval.cpp`,
   `features.h`). Value side and sign at each level, backup, selection, opponent modelling, terminal
   positions, forced wins, move pruning, tree reuse after real moves, the cached history per slot.
5. **Network and training**: `nn/model_az_seq.py`, `nn/train_az_seq.py`, `src/datagen/nn_encode.h`.
   Do C++ and Python give the same inputs and outputs for the same position? Causal masking, padding,
   loss weights and masks, validation split, which checkpoint is saved.
6. **Matches and promotion**: `src/datagen/eval_az_match.cpp` and `run_climb.sh`. Same deal with seats
   swapped, each net answering for its own seat, results credited to the right net, sweep counting,
   the promotion test, which files each generation trains on.

Out of scope: `web/`, `az_pi`, `az_ii`, older trainers, series play (the climb does not use it),
style, refactoring, speed, and tuning ideas.

## Already known: do not report again, but do check the fix

- Win labels were scrambled and forced passes were not recorded (fixed in 58ac25f).
- A new deal kept the previous game's last move, so most self-play games started from a wrong
  position (fixed in 3b5ded4). Look for **other** state that survives from one game to the next.
- 64bc849 is recent speed work in self-play, matches and network evaluation, and has had little
  independent review. Read it closely.

## Unexplained symptoms

Measured on 5,000 games made after all these fixes (`data/smoke_climb_gen7_*.parquet`; printed
report in `runs/climb-rehearsal.log`). Either may be a bug or a normal effect. Say which, with evidence.

- Win estimates after search run 8 points above real results; the network alone runs under 1 point above.
- The network predicts more opponent passes than happen: 20,652 expected, 19,993 actual.

Files named `clean_*` and `climb_seq_*` come from before the opening fix. Their wrong openings are known.

## How to work

- Read every in-scope file in full before concluding anything about it.
- Prefer tests to reading. Most valuable: a slow, separate rules implementation written from
  `RULES.md`, compared with the engine on many random positions; then a replay of the saved games
  from their move lists that checks every stored column; then small endgames solved exactly and
  compared with search.
- Check your own test too: break something on purpose and confirm that the test notices.
- Try to disprove each finding before you report it.

## Limits

- Do not edit, commit or push anything in the repository. The only file to create there is
  `worklog/AUDIT-REPORT.md`. Put test code and other output in a new folder under `/tmp`.
- `bin`, `data` and `models` are links shared with another checkout: never write to them. To build,
  use `make BUILD_DIR=/tmp/<yours>/build BIN_DIR=/tmp/<yours>/bin <target>`.
- Python is `.venv/bin/python`. Do not install anything.
- Do not start a climb or any training run. Small self-play or match runs of a few minutes are fine.

## Report

Write `worklog/AUDIT-REPORT.md`, with the bugs most damaging to training first. For each:

- **What is wrong**, in one sentence, with `file:line`.
- **Evidence**: a command or test that shows it, and its output. Mark it *confirmed* if you
  reproduced it and *suspected* if you only read the code.
- **Effect**: which data, labels or results are wrong, and in what share of games or turns, measured
  where possible.
- **Fix**: the smallest change, and a test that fails without it.

Then list what you checked and found correct, with the method, and what you did not check. If you
found no bugs in an area, say so plainly.
