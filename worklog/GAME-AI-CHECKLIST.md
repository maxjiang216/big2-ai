# Catching silent bugs in game AI projects

Written from the bugs in this repo (see `CASE-STUDY-scrambled-labels.md`), meant to be copied to
other projects. The theme: these bugs do not crash, they just make the player mediocre. So
check against answers you already know, not against whether the numbers look reasonable.

## Run before any long training run (minutes)

1. **Known-answer rows.** For each target, pick positions with a certain answer and assert it:
   the player about to make the winning move wins 100%, their opponent 0%.
2. **Independent replay.** Rebuild each game from its move list with separate code. Compare
   winner, score, hands, side to move and every label. Do it on files written at full
   concurrency, not a one-game smoke test.
3. **Labels against a shuffle.** Labels must predict better than shuffled labels, most of all near
   the end of the game. If training on shuffled labels scores the same, the labels carry nothing.
4. **Count what was dropped.** Tabulate every turn by type and whether it was saved, per training
   target. For each gap ask: will the net ever be asked about this at play time?
5. **Must-improve run.** A tiny version of the game, or a deliberately weak start, has to get
   stronger within a few generations. If it cannot, do not interpret a plateau on the full game.

## Game rules

- Write a second, slow, obvious rules implementation and compare legal moves on random positions.
- Test properties: if A beats B, B never beats A; stronger same-type moves beat whatever weaker
  ones beat; every card is always in exactly one place; someone can always move or pass.
- Compare every copy of the rules (engine, UI, training code) on the same positions.
- Hand-check the edges: highest rank, special combinations, last card, first move.

## Search and value

- Solve small endgames exactly and compare search with the truth. More search must not get worse.
- Values must share one scale: list every place a value is created and state its meaning and side.
- Swap the two players: the value must flip exactly. Change an input that should matter (the
  score): the output must move.
- Training inputs and play-time inputs for the same position must be identical.

## Every generation, logged and compared

- Win estimate against real result, by level, move type and game phase. Use randomly forced
  moves for fair comparisons: chosen moves are biased by having been chosen.
- Expected against actual counts: over every turn, add up the probability given to each move and
  compare with how often it was played. Also split by situation, or errors can cancel. Use all
  turns from the game record, never just the saved training rows.
- Value loss next to the loss from blind guessing. Equal means suspect the labels first.
- Share of legal moves never searched, how often search overrules the net, game length, variety.
- Strength against fixed old opponents as well as the current champion.

## Reading results

- Play every deal twice with sides swapped, and report the margin of error.
- Before accepting "it plateaued", "it's just noise" or "this game is too random", rerun the
  known-answer checks on the exact files used.
- Write each conclusion with the dataset and commit it depends on, so it can be withdrawn.
- Break it on purpose: shuffle labels, flip a sign, drop a turn type. A check that stays green
  is not checking anything.

## What each check would have caught here

| Bug | Caught by |
|---|---|
| Scrambled win labels | known-answer rows, replay, value loss equal to guessing |
| Forced passes never recorded | dropped-turn table, opponent prediction by move type |
| Bombs J/Q/K unbeatable | second rules implementation, "beats" properties |
| Three-ace full house refused by the UI | comparing copies of the rules |
| Hand and series win chances mixed in search | one-scale audit, endgame comparison |
| Score inputs with zero weight | change-an-input test |
