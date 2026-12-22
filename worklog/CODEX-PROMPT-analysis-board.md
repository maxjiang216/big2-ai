# Task: a Lichess-style analysis board for the Big 2 web game

Build a game review page where I can step through a finished hand, let the engine keep searching each position
for as long as I like, see a live ranked list of moves with the best one highlighted, and try out other moves.
Think of Lichess's analysis board, adapted to a card game with hidden hands.

## Setup

- Repo: `/home/max/projects/big2-ai`. The web app is on branch `web-series`, checked out at
  `/home/max/projects/big2-ai-web33`. I am playing from that folder, so don't edit it. Make your own worktree:
  `git worktree add -b web-analysis ../big2-ai-analysis web-series`, and work in its `web/`.
- Read first: `RULES.md`, `web/README.md`, then `replay.js`, `worker.js`, `ai.js`, `mcts.js` and `cardgame.js` in `web/`.
- Plain HTML, CSS and ES modules. No framework, no build step, no backend. It is a static site.
- Tests run in Node and need `onnxruntime-node`: symlink `/home/max/projects/big2-ai/web/node_modules` into your
  `web/`, and don't commit the link.

## What exists

- `replay.js` is the current review: it steps through moves, shows both hands, the search summary and the net's guess
  at the other hand, and has fixed-budget "search again" buttons. Reuse `moveLabel`, `requestForPly`, `cardCounts` and
  the logic behind the hand guess. `review.js` / `review.html` (blind judging of positions) also use `createReplay`
  and must keep working.
- `worker.js` runs one search at a time and returns only the final summary. `Search.explain()` in `mcts.js` builds it:
  `moveId` (chosen move), `looks`, `value`, and `candidates` with `moveId`, `prior`, `visits`, `value`, `checked`,
  `replies` (each with `prob` and `value`) and `line` (expected continuation).
- A hand is a list of plies recorded by `recordPly` in `cardgame.js`. "Save as file" writes them as JSON.
  Real examples: `/home/max/projects/big2-ai/big2-hand*.json`. Older ones have no `mode`; treat them as single games.

## What to build

1. **Continuous search.** Add an analysis request to the worker that keeps searching until stopped and sends a
   snapshot a few times a second. Start/stop toggle, on by default for the shown position. Changing position stops the
   old search promptly and starts the new one. Going back to a position shows its earlier result at once, and
   continuing it if practical is a plus. Cap looks or tree size so that a tab left open can't run out of memory, and
   show when the cap is reached.
2. **Move list, updated live.** Rank, move name, small cards, win chance, looks, and whether the move is fully checked.
   Highlight the best move, both in the list and by raising its cards in the hand. Mark the move actually played, even
   if it ranks low, with its loss against the best move. Show the top 5 with "show all". Clicking a row shows its
   likely replies with their chances, and the expected line. Rows shouldn't jump around while I'm reading or clicking.
3. **Evaluation bar and graph.** A bar for the current position and a graph over the whole hand, both from one fixed
   side (mine by default, with a flip button). Clicking the graph jumps to that move.
4. **Move record.** All plays in order, clickable, with arrow keys, Home and End. Mark inaccuracies, mistakes and
   blunders by win chance lost, with the thresholds in one place as constants. A "Review whole hand" button searches
   every position with a fixed budget, shows progress, can be cancelled, and then fills in the graph and marks.
5. **Trying other moves.** From any position, play a different legal move and keep going as a side line, for both
   seats, using both real hands. Show side lines in the move record and give a clear way back to the real game.
6. **Ways in.** An "Analyse" button after a hand, and a page of its own that opens a saved JSON file by picker or drag
   and drop. Check the file and give a readable error if it is not a valid hand.

It should look good on a laptop and work on a phone: board and hands on one side, engine panel on the other, stacked
on narrow screens. Match the game's existing style. Support keyboard use and don't rely on color alone.

## Things that are easy to get wrong

- **Hidden information.** The engine must get only what the player to move knew: own hand, played cards, history and the
  number of cards the other player holds. Never pass it the other hand. The reviewer sees both hands, so say plainly in
  the UI that evaluations are from what the mover knew. A losing move can have been correct.
- **Perspective.** The search's values are for the player to move at the root. Convert them to one fixed side for
  the bar and graph, and test this. Evaluations of consecutive positions come from different players' knowledge, so
  they can jump without a mistake. Measure a move's loss only within one position's search: best move's value minus
  the played move's value. Never compare one position with the next to find it.
- **Forced moves** (one legal move, or no choice but to pass) are never mistakes.
- **Two nets.** `netFor()` in `worker.js` picks one: single games use gen 33 and values are chances to win the hand;
  series use the series net and values are chances to win the series; at 49-49 of a series gen 33 plays. Label the
  numbers correctly in each case. At lopsided scores series values differ very little between moves, so check that the
  mistake thresholds make sense there.
- **Series search has no shortcuts on purpose** (no early stop, frontier, proven wins with beatable moves, or
  one-card solver). Leave that alone.
- **The search stops itself.** `wantsMore()` ends at `sims`, and in single games also early through `stopK`. Analysis
  should continue past both, but do that through options for analysis only. How the CPU plays must not change.
- **The best move is `Search.bestMove()`,** normally the best value among fully checked moves. It is not the most
  visited one. The search drops a move once its best possible result can't beat the leader, so its value
  may be only partly checked. Show such moves as "ruled out" or "not fully checked", sort them below checked ones,
  and don't present their values as exact. If the played move was dropped, analysis must finish checking it before
  its loss is shown.
- **Proven moves** may have no value or looks. `explain()` gives the reason in `reason`.
- **One search at a time.** An ONNX session can't run concurrently. Analysis must yield so that stop messages get
  through, and must not delay the CPU's move or the after-hand simulation in a live game.

## Rules

- Never install, build, download or launch a browser, including Playwright, Puppeteer or any headless one, and don't
  write a screenshot tool. This holds even for testing. I'll check the look myself in my own browser. Test logic in
  Node instead, with a stand-in page as in `test_modes.mjs`.
- A training run is using this machine. Run one test at a time, with 1-2 threads. Don't touch
  `/home/max/projects/big2-ai-d2` or stop processes you didn't start.
- Commit working steps to `web-analysis`. Don't push or deploy.

## Done when

- The existing tests still pass: `test_rules`, `test_value_scale`, `test_replay`, `test_opp1`, `test_simulate`,
  `test_belief`, `test_modes`, `test_series_net`.
- For the same request and a fixed look budget (no time limit), the CPU picks the same moves as before your changes.
- New Node tests cover: snapshots arrive and looks keep rising past the normal budget; stop and change of position
  work without stale results appearing; perspective conversion for both seats; loss of a played move, including one
  the search had dropped; forced moves; both modes and 49-49; the other hand never being in an engine request;
  loading each `big2-hand*.json`, and rejecting a broken file; side lines following the rules.
- `web/README.md` describes the new page.
- You finish with a short report: what works, what you couldn't check, and the exact command and URL for me to try it.
