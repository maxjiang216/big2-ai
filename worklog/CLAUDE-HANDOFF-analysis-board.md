# Big 2 analysis board handoff

The analysis board is implemented on branch `web-analysis` in `/home/max/projects/big2-ai-analysis`. Start with [the original task](CODEX-PROMPT-analysis-board.md) for the full requirements. The user plays from `/home/max/projects/big2-ai-web33`. Make any follow-up edits in the analysis worktree. Keep commits local. Do not push or deploy.

## Try it

```bash
cd /home/max/projects/big2-ai-analysis/web
python3 -m http.server 8000
```

Open http://localhost:8000/analysis.html and load a saved hand from `/home/max/projects/big2-ai/big2-hand*.json`. The game at http://localhost:8000/ also opens the board inside the play page from **Analyse** after a hand. The play page opens directly to the board with game controls on the left, and the engine and compact move record on the right. The engine starts off. **Auto-analyse finished hands** runs the default whole-hand review immediately. Completed live hints are reused when they already cover the played move.

## Code map

- `web/analysis.js`, `analysis.html` and `analysis.css` implement navigation, live rankings and replies, the fixed-side meter and graph, whole-hand review and variations.
- `web/positions.js` validates saved moves, advances variations with both real hands, converts evaluation perspective and grades moves.
- `web/worker.js` streams analysis snapshots and yields for cancellation. The analysis tab uses its own worker so its queue is independent of live play and after-hand simulations. `web/mcts.js` lets analysis finish checking the recorded move past the usual pruning bound.
- `web/replay.js` supplies the mover-only engine request. The board renders both hands, while the engine receives only the mover's cards and public information.
- Live analysis defaults to 12,000 looks plus the last batch, or a proof. The Engine switch pauses search. Engine settings offers a custom cap and Infinite, which periodically recycles the tree to bound memory. The series outcome panel estimates hand win/loss and expected net points from explored continuations, with unresolved probability shown separately. Revisiting a position displays its cached summary while a fresh tree catches up. Whole-hand review uses 500 looks plus remaining initial checks. Grades use same-position loss and scale to the available series swing.

## Verification and follow-up

All eight existing Node tests and `test_analysis.mjs` passed. The test loaded 16 local saves. A separate comparison against base commit `5b75c40` matched move IDs and look counts in 32 fixed-budget CPU searches with no time limit.

Browser appearance, phone layout and real-tab behavior still need the user's browser check. If feedback comes in, use Node and the stand-in page for agent testing. The original task prohibits installing, building, downloading or launching any browser, including headless browsers, and prohibits screenshot tooling.

A training run shares the machine. Run tests sequentially on one or two cores and leave other processes and `/home/max/projects/big2-ai-d2` alone. The untracked `web/node_modules` symlink points to the existing dependencies in the main checkout. Leave it out of commits.

```bash
cd /home/max/projects/big2-ai-analysis/web
taskset -c 0,1 bash -c 'for t in outcomes analysis rules value_scale replay opp1 simulate belief modes series_net; do node "test_${t}.mjs" || exit; done'
```
