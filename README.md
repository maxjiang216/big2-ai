<p align="center">
  <img src="assets/big2-ai-cards.png" alt="Big 2 AI Project Banner" width="400"/>
</p>

# Big 2 AI

An AI for two-player Big 2 (Shanghainese variant): a C++ rules engine, an AlphaZero-style
neural net trained by self-play, a depth-2 search over the opponent's likely replies, and a
browser game that runs the whole thing client-side.

**Play it:** [big2-ai-iasp.vercel.app](https://big2-ai-iasp.vercel.app). After each hand,
**Replay** shows what the CPU considered at every move, the replies it expected, and its
guess at both hands.

## The AI in one page

**The net** (`nn/model_az_seq.py`, "az_seq") sees only what a player can know: the move
history, its own hand, the most the opponent could hold of each rank, both hand sizes and
whose turn it is. A small causal transformer reads the history; its summary joins the hand
inputs in a shared trunk with four heads:

| Head | Question | Used by the search for |
|---|---|---|
| value | On my turn: chance I win? | scoring positions |
| policy | On my turn: which moves look good? | where to look, tie-breaks |
| behavior | On their turn: what will they play? | weighting their replies |
| q | On their turn: chance I win after each reply? | first estimate of each reply |

Two training-only heads (the opponent's exact hand, the final margin) regularize the trunk;
the web replay shows the hand head as "the net's guess at the other hand".

**The search** (`src/players/az_search/`) is expectimax from the player's own point of
view: the best of our moves, the behavior-weighted average of the opponent's. Depth 2 first
tries every move against every likely reply, pausing moves that cannot catch the leader,
then spends the remaining looks on the close moves. Forced wins are proven exactly; an
exact solver handles a one-card opponent. 200 looks in self-play, up to 1000 or 2.5 s in
the browser.

**Training** (`scripts/run_climb.sh`): the champion plays itself, a new net trains on the
last three generations, and it is promoted only if it sweeps (wins both seatings of a deal)
significantly more deals than the champion. The December climb plateaued at **gen 20**,
which sweeps the June net in 697 of 715 non-split deals; the June net in turn beat the
previous hand-built AI (`typed_search`, tables learned from data) 0.57 head to head.

Write-ups of how it got here, what failed, and what the net has learned are in
[`worklog/`](worklog/): start at
[`worklog/2026-12-19-clean-data-climb/2026-12-20-01-summary.md`](worklog/2026-12-19-clean-data-climb/2026-12-20-01-summary.md).

## Rules

[RULES.md](RULES.md) describes the variant (48-card deck with three aces and one 2,
16 cards each, bombs that burn any trick, series to 50 points). Where it and the code
disagree, **`src/core/`** is authoritative.

## Layout

```
src/core/          rules engine: Game, PartialGame (one player's view), Move (468 move ids, pass = 0)
src/players/       az_search (the net's search), typed_search, pimc, greedy, random, ...
src/datagen/       self-play (az_selfplay), matches (eval_az_match, eval_match), data export
nn/                PyTorch models and training (model_az_seq.py, train_az_seq.py),
                   ONNX export for the web, interpretability tools (nn/interp/)
web/               the browser game: engine + search in JS, ONNX Runtime Web (web/README.md)
scripts/           climb, match and analysis drivers; gentle.sh runs heavy jobs at low priority
test/              C++ unit tests (make test_core); web/test_*.mjs test the JS port
research/          one-off experiments
worklog/           the project's notes, decisions and archived results
```

## Build and test

Needs a C++17 compiler with OpenMP. Self-play and NN matches also need Apache Arrow/Parquet
and LibTorch, which the Makefile takes from the project's Python environment:

```bash
sudo apt install build-essential libarrow-dev libparquet-dev
uv sync                        # .venv with torch, pyarrow, onnx, ... (pyproject.toml)

make test_core && ./bin/test_core        # engine tests, no Arrow or torch (what CI runs)
make az_selfplay eval_az_match           # self-play and matches for the net (Arrow + LibTorch)
make help                                # more targets
```

CI runs the C++ tests, the web tests (`node web/test_*.mjs`) and `black --check` (pinned to
23.3.0).

## Common tasks

Play two nets against each other (paired deals, depth-2 search as in the climb):

```bash
bin/eval_az_match --model-a models/climb2_seq_champ.pt --model-b models/az_seq_group.pt \
  --deals 1500 --sims 200 --sims-b 200 --device cuda --fuser 0 --slots 2048 --threads 8 \
  --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1
```

Judge matches by the share of swept deals with its confidence interval, not by game win
rate: card luck makes most single games a coin flip.

Continue the climb from the champion, or export a net to the web:

```bash
OUT=climb3_seq NET=seq FROM=climb2_seq FROM_GEN=20 SEED=200000 scripts/run_climb.sh
uv run python -m nn.export_az_seq_onnx --model models/climb2_seq_champ.pt --out web/model.onnx
# then bump ?v= on MODEL_URL in web/worker.js: the model is cached as immutable
```

Counterfactual playouts (replay a real deal, play two alternative moves out):
`scripts/counterfactual.py`, `scripts/binary_cf.py`, `eval_az_match --positions`.

Classic baselines (`random`, `greedy` and variants, `pimc`, `typed_search`) are registered
in `src/players/player_factory_registry.h`; `bin/eval_match --p0 greedy --p1 random`
compares them without a net.

Models (`models/`) and self-play data (`data/`) are not in git.

## See also

[RULES.md](RULES.md) · [web/README.md](web/README.md) · [worklog/README.md](worklog/README.md)
· per-directory notes in [`src/`](src/README.md), [`scripts/`](scripts/README.md),
[`test/`](test/README.md), [`research/`](research/README.md)
