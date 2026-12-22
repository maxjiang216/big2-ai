# Big 2 — play the AI (web)

A static browser game where you play Big 2 against the **AlphaZero-style neural-net
player**: the `az_seq` history transformer, gen-33 champion of the December 2026
self-play climb (`models/climb2_seq_champ.pt`), with the depth-2 search (every
move against every likely reply, then looks where they can most change the move, stopping early once the leader is safe; up to 1000
looks or 2.5 s per move). Inference runs entirely in your browser via **ONNX
Runtime Web** inside a **Web Worker**; no backend.

The CPU plays each hand to win that hand (single-game net, trained at 49-49).
After a hand, **Replay** shows the CPU's reasoning for every move and the net's
guess at both hands.

## Layout

```
web/
  index.html        # markup + loading screen
  style.css
  cardgame.js       # game UI / rules (module); tracks the move-id history, calls the worker
  rules.js          # the UI's card rules: what a selection is, what beats what
  ai.js             # module: spawns worker.js, exposes window.Big2 (async selectMove)
  engine.js         # data-driven Big2 engine (legality, encoding, composition, grouping)
  mcts.js           # plain-tree MCTS — port of src/players/az_search/az_search.cpp
  opp1.js           # exact opp-1-card endgame solver — port of src/core/opp1_solver
  replay.js         # post-game replay: both hands open, what the CPU's search was thinking
  simulate.js       # after each hand, the CPU plays the same deal from both seats (card luck vs play)
  worker.js         # Web Worker: ONNX Runtime Web (WASM) + MCTS, runs the net per leaf
  model.onnx        # az_seq champion exported to ONNX (nn/export_az_seq_onnx.py)
  az_moves.json     # per-move static table (bin/az_moves_gen) — C++ single source of truth
  series_v_gen5.json # 50x50 series win-prob table v[a][b] (from data/series_v_gen5.csv)
  test_play.mjs     # Node strength harness (onnxruntime-node): MCTS vs greedy/random
  test_rules.mjs    # Node test: rules.js agrees with the move table for every move pair
  test_value_scale.mjs # Node test: no position is worth more than winning it now
  test_replay.mjs   # Node test: search summaries + move labels shown in the replay
  test_opp1.mjs     # Node test: opp1.js solver vs brute-force optimum (node web/test_opp1.mjs)
```

When the opponent holds exactly 1 card, the MCTS pins an **exact** endgame line
from `opp1.js` instead of searching: it brute-forces which single straights to
play, buries low loose singles in bomb auxiliaries, and plays a k-dominating
line wherever one exists (belief-free, optimal in every series state), falling
back to max expected series value otherwise. Handles both leading and responding
(when opp's last move just left them at 1 card). Validated against a brute-force
game-tree optimum (`web/test_opp1.mjs`, `test/test_opp1_solver.cpp`).

The web game is a series (first to 50 pts), so the net runs **series-aware**: the
CPU's / human's running points feed the net's `sides[3]/[4]` (`mpts`/`opts`, ÷50)
and the MCTS win/loss backup values become `series_value_after_win(...)` from
`series_v_gen5.json` instead of a flat 1/0 (port of `az_search` `cfg_.series`).

`model.onnx`, `engine.js`, `mcts.js` and `az_moves.json` are all derived from
the C++ engine, so the browser player cannot drift from `az_search`.

## Replay and CPU thinking

After a hand, **Replay & CPU thinking** steps through every move with both hands
face up. At CPU turns it shows the search that actually chose the move
(`Search.explain()` in `mcts.js`): each candidate's policy prior ("first
instinct"), visits and estimated series win chance, the replies it expected from
you against the one you made, and the line it expected. **Think 5× longer**
re-searches the position with 2500 looks (the replay normally uses 500); on your own turns you can ask what the
CPU would have played from your seat. **Save as file** exports the hand and all
the search data as JSON.

## Regenerating the model + tables

From the repo root:

```bash
uv run python -m nn.export_az_seq_onnx --model models/climb2_seq_champ.pt --out web/model.onnx
# then bump the ?v= tag on MODEL_URL in worker.js (model.onnx is cached as immutable)
make az_moves_gen && ./bin/az_moves_gen > web/az_moves.json
# series win-prob table (50x50 v[a][b]) -> compact JSON:
python3 -c "import csv,json; v=[[0.0]*50 for _ in range(50)]; [v.__getitem__(int(r[0])).__setitem__(int(r[1]),round(float(r[2]),6)) for r in csv.reader(open('data/series_v_gen5.csv')) if r and r[0][:1].isdigit()]; json.dump(v,open('web/series_v_gen5.json','w'),separators=(',',':'))"
```

## Run locally

```bash
npx serve web        # or: python3 -m http.server -d web 8000
```

Open the printed URL. (A static file server is required — `fetch()` of
`model.onnx` / `az_moves.json` and the worker module won't work from `file://`.)

## Strength harness (Node)

```bash
cd web && npm install        # one-time: pulls onnxruntime-node (dev only)
node test_play.mjs 40 100 greedy   # 40 paired games, 100 sims/move, vs greedy
```

## Deploy on Vercel

Import the GitHub repo, set **Root Directory = `web`**, framework **Other**, no
build command. `web/vercel.json` adds long-lived cache headers for the model +
move table. ONNX Runtime Web's WASM binaries load from the jsDelivr CDN.

## Obsolete

The old `wasm/big2ai.{js,wasm}` + `tables/*.bin` (typed_search v5) are no longer
used and can be deleted to slim the deploy.
