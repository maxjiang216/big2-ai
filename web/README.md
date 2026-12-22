# Big 2 — play the AI (web)

A static browser game where you play Big 2 against the **AlphaZero-style neural-net
player**: the `az_seq` history transformer, gen-33 champion of the December 2026
self-play climb (`models/climb2_seq_champ.pt`), with the depth-2 search (every
move against every likely reply, then looks where they can most change the move, stopping early once the leader is safe; up to 1000
looks or 2.5 s per move). Inference runs entirely in your browser via **ONNX
Runtime Web** inside a **Web Worker**; no backend.

The menu offers a **single game** or a **series to 50 points**, each with its own net:

- Single game: `model.onnx` (gen 33 of the single-game climb) plays only to win the hand.
- Series: `model_series.onnx` (gen 16 of the series run `series1`) sees the score and plays
  to win the series, so cards left at the end matter. At 49-49 a hand is a single game, and
  the single-game net plays it. Its search runs without the early stop, the frontier and the
  one-card endgame solver, as in its training, so it usually takes the full time per move.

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
  model.onnx        # single-game net exported to ONNX (nn/export_az_seq_onnx.py)
  model_series.onnx # series net
  series_v.json     # 50x50 chances v[a][b] that the player to lead wins the series, for the series net
  az_moves.json     # per-move static table (bin/az_moves_gen) — C++ single source of truth
  series_v_gen5.json # old table, only used by the test and A/B scripts
  test_play.mjs     # Node strength harness (onnxruntime-node): MCTS vs greedy/random
  test_rules.mjs    # Node test: rules.js agrees with the move table for every move pair
  test_value_scale.mjs # Node test: no position is worth more than winning it now
  test_replay.mjs   # Node test: search summaries + move labels shown in the replay
  test_modes.mjs    # Node test: both modes played end to end by clicking, with the real nets
  test_series_net.mjs # Node test: the series net agrees with series_v.json on average
  test_opp1.mjs     # Node test: opp1.js solver vs brute-force optimum (node web/test_opp1.mjs)
```

With the single-game net, when the opponent holds exactly 1 card, the MCTS pins an **exact** endgame line
from `opp1.js` instead of searching: it brute-forces which single straights to
play, buries low loose singles in bomb auxiliaries, and plays a k-dominating
line wherever one exists (belief-free, optimal in every series state), falling
back to max expected series value otherwise. Handles both leading and responding
(when opp's last move just left them at 1 card). Validated against a brute-force
game-tree optimum (`web/test_opp1.mjs`, `test/test_opp1_solver.cpp`).

In a series, the CPU's and human's points feed the net's `sides[3]/[4]` (`mpts`/`opts`, ÷50)
and a finished hand is worth `seriesValueAfterWin(...)` from `series_v.json` instead of 1 or 0
(port of `az_search` `cfg_.series`; checked by `test_d2_parity.mjs` with a series table).
`worker.js` `netFor` picks the net.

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
# series net and its table, always together (table N comes from generation N's run_series.sh):
uv run python -m nn.export_az_seq_onnx --model models/series1_genN.pt --out web/model_series.onnx
# then bump the ?v= tags in worker.js (the nets are cached as immutable)
make az_moves_gen && ./bin/az_moves_gen > web/az_moves.json
python3 -c "import csv,json; v=[[0.0]*50 for _ in range(50)]; [v[int(r[0])].__setitem__(int(r[1]),round(float(r[2]),6)) for r in csv.reader(open('data/series1_tableN.csv')) if r and r[0][:1].isdigit()]; json.dump(v,open('web/series_v.json','w'),separators=(',',':'))"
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

## Analysis board

Run `python3 -m http.server 8000` from this directory and open
[Hand analysis](http://localhost:8000/analysis.html). Drop a Replay JSON save or use
the file picker. **Analyse** after a game opens the board inside the game page with
the hand copied through session storage. Searches run locally in the analysis page’s
own worker. The game and its after-hand simulation keep their own queue.

Use ←/→ or Home/End to navigate, or choose a graph column or record entry.
Flip changes the graph and meter together. Each evaluation uses the mover's
information, so consecutive values can jump. The list always shows that mover’s
chances. Select a row for replies and the expected line. **Try move** follows
the selected legal play with the real cards. **Real game** returns to the fork.

Live search reports about four times per second and stops at 12,000 looks by default
(allowing the last batch to finish), or a proof. Returning restores the cached
summary while a fresh tree catches up. **Review whole hand** uses 500 looks per
position plus any remaining initial checks. Cancel returns to the previous
live/paused setting. Deeper cached results take precedence.

Loss in percentage points compares the recorded play to the best fully checked
move in that same search. Forced moves and unavailable comparisons get no mark.
Inaccuracy, mistake and blunder start at 5%, 10% and 20% of the available swing
between winning and losing at the current card counts (minimum swing 1 percentage
point to limit noise at extreme scores). At 49–49 the hand decides the series.
Run `node test_analysis.mjs` for the stand-in page and real-worker tests.
An optional quoted glob argument selects saved files to validate.

The **Engine** switch pauses and resumes live search. **Engine settings** changes
the look limit (500–24,000) or enables **Infinite**. Infinite keeps searching until
paused, navigated away from or proven. It recycles the tree about every 8,000 looks and takes brief CPU breaks. It also stops when the search resolves the position or the one-card solver finishes checking its choice.

Series positions rank moves by series win chance (49–49 uses the single-game net).
Expand **Hand outcomes and points** for the best or selected move's hand win/loss
range, resolved score probabilities and expected net points range. These use
the explored tree and its reply probabilities. Unresolved branches are shown
separately because the series net does not predict a score distribution.

## Play and review layout

Start a single game or series from the left sidebar. The engine and compact
move record are on the right. The engine switch starts off. During play it
shows a configurable number of recommendations for your turn, using only your
hand and public information. The live hint worker has its own queue.

After the hand, **Analyse** opens whole-hand review in the board area. A move
record entry opens review at that position. **Auto-analyse finished hands**
starts the same review automatically. Completed live hints can fill in review
positions when they cover the actual move. **Back to game** restores the
finished board and its series state. In the move record, repeated ranks denote
multiple cards, 0 denotes ten and a dash denotes a pass. Straights show the low and high ranks with a hyphen, such as 5-0, 55-00 or 555-000. Two-rank runs are written out, as 3344 or 333444. Full houses put the triple first, as in 55500. Variations have a
branch marker and a return control.

On your turn, right-click selects a rank. With only the matching endpoints
selected, right-click an interior rank to fill a legal single, double or triple
straight. A valid ordinary rank selection takes priority.
