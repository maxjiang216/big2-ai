#!/usr/bin/env bash
# What were clean labels worth? Retrains the hidden-forced nets on the same games with
# every row given a random other game's result, as the old bug did, and plays all against gen 0.
set -uo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:.venv/lib/python3.13/site-packages/nvidia/cu13/lib" OMP_NUM_THREADS=1
EPOCHS=${EPOCHS:-30} DEALS=${DEALS:-1500}
uv run python - <<'P' || exit 1
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
g = pd.read_parquet("data/hf_games.parquet")
for src, dst in (("player", "player"), ("opp", "opp"), ("control", "control")):
    d = pd.read_parquet(f"data/hf_{src}.parquet")
    k = rng.integers(0, len(g), len(d))
    won = d["owner_seat"].to_numpy() == g["winner"].to_numpy()[k]
    d["value"] = won.astype(np.float32)
    d["margin"] = np.where(won, 1, -1) * g["loser_cards"].to_numpy()[k]
    d["margin"] = d["margin"].astype(np.int32)
    true = d["owner_seat"].to_numpy() == d["game_id"].map(g.set_index("game_id")["winner"]).to_numpy()
    print(f"{src}: scrambled labels agree with the winner {np.mean(won == true):.1%}")
    d.to_parquet(f"data/hfscr_{dst}.parquet", index=False)
P
for v in full control; do
  opp=data/hfscr_opp.parquet; [[ $v == control ]] && opp=data/hfscr_control.parquet
  uv run python -m nn.train_az_seq --games-data data/hf_games.parquet --player-data data/hfscr_player.parquet \
    --opp-data $opp --init models/az_seq.pt --out models/hfscr_$v.pt --epochs "$EPOCHS" --batch-games 256 --seed 0 \
    --no-validate 2>&1 | grep -E '\[seq\]|Error'
done
for m in hfscr_full hfscr_control; do
  echo "== $m vs az_seq"
  bin/eval_az_match --model-a models/$m.pt --model-b models/az_seq.pt --deals "$DEALS" --sims 200 --seed 99
done
echo "ALL DONE"
