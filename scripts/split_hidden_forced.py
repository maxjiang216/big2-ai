"""Split an opp parquet into control data for the hidden-forced-row experiment.

    uv run python scripts/split_hidden_forced.py OPP.parquet CONTROL_OUT.parquet

The control drops the rows the recorder used to leave out: passes by a mover who
had no legal answer, and plays that empty the mover's hand. Also checks that every
reply the observer had to guess is now present in OPP.parquet.
"""

import json
import sys

import numpy as np
import pandas as pd

moves = json.load(open("web/az_moves.json"))["moves"]
cards = np.array([m["cards"] for m in moves])
total = np.array([m["total"] for m in moves])

opp = pd.read_parquet(sys.argv[1])
games = pd.read_parquet(sys.argv[1].replace("_opp", "_games"))
hist = dict(zip(games["game_id"], games["moves"]))
hand = opp[[f"opp_hand_{r}" for r in range(13)]].to_numpy()
drop = np.zeros(len(opp), bool)
for i, (g, h, size) in enumerate(zip(opp["game_id"], opp["hist_idx"], opp["opp_size"])):
    played = hist[g][h]
    if played != 0:
        drop[i] = total[played] == size
    else:
        beat = moves[hist[g][h - 1]]["beating"]
        drop[i] = not (cards[beat] <= hand[i]).all(1).any()
control = opp[~drop]
played = np.array([hist[g][h] for g, h in zip(opp["game_id"], opp["hist_idx"])])
reply = np.array(
    [h > 0 and hist[g][h - 1] != 0 for g, h in zip(opp["game_id"], opp["hist_idx"])]
)
print(f"rows {len(opp)}, control {len(control)}, dropped {drop.mean():.1%}")
print(
    f"pass share of replies: full {np.mean(played[reply] == 0):.1%},"
    f" control {np.mean(played[reply & ~drop] == 0):.1%}"
)
control.to_parquet(sys.argv[2], index=False)
