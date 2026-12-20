"""How does the net treat a four of a kind (or AAA) in its hand?

    uv run python scripts/broken_bombs.py data/TAG [games]

Looks at turns where the player holds a bomb and could also play without touching it
(passing counts). Splits options into: break it, play it as a bomb, leave it alone.
"""

import json
import sys

import numpy as np
import pandas as pd

tag, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000
moves = json.load(open("web/az_moves.json"))["moves"]
cards = np.array([m["cards"] for m in moves])
combo = np.array([m["combo"] for m in moves])
BOMB = np.array([4] * 11 + [3, 99])

p = pd.read_parquet(f"{tag}_player.parquet")
p = p[p["game_id"] < limit]
hand = p[[f"hand_{r}" for r in range(13)]].to_numpy()
keep = (hand >= BOMB).any(1)
held = dict(zip(zip(p["game_id"][keep], p["hist_idx"][keep]), hand[keep]))
s = pd.read_parquet(f"{tag}_stats.parquet")
s = s[s["game_id"] < limit]
s = s[[k in held for k in zip(s["game_id"], s["hist_idx"])]].copy()
h = np.array([held[k] for k in zip(s["game_id"], s["hist_idx"])])
c, cb = cards[s["move_id"]], combo[s["move_id"]]
touches = ((h >= BOMB) & (c > 0)).any(1)
s["use"] = np.where(~touches, "leave", np.where(cb == 5, "bomb", "break"))
key = ["game_id", "hist_idx"]
share = s.pivot_table(index=key, columns="use", values="prior", aggfunc="sum").fillna(0)
legal = s.pivot_table(index=key, columns="use", values="prior", aggfunc="size").fillna(
    0
)
ok = (legal["break"] > 0) & (legal["leave"] > 0)
fav = s.loc[s.groupby(key)["visits"].idxmax()].set_index(key)["use"]
lead = s.groupby(key)["lead"].first()
for name, sel in (("leading", ok & (lead == 1)), ("answering", ok & (lead == 0))):
    n = legal[sel].sum(1)
    print(f"\n{name}: {sel.sum()} turns with a bomb in hand")
    print(
        pd.DataFrame(
            {
                "share of legal moves": legal[sel].div(n, axis=0).mean(),
                "first instinct": share[sel].mean(),
                "favourite after search": fav[sel].value_counts(normalize=True),
            }
        )
        .fillna(0)
        .round(3)
        .to_string()
    )
