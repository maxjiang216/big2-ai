"""How often does the net spend a stronger play when a weaker one was just as safe?

    uv run python scripts/wasted_strength.py data/TAG [games]

Two legal plays of the same shape are equally safe if exactly the same opponent plays
could beat them, judged from what the player can see. Only clean cases count: both
ranks are held in exactly the number used, so neither play breaks up a set (it may
still break a straight). Full houses must use the same pair. Uses the most examined
move, not the one played, which self-play draws at random. Needs TAG_stats.parquet.
"""

import json
import sys

import numpy as np
import pandas as pd

tag, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000
moves = json.load(open("web/az_moves.json"))["moves"]
cards = np.array([m["cards"] for m in moves])
total = np.array([m["total"] for m in moves])
NAME = {1: "single", 2: "pair", 3: "triple", 4: "full house"}
RANKS = "3 4 5 6 7 8 9 10 J Q K A 2".split()
DECK = np.array([4] * 11 + [3, 1])

stats = pd.read_parquet(f"{tag}_stats.parquet")
stats = stats[stats["game_id"] < limit]
player = pd.read_parquet(f"{tag}_player.parquet")
player = player[player["game_id"] < limit].set_index(["game_id", "hist_idx"])
hands = player[[f"hand_{r}" for r in range(13)]]
hands = dict(zip(hands.index, hands.to_numpy()))
games = pd.read_parquet(f"{tag}_games.parquet").set_index("game_id")["moves"]


def answers(m: int, unseen: np.ndarray, size: int) -> bytes:
    b = np.array(moves[m]["beating"], dtype=int)
    if not len(b):
        return b""
    return b[(total[b] <= size) & (cards[b] <= unseen).all(1)].tobytes()


rows = []
for (g, h), d in stats.groupby(["game_id", "hist_idx"], sort=False):
    hand = hands[(g, h)]
    unseen = DECK - hand - cards[np.asarray(games[g][:h], dtype=int)].sum(0)
    size = int(d["opp_size"].iloc[0])
    ids = d["move_id"].to_numpy()
    groups: dict = {}
    for m in ids:
        mv = moves[m]
        if mv["combo"] not in NAME:
            continue
        top = mv["rank"] - 3
        used = 3 if mv["combo"] == 4 else mv["combo"]
        if hand[top] == used:
            key = (mv["combo"], mv["aux"], answers(m, unseen, size))
            groups.setdefault(key, []).append(m)
    best = d.loc[d["visits"].idxmax()]
    value = dict(zip(ids, d["value"]))
    looks = dict(zip(ids, d["visits"]))
    for key, ms in groups.items():
        if best["move_id"] in ms and len(ms) > 1:
            low = min(ms, key=lambda m: moves[m]["rank"])
            rows.append(
                {
                    "kind": NAME[key[0]],
                    "top": RANKS[moves[int(best["move_id"])]["rank"] - 3],
                    "options": len(ms),
                    "wasted": best["move_id"] != low,
                    "unbeatable": key[2] == b"",
                    "cheap_never_looked_at": looks[low] == 0,
                    "gap": best["value"] - value[low],
                }
            )
r = pd.DataFrame(rows)
n = stats.groupby(["game_id", "hist_idx"]).ngroups
print(f"{n} decisions, {len(r)} where the favourite had an equally safe alternative")
table = lambda g: g.agg(
    cases=("wasted", "size"),
    wasted=("wasted", "mean"),
    by_chance=("options", lambda o: (1 - 1 / o).mean()),
)
r["safety"] = np.where(r["unbeatable"], "cannot be beaten", "can be beaten")
for by in ("kind", "safety"):
    print("\n" + table(r.groupby(by)).round(3).to_string())
print(
    f"\noverall wasted: {r['wasted'].mean():.1%}; by chance {(1 - 1 / r['options']).mean():.1%}"
)
w = r[r["wasted"]]
print(
    f"of the wasted ones: cheaper move never looked at {w['cheap_never_looked_at'].mean():.1%},"
    f" its estimate was higher {np.mean(w['gap'].dropna() < 0):.1%},"
    f" mean estimate gap {w['gap'].mean():+.3f}"
)
