"""When does the CPU leave the 'natural' play, and how sure was the search when it did?

    uv run python scripts/deviations.py data/TAG [games]

Hand structure: plays(hand) = fewest legal plays that empty the hand (any combo shape).
A move is CLEAN if plays(hand - move) == plays(hand) - 1: it is one unit of a best
split, so it breaks nothing. NATURAL move = the clean move with the lowest top rank
(fewest cards on ties: a single before a pair before a full house of the same rank).
Only decisions with at least one clean move count.

The CPU's choice is the move with the best search value (what the web plays; self-play
samples around it). Each choice falls in one bucket:
  natural      the natural move
  higher       another clean move of the same shape, higher rank (spends strength)
  other_shape  a clean move of another shape (leads only, e.g. pair instead of single)
  breaks       a move that costs structure (plays after >= plays before)
  pass         passes although a clean answer existed (follows only)
For the deviations: the search's value gap (choice - natural), looks on each, priors.
A small gap with few looks on the natural move is the depth-bias signature (a shallow
estimate compared with a deep one), not evidence the deviation is right.
"""

import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

tag, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000
MOVES = json.load(open("web/az_moves.json"))["moves"]
CARDS = np.array([m["cards"] for m in MOVES])
RANK = np.array([m["rank"] for m in MOVES])
TOTAL = np.array([m["total"] for m in MOVES])
COMBO = np.array([m["combo"] for m in MOVES])
SHAPE = {0: "pass", 1: "single", 2: "pair", 3: "triple", 4: "full house", 5: "bomb"}
shape = lambda m: SHAPE.get(int(COMBO[m]), "straight" if COMBO[m] <= 14 else "run")
RANKS = "3 4 5 6 7 8 9 10 J Q K A 2".split()
# Moves that contain each rank, for the "cover the lowest card first" recursion.
NONPASS = np.arange(1, len(MOVES))
BY_LOW = [
    NONPASS[(CARDS[NONPASS, r] > 0) & (CARDS[NONPASS, :r].sum(1) == 0)]
    for r in range(13)
]


@lru_cache(maxsize=None)
def plays(hand: tuple) -> int:
    h = np.array(hand)
    if not h.any():
        return 0
    low = int(np.argmax(h > 0))
    best = 99
    for m in BY_LOW[low]:  # some play of a best split must hold the lowest card
        if (CARDS[m] <= h).all():
            best = min(best, 1 + plays(tuple(h - CARDS[m])))
    return best


stats = pd.read_parquet(f"{tag}_stats.parquet")
stats = stats[stats["game_id"] < limit]
player = pd.read_parquet(f"{tag}_player.parquet")
player = player[player["game_id"] < limit].set_index(["game_id", "hist_idx"])
hands = player[[f"hand_{r}" for r in range(13)]]
hands = dict(zip(hands.index, hands.to_numpy()))
legal = dict(zip(player.index, player["legal"]))

rows = []
for (g, h), d in stats.groupby(["game_id", "hist_idx"], sort=False):
    hand = hands[(g, h)]
    lead = bool(d["lead"].iloc[0])
    ids = list(legal[(g, h)])
    if len(ids) < 2:
        continue
    base = plays(tuple(hand))
    after = {m: plays(tuple(hand - CARDS[m])) for m in ids if m != 0}
    clean = [m for m in after if after[m] == base - 1]
    if (
        not lead
    ):  # answering: a bomb is not a natural answer (answers to bombs drop out)
        clean = [m for m in clean if COMBO[m] != 5]
    if not clean:
        continue
    nat = min(clean, key=lambda m: (RANK[m], TOTAL[m]))
    value = dict(zip(d["move_id"], d["value"]))
    looks = dict(zip(d["move_id"], d["visits"]))
    prior = dict(zip(d["move_id"], d["prior"]))
    choice = int(d.loc[d["value"].idxmax(), "move_id"])
    if choice == nat:
        bucket = "natural"
    elif choice == 0:
        bucket = "pass"
    elif after[choice] >= base:
        bucket = "breaks"
    elif COMBO[choice] == COMBO[nat]:
        bucket = "higher"
    else:
        bucket = "other_shape"
    rows.append(
        dict(
            game=g,
            hist=h,
            lead=lead,
            our=int(d["our_size"].iloc[0]),
            opp=int(d["opp_size"].iloc[0]),
            bucket=bucket,
            nat=nat,
            choice=choice,
            gap=value[choice] - value.get(nat, np.nan),
            looks_c=looks[choice],
            looks_n=looks.get(nat, 0),
            prior_c=prior[choice],
            prior_n=prior.get(nat, np.nan),
            nat_shape=shape(nat),
            n_clean=len(clean),
        )
    )

r = pd.DataFrame(rows)
r["phase"] = np.where(r["opp"] <= 4, "opp<=4", np.where(r["our"] >= 12, "early", "mid"))
print(f"{len(r)} decisions with a clean move ({tag}, games < {limit})\n")
for by in ("lead", "phase"):
    t = pd.crosstab(r[by], r["bucket"], normalize="index").round(3)
    t["n"] = r.groupby(by).size()
    print(t.to_string(), "\n")

dev = r[r["bucket"] != "natural"]
print("deviations, by bucket:")
print(
    dev.groupby("bucket")
    .agg(
        n=("gap", "size"),
        gap_med=("gap", "median"),
        gap_lt_2pt=("gap", lambda x: (x < 0.02).mean()),
        looks_choice=("looks_c", "median"),
        looks_natural=("looks_n", "median"),
        nat_looks_lt20=("looks_n", lambda x: (x < 20).mean()),
        prior_choice=("prior_c", "median"),
        prior_natural=("prior_n", "median"),
        net_agrees=("prior_c", "size"),
    )
    .assign(
        net_agrees=lambda t: dev.assign(a=dev.prior_c > dev.prior_n)
        .groupby("bucket")["a"]
        .mean()
    )
    .round(3)
    .to_string()
)
print(
    "\nnet_agrees = the prior already preferred the deviation (search did not invent it)."
)
sus = dev[(dev.gap < 0.02) & (dev.looks_n < 20) & (dev.prior_n > dev.prior_c)]
print(
    f"suspect (gap < 2 pts, natural < 20 looks, prior favoured natural): {len(sus)} "
    f"= {len(sus) / len(r):.1%} of decisions, {len(sus) / max(len(dev), 1):.1%} of deviations"
)
out = f"{tag}_deviations.parquet"
r.to_parquet(out)
print(f"rows -> {out}")
