"""How hard are decisions? Obvious, binary, or nuanced, by kind of turn.

    .venv/bin/python -m nn.interp.difficulty data/climb2_seq_gen23 [--games 20000]

From self-play stats (the search's value for every root move). Per decision with 2+ moves:
  gap     best move's value - second best: how much a wrong pick costs at most
  stake   best - mean of the moves: how much a random pick would cost
  prior_cost  best - value of the net's top-prior move: what the net alone would lose
Kinds: lead, answering single / pair / triple / straight / full house / bomb, and
"pass or one play" when exactly two moves exist. Values are 200-look search estimates
(noisy: tiny gaps are partly noise).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MOVES = json.load(open("web/az_moves.json"))["moves"]
COMBO = np.array([m["combo"] for m in MOVES])
NAME = {1: "single", 2: "pair", 3: "triple", 4: "full house", 5: "bomb"}


def kind_of(last: int) -> str:
    if last == 0:
        return "lead"
    c = COMBO[last]
    return NAME.get(c, "straight" if c <= 14 else "consecutive pairs/triples")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--games", type=int, default=20000)
    cfg = ap.parse_args()
    games = pq.read_table(
        f"{cfg.data}_games.parquet", columns=["game_id", "moves"]
    ).to_pandas()
    games = games.sample(min(cfg.games, len(games)), random_state=0).set_index(
        "game_id"
    )
    st = pq.read_table(
        f"{cfg.data}_stats.parquet",
        columns=[
            "game_id",
            "hist_idx",
            "seat",
            "our_size",
            "opp_size",
            "move_id",
            "prior",
            "value",
        ],
    ).to_pandas()
    st = st[st.game_id.isin(games.index)]
    rows = []
    for (g, h, s), x in st.groupby(["game_id", "hist_idx", "seat"], sort=False):
        if len(x) < 2:
            continue
        v = np.sort(x.value.values)[::-1]
        moves = games.at[g, "moves"]
        last = int(moves[h - 1]) if h > 0 else 0
        k = kind_of(last)
        top_prior = x.value.values[np.argmax(x.prior.values)]
        rows.append(
            (
                k,
                len(x),
                v[0] - v[1],
                v[0] - v.mean(),
                v[0] - top_prior,
                int(x.our_size.iat[0]),
                int(x.opp_size.iat[0]),
            )
        )
    d = pd.DataFrame(
        rows,
        columns=[
            "kind",
            "moves",
            "gap",
            "stake",
            "prior_cost",
            "my_cards",
            "opp_cards",
        ],
    )
    d.loc[d.moves == 2, "kind"] = d.loc[d.moves == 2, "kind"] + " (2 moves)"
    d["class"] = np.select(
        [d.stake < 0.01, d.moves == 2], ["obvious (stake < 1 pt)", "binary"], "nuanced"
    )
    print(f"decisions with 2+ moves: {len(d):,}\n")
    print(d["class"].value_counts(normalize=True).round(3).to_string())
    t = d.groupby("kind").agg(
        share=("gap", "size"),
        moves=("moves", "mean"),
        stake=("stake", "mean"),
        gap=("gap", "mean"),
        close=("gap", lambda x: (x < 0.01).mean()),
        prior_cost=("prior_cost", "mean"),
    )
    t["share"] /= len(d)
    t["of_all_prior_cost"] = d.groupby("kind").prior_cost.sum() / d.prior_cost.sum()
    print(
        "\nby kind (values in win-chance points /100; close = best two within 1 point)"
    )
    print(t.sort_values("of_all_prior_cost", ascending=False).round(3).to_string())
    d["phase"] = pd.cut(d.my_cards, [0, 5, 10, 16], labels=["1-5", "6-10", "11-16"])
    print("\nnet-alone cost by phase and kind (mean, x100)")
    print(
        (
            d.pivot_table(
                index="kind",
                columns="phase",
                values="prior_cost",
                aggfunc="mean",
                observed=False,
            )
            * 100
        )
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
