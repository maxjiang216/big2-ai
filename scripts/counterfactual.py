"""Counterfactual playouts: natural move vs the CPU's choice, from real self-play deals.

    uv run python scripts/counterfactual.py make data/TAG [per_bucket] > positions.txt
    bin-cf/eval_az_match --positions positions.txt --model-a NET --model-b NET \\
        --sims 200 --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 \\
        --fuser 0 --dump dump.txt
    uv run python scripts/counterfactual.py report data/TAG positions.txt dump.txt

Positions come from TAG_deviations.parquet (scripts/deviations.py): decisions where the
search's best move was not the natural one. Each is replayed from the real deal (both
hands known, since self-play records them), then game A plays the natural move and game
B the CPU's choice, and the same net plays out both. One playout per arm (the search is
deterministic), so single positions are noisy; the mean paired difference over many
positions is an unbiased read on which move wins more, with the opponent's real hand
drawn from the true distribution. Unlike the search's own values it has no depth bias.
"""

import sys

import json
import numpy as np
import pandas as pd

MOVES = json.load(open("web/az_moves.json"))["moves"]
CARDS = np.array([m["cards"] for m in MOVES])


def make(tag: str, per_bucket: int) -> None:
    r = pd.read_parquet(f"{tag}_deviations.parquet")
    r = r[(r.bucket != "natural") & r.nat.notna()]
    r = r.groupby("bucket", group_keys=False).apply(
        lambda d: d.sample(min(len(d), per_bucket), random_state=0)
    )
    games = pd.read_parquet(f"{tag}_games.parquet").set_index("game_id")
    player = pd.read_parquet(f"{tag}_player.parquet").set_index(["game_id", "hist_idx"])
    r.to_csv(f"{tag}_cf_rows.csv", index=False)  # same order as the printed lines
    for _, x in r.iterrows():
        g, h = int(x["game"]), int(x["hist"])
        moves = list(games.loc[g, "moves"])[:h]
        first = int(games.loc[g, "first_player"])
        row = player.loc[(g, h)]
        mover = int(row["owner_seat"])
        assert mover == first ^ (h % 2), (g, h)  # two players strictly alternate
        cur = {
            mover: row[[f"hand_{i}" for i in range(13)]].to_numpy(int),
            1 - mover: row[[f"opp_hand_{i}" for i in range(13)]].to_numpy(int),
        }
        dealt = {
            s: cur[s]
            + sum(
                (CARDS[m] for i, m in enumerate(moves) if first ^ (i % 2) == s),
                np.zeros(13, int),
            )
            for s in (0, 1)
        }
        assert dealt[0].sum() == dealt[1].sum() == 16, (g, h, dealt)
        print(
            first,
            *dealt[0],
            *dealt[1],
            len(moves),
            *moves,
            int(x["nat"]),
            int(x["choice"]),
        )


def report(tag: str, pos_file: str, dump: str) -> None:
    p = pd.read_csv(f"{tag}_cf_rows.csv")
    if "bucket" not in p:  # groupby.apply drops the grouping column
        b = pd.read_parquet(f"{tag}_deviations.parquet")[["game", "hist", "bucket"]]
        p = p.merge(b, on=["game", "hist"], how="left", validate="one_to_one")
    won = {int(a): int(b) for a, b, *_ in (l.split() for l in open(dump))}
    assert len(won) == 2 * len(p) == 2 * sum(1 for _ in open(pos_file))
    p["nat_won"] = [won[2 * i] for i in range(len(p))]
    p["choice_won"] = [won[2 * i + 1] for i in range(len(p))]
    p["diff"] = p.choice_won - p.nat_won

    def summ(d):
        n = len(d)
        m, se = (
            d["diff"].mean(),
            d["diff"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
        )
        return pd.Series(
            dict(
                n=n,
                natural_wins=d.nat_won.mean(),
                choice_wins=d.choice_won.mean(),
                diff=m,
                ci_lo=m - 1.96 * se,
                ci_hi=m + 1.96 * se,
                search_said=d["gap"].mean(),
                choice_only=(d["diff"] > 0).sum(),
                natural_only=(d["diff"] < 0).sum(),
            )
        )

    print(
        "diff = choice win rate - natural win rate in playouts; search_said = the search's gap\n"
    )
    print(p.groupby("bucket").apply(summ).round(3).to_string())
    print("\nall:", summ(p).round(3).to_dict())
    p["nat_shallow"] = np.where(
        p.looks_n < 20, "natural <20 looks", "natural >=20 looks"
    )
    print("\n" + p.groupby("nat_shallow").apply(summ).round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300)
    else:
        report(*sys.argv[2:5])
