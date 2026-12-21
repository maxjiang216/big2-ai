"""Pass-or-play decisions: counterfactual playouts of both options, then a model of which wins.

    python -m scripts.binary_cf make OUT TAG [TAG ...]       -> OUT_pos.txt, OUT_rows.parquet
    bin-cf/eval_az_match --positions OUT_pos.txt --model-a NET --model-b NET --sims 200 \\
        --depth2-a 1 --depth2-b 1 --blocks-a 1 --blocks-b 1 --broad-a 1 --broad-b 1 \\
        --fuser 0 --slots 2048 --threads 8 --device cuda --dump OUT_dump.txt
    python -m scripts.binary_cf report OUT

A decision is binary when the mover may pass and every other move is the same play up to
its kicker (one single, one pair, one full house rank with any pair, one bomb with any
extra card...). Self-play recorded both real hands, so each position is replayed from its
true deal: game 2i passes, game 2i+1 plays (the best-valued member of the play class), and
the same net plays out both, both seats, 200 looks. One playout per arm, so single
positions are noisy; means over many positions are unbiased, with the opponent's hidden
hand drawn from the real distribution. Caveat (as scripts/counterfactual.py): the net plays
both continuations, which may favour the arm it would have chosen itself.

report: per situation, the playout difference (play - pass) and how often the search's own
choice was the better arm; then a model fitted on public facts + the search's own numbers,
judged offline on held-out games: both arms were played, so the mean result of any choice
rule is known exactly up to playout noise.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MOVES = json.load(open("web/az_moves.json"))["moves"]
CARDS = np.array([m["cards"] for m in MOVES])
COMBO = np.array([m["combo"] for m in MOVES])
RANK = np.array([m["rank"] for m in MOVES]) - 3
NAME = {1: "single", 2: "pair", 3: "triple", 4: "full house", 5: "bomb"}
RANKS = "3 4 5 6 7 8 9 10 J Q K A 2".split()


def kind(m: int) -> str:
    c = COMBO[m]
    return NAME.get(c, "straight" if c <= 14 else "consecutive")


def make(out: str, tags: list[str]) -> None:
    rows, lines = [], []
    for ti, tag in enumerate(tags):
        st = pq.read_table(
            f"{tag}_stats.parquet",
            columns=[
                "game_id",
                "hist_idx",
                "seat",
                "our_size",
                "opp_size",
                "root_nn",
                "move_id",
                "prior",
                "value",
            ],
        ).to_pandas()
        st["combo"], st["rank"] = COMBO[st.move_id], RANK[st.move_id]
        g = st.groupby(["game_id", "hist_idx", "seat"], sort=False)
        has_pass = g.move_id.transform(lambda x: (x == 0).any())
        np_ = st[(st.move_id != 0) & has_pass]
        cls = np_.groupby(["game_id", "hist_idx", "seat"]).agg(
            nc=("combo", "nunique"), nr=("rank", "nunique")
        )
        binary = cls[(cls.nc == 1) & (cls.nr == 1)].index
        st = st.set_index(["game_id", "hist_idx", "seat"]).loc[binary].reset_index()
        games = (
            pq.read_table(
                f"{tag}_games.parquet", columns=["game_id", "first_player", "moves"]
            )
            .to_pandas()
            .set_index("game_id")
        )
        hc = [f"hand_{i}" for i in range(13)]
        oc = [f"opp_hand_{i}" for i in range(13)]
        player = pq.read_table(
            f"{tag}_player.parquet",
            columns=["game_id", "hist_idx", "owner_seat", *hc, *oc],
        ).to_pandas()
        player = player.set_index(["game_id", "hist_idx", "owner_seat"])
        n0 = len(rows)
        for (gid, h, seat), x in st.groupby(
            ["game_id", "hist_idx", "seat"], sort=False
        ):
            ps = x[x.move_id == 0].iloc[0]
            pl = x[x.move_id != 0]
            best = pl.loc[pl.value.idxmax()]
            moves = list(games.at[gid, "moves"])[:h]
            first = int(games.at[gid, "first_player"])
            try:
                pr = player.loc[(gid, h, seat)]
            except KeyError:
                continue
            cur = {seat: pr[hc].to_numpy(int), 1 - seat: pr[oc].to_numpy(int)}
            dealt = {
                s: cur[s]
                + sum(
                    (CARDS[m] for i, m in enumerate(moves) if first ^ (i % 2) == s),
                    np.zeros(13, int),
                )
                for s in (0, 1)
            }
            if not (dealt[0].sum() == dealt[1].sum() == 16):
                continue
            last = int(moves[-1])
            lines.append(
                " ".join(
                    map(
                        str,
                        [
                            first,
                            *dealt[0],
                            *dealt[1],
                            len(moves),
                            *moves,
                            0,
                            int(best.move_id),
                        ],
                    )
                )
            )
            rows.append(
                dict(
                    tag=ti,
                    game_id=int(gid),
                    hist_idx=int(h),
                    seat=int(seat),
                    my_cards=int(x.our_size.iat[0]),
                    opp_cards=int(x.opp_size.iat[0]),
                    facing=kind(last),
                    facing_rank=int(RANK[last]),
                    play_kind=kind(int(best.move_id)),
                    play_rank=int(RANK[int(best.move_id)]),
                    play_id=int(best.move_id),
                    n_members=len(pl),
                    root_nn=float(x.root_nn.iat[0]),
                    v_pass=float(ps.value),
                    v_play=float(best.value),
                    p_pass=float(ps.prior),
                    p_play=float(pl.prior.sum()),
                    moves_so_far=int(h),
                    **{f"my_{RANKS[r]}": int(cur[seat][r]) for r in range(13)},
                    **{
                        f"unseen_{RANKS[r]}": int(
                            4
                            - (r == 11)
                            - 3 * (r == 12)
                            - cur[seat][r]
                            - sum(CARDS[m][r] for m in moves)
                        )
                        for r in range(13)
                    },
                )
            )
        print(f"{tag}: {len(rows) - n0} binary decisions", file=sys.stderr)
    with open(f"{out}_pos.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_parquet(f"{out}_rows.parquet")
    print(f"{len(rows)} positions -> {out}_pos.txt", file=sys.stderr)


def report(out: str) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    p = pd.read_parquet(f"{out}_rows.parquet")
    won = {int(a): int(b) for a, b, *_ in (l.split() for l in open(f"{out}_dump.txt"))}
    n = len(p)
    if len(won) != 2 * n:
        print(f"warning: {len(won)} games for {n} positions; using complete pairs only")
    ok = np.array([2 * i in won and 2 * i + 1 in won for i in range(n)])
    p = p[ok].copy()
    idx = np.flatnonzero(ok)
    p["pass_won"] = [won[2 * i] for i in idx]
    p["play_won"] = [won[2 * i + 1] for i in idx]
    p["diff"] = p.play_won - p.pass_won  # +1: only playing won, -1: only passing won
    p["search_plays"] = p.v_play > p.v_pass
    p["net_plays"] = p.p_play > p.p_pass
    p["search_got"] = np.where(p.search_plays, p.play_won, p.pass_won)
    p["phase"] = pd.cut(
        p.my_cards, [0, 5, 10, 16], labels=["me 1-5", "me 6-10", "me 11-16"]
    )
    p["opp_phase"] = pd.cut(
        p.opp_cards, [0, 3, 7, 16], labels=["opp 1-3", "opp 4-7", "opp 8-16"]
    )
    p["band"] = pd.cut(
        p.facing_rank, [-1, 4, 8, 10, 12], labels=["3-7", "8-J", "Q-K", "A-2"]
    )

    def summ(d):
        m = len(d)
        se = d["diff"].std(ddof=1) / np.sqrt(m) if m > 1 else np.nan
        best = np.maximum(d.play_won, d.pass_won).mean()
        return pd.Series(
            dict(
                n=m,
                search_plays=d.search_plays.mean(),
                play_minus_pass=d["diff"].mean(),
                ci=1.96 * se,
                search_said=(d.v_play - d.v_pass).mean(),
                search_result=d.search_got.mean(),
                always_play=d.play_won.mean(),
                always_pass=d.pass_won.mean(),
                hindsight=best,
            )
        )

    print(f"{len(p):,} binary decisions, both arms played out\n")
    print("all:", summ(p).round(3).to_dict())
    for col in ["facing", "play_kind", "phase", "opp_phase", "band"]:
        print(f"\nby {col}")
        print(p.groupby(col, observed=True).apply(summ).round(3).to_string())
    print("\nby facing x phase (play - pass, n)")
    print(
        p.pivot_table(
            index="facing",
            columns="phase",
            values="diff",
            aggfunc=["mean", "size"],
            observed=True,
        )
        .round(3)
        .to_string()
    )

    # Can a model on the same information choose better than the search? Folds by game.
    feats = [c for c in p.columns if c.startswith(("my_", "unseen_"))] + [
        "opp_cards",
        "facing_rank",
        "play_rank",
        "n_members",
        "root_nn",
        "v_pass",
        "v_play",
        "p_pass",
        "p_play",
        "moves_so_far",
    ]
    X = (
        p[feats]
        .assign(
            facing=p.facing.astype("category").cat.codes,
            play_kind=p.play_kind.astype("category").cat.codes,
            my_cards=p.my_cards,
        )
        .to_numpy(float)
    )
    y = p["diff"].to_numpy(float)
    fold = (p.game_id.to_numpy() * 7 + p.tag.to_numpy()) % 5
    pred = np.zeros(len(p))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=200,
            l2_regularization=1.0,
            random_state=0,
        ).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    model_got = np.where(pred > 0, p.play_won, p.pass_won)
    agree = (pred > 0) == p.search_plays.to_numpy()
    d_rule = model_got - p.search_got.to_numpy()
    se = d_rule.std(ddof=1) / np.sqrt(len(p))
    print(
        f"\nmodel vs search, held-out (5 folds by game): model {model_got.mean():.4f}  search "
        f"{p.search_got.mean():.4f}  gain {d_rule.mean():+.4f} +- {1.96 * se:.4f}  (agree {agree.mean():.1%})"
    )
    dis = ~agree
    if dis.any():
        print(
            f"  where they disagree ({dis.sum():,}): model wins {model_got[dis].mean():.3f} vs search "
            f"{p.search_got.to_numpy()[dis].mean():.3f}"
        )
        print(
            p[dis]
            .assign(model_plays=pred[dis] > 0)
            .groupby(["facing", "model_plays"])
            .size()
            .to_string()
        )
    p.assign(model_pred=pred).to_parquet(f"{out}_report.parquet")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3:])
    else:
        report(sys.argv[2])
