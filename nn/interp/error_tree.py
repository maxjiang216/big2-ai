"""Where does the net disagree with its own search? Shallow decision trees on the error.

    .venv/bin/python -m nn.interp.error_tree data/climb2_seq_gen23 [--games 20000] [--depth 3]

Uses only what self-play logged (no net calls): the stats parquet has the net's value at
the root (root_nn) and the search's (root_value), plus the net's prior per root move; the
player parquet has the search's visit targets and our hand. The net is the champion that
played the self-play (gen 23 data = gen 20 net).

Targets (decisions with 2+ legal moves, owner to move):
  dv     root_value - root_nn, signed: where the net is too pessimistic (+) / optimistic (-)
  adv    |dv|: where the net misjudges what search corrects
  kl     KL(search target || prior): where the net's first guess at moves is off
Features are readable public facts, so each leaf reads as a rule. Fit on 80% of games,
leaf means reported on the other 20% (an honest check that a leaf is not noise).
Caveat: root_value is a max over noisy move values, so dv has an upward bias that grows
with the number of moves and with noise; compare leaves, not absolute levels.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.tree import DecisionTreeRegressor, _tree

from nn.interp.concepts import plays

MOVES = json.load(open("web/az_moves.json"))["moves"]
CARDS = np.array([m["cards"] for m in MOVES], dtype=np.int64)
RANK = np.array([m["rank"] for m in MOVES]) - 3  # 0..12
COMBO = np.array([m["combo"] for m in MOVES])
TOTAL = np.array([m["total"] for m in MOVES])
DECK = np.array([4] * 11 + [3, 1])
RANKS = "3 4 5 6 7 8 9 10 J Q K A 2".split()


def longest_run(h: np.ndarray) -> int:
    """Longest run of consecutive ranks held, 3..A (2 does not join straights)."""
    best = cur = 0
    for r in range(12):
        cur = cur + 1 if h[r] > 0 else 0
        best = max(best, cur)
    return best


def features(hand: np.ndarray, moves: list, hist: int, first: int, seat: int) -> dict:
    mv = np.asarray(moves[:hist], dtype=np.int64)
    disc = CARDS[mv].sum(0) if hist else np.zeros(13, np.int64)
    unseen = DECK - hand - disc
    last = int(mv[-1]) if hist else 0
    lead = last == 0
    own = np.array([(first + j) % 2 == seat for j in range(hist)], bool)
    opp_mv = mv[~own]
    declined = [
        RANK[mv[j - 1]]
        for j in range(1, hist)
        if not own[j] and mv[j] == 0 and mv[j - 1] != 0
    ]
    f = {
        "my_cards": int(hand.sum()),
        "lead": int(lead),
        "trick_kind": -1
        if lead
        else int(COMBO[last] if COMBO[last] <= 5 else 6),  # 6 = straight
        "trick_rank": -1 if lead else int(RANK[last]),
        "moves_so_far": hist,
        "opp_passes": int((opp_mv == 0).sum()),
        "opp_max_declined": max(declined) if declined else -1,
        "my_plays_to_empty": plays(tuple(int(x) for x in hand)),
        "my_singles": int((hand == 1).sum()),
        "my_pairs": int((hand == 2).sum()),
        "my_triples": int((hand == 3).sum()),
        "my_bombs": int((hand == 4).sum()),
        "my_longest_run": longest_run(hand),
        "my_top_rank": int(np.flatnonzero(hand)[-1]) if hand.any() else -1,
        "unseen_top_rank": int(np.flatnonzero(unseen)[-1]) if unseen.any() else -1,
        "unseen_2": int(unseen[12]),
        "unseen_A": int(unseen[11]),
        "my_low_3to7": int(hand[:5].sum()),
        "my_high_AA2": int(hand[11:].sum()),
    }
    f["i_hold_top_single"] = int(f["my_top_rank"] > f["unseen_top_rank"])
    for r in range(13):
        f[f"my_{RANKS[r]}"] = int(hand[r])
    return f


def describe(tree: DecisionTreeRegressor, names, Xte, yte, ytr_mean, label):
    t = tree.tree_
    leaf_te = tree.apply(Xte)
    rows = []

    def walk(node, path):
        if t.feature[node] == _tree.TREE_UNDEFINED:
            m = leaf_te == node
            rows.append(
                (
                    path or "all",
                    int(t.n_node_samples[node]),
                    float(t.value[node][0][0]),
                    int(m.sum()),
                    float(yte[m].mean()) if m.any() else float("nan"),
                )
            )
            return
        n, th = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], path + [f"{n} <= {th:.1f}"])
        walk(t.children_right[node], path + [f"{n} > {th:.1f}"])

    walk(0, [])
    rows.sort(key=lambda r: -abs(r[4] - ytr_mean) if label == "dv" else -r[4])
    print(
        f"\n=== {label}: mean {ytr_mean:.4f} (train), test R^2 {tree.score(Xte, yte):.3f}"
    )
    print(f"{'test mean':>9s} {'train mean':>10s} {'n test':>7s}  rule")
    for path, ntr, mtr, nte, mte in rows:
        print(
            f"{mte:9.4f} {mtr:10.4f} {nte:7d}  {' & '.join(path) if isinstance(path, list) else path}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument(
        "--min-leaf", type=float, default=0.03, help="smallest leaf, share of rows"
    )
    ap.add_argument("--out", default="")
    cfg = ap.parse_args()

    games = pq.read_table(
        f"{cfg.data}_games.parquet", columns=["game_id", "first_player", "moves"]
    ).to_pandas()
    keep = set(games.game_id.sample(min(cfg.games, len(games)), random_state=0))
    games = games[games.game_id.isin(keep)].set_index("game_id")

    st = pq.read_table(
        f"{cfg.data}_stats.parquet",
        columns=[
            "game_id",
            "hist_idx",
            "seat",
            "root_nn",
            "root_value",
            "move_id",
            "prior",
        ],
    ).to_pandas()
    st = st[st.game_id.isin(keep)]
    key = ["game_id", "hist_idx", "seat"]
    roots = (
        st.groupby(key, sort=False)
        .agg(
            root_nn=("root_nn", "first"),
            root_value=("root_value", "first"),
            n=("move_id", "size"),
        )
        .reset_index()
    )
    prior = {k: dict(zip(g.move_id, g.prior)) for k, g in st.groupby(key, sort=False)}

    hcols = [f"hand_{r}" for r in range(13)]
    pl = pq.read_table(
        f"{cfg.data}_player.parquet",
        columns=[
            "game_id",
            "hist_idx",
            "owner_seat",
            *hcols,
            "visit_moves",
            "visit_counts",
        ],
    ).to_pandas()
    pl = pl[pl.game_id.isin(keep)].rename(columns={"owner_seat": "seat"})
    df = roots.merge(pl, on=key, how="inner")
    df = df[df.n > 1].reset_index(drop=True)
    print(f"decisions: {len(df):,} from {len(keep):,} games")

    feats, kl = [], []
    for r in df.itertuples(index=False):
        hand = np.array([getattr(r, c) for c in hcols], np.int64)
        g = games.loc[r.game_id]
        feats.append(
            features(
                hand, list(g.moves), int(r.hist_idx), int(g.first_player), int(r.seat)
            )
        )
        vc = np.asarray(r.visit_counts, float)
        tgt = vc / vc.sum()
        pr = prior[(r.game_id, r.hist_idx, r.seat)]
        p = np.array([pr.get(int(m), 0.0) for m in r.visit_moves])
        p = np.clip(p / max(p.sum(), 1e-9), 1e-6, 1)
        kl.append(
            float(
                (tgt * (np.log(np.clip(tgt, 1e-12, 1)) - np.log(p)) * (tgt > 0)).sum()
            )
        )
    F = pd.DataFrame(feats)
    F["legal_moves"] = df.n.values
    y = {
        "dv": (df.root_value - df.root_nn).values,
        "adv": (df.root_value - df.root_nn).abs().values,
        "kl": np.array(kl),
    }
    test = (df.game_id.values % 5) == 0
    names = list(F.columns)
    X = F.values.astype(float)
    for label, t in y.items():
        tree = DecisionTreeRegressor(
            max_depth=cfg.depth,
            min_samples_leaf=int(cfg.min_leaf * (~test).sum()),
            random_state=0,
        ).fit(X[~test], t[~test])
        describe(tree, names, X[test], t[test], float(t[~test].mean()), label)
        imp = sorted(zip(tree.feature_importances_, names), reverse=True)[:6]
        print("  splits on: " + ", ".join(f"{n} {v:.2f}" for v, n in imp if v > 0))
    if cfg.out:
        F.assign(
            **y,
            game_id=df.game_id.values,
            hist_idx=df.hist_idx.values,
            seat=df.seat.values,
            root_nn=df.root_nn.values,
            root_value=df.root_value.values,
        ).to_parquet(cfg.out)


if __name__ == "__main__":
    main()
