"""Does the net represent hand composition and partitioning, and does it miss any of it?

    .venv/bin/python -m nn.interp.hand_probe runs/interp/gen20_on23.npz [--rows 60000]

Owner-to-move rows only. For each hand fact:
  ceiling  gradient boosting from the raw 13 rank counts: how well the fact can be computed
           from the hand at all (near 1 for anything mechanical)
  inp      ridge from the net's raw inputs (linear: a fact that needs combining scores low)
  z        ridge from the shared trunk every head reads
z well above inp means the net computes the fact; z far below ceiling means it does not
hold it linearly (it may still use it non-linearly).
Then the test that matters: do these facts explain the value head's error (result - v)?
If not, the net is not missing hand quality that these facts measure.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from nn.interp.concepts import build_concepts
from nn.interp.probes import enc, r2

MOVES = json.load(open("web/az_moves.json"))["moves"]
CARDS = np.array([m["cards"] for m in MOVES], dtype=np.int64)
COMBO = np.array([m["combo"] for m in MOVES])
TOTAL = np.array([m["total"] for m in MOVES])
KIND = {
    "pair": [2],
    "triple": [3],
    "full_house": [4],
    "bomb": [5],
    "straight5": [6],
    "straight6+": list(range(7, 15)),
    "double_straight": list(range(15, 22)),
    "triple_straight": list(range(22, 26)),
}
NONPASS = np.arange(1, len(MOVES))
BY_LOW = [
    NONPASS[(CARDS[NONPASS, r] > 0) & (CARDS[NONPASS, :r].sum(1) == 0)]
    for r in range(13)
]


@lru_cache(maxsize=None)
def best_partition(hand: tuple) -> tuple:
    """Lexicographically best split of the hand into legal plays:
    (plays, loose singles, -cards in 5+ card plays). Returns those three numbers."""
    h = np.array(hand)
    if not h.any():
        return (0, 0, 0)
    low = int(np.argmax(h > 0))
    best = None
    for m in BY_LOW[low]:
        if (CARDS[m] <= h).all():
            p, s, b = best_partition(tuple(h - CARDS[m]))
            cand = (p + 1, s + (COMBO[m] == 1), b - (TOTAL[m] if TOTAL[m] >= 5 else 0))
            if best is None or cand < best:
                best = cand
    return best


def hand_facts(hand: np.ndarray) -> dict:
    out = {
        k: [] for k in ["plays", "loose_singles", "cards_in_big", "n_distinct_moves"]
    }
    for k in KIND:
        out[f"has_{k}"] = []
        out[f"n_{k}"] = []
    for h in hand:
        fits = (CARDS[NONPASS] <= h).all(1)
        c = COMBO[NONPASS][fits]
        for k, codes in KIND.items():
            n = int(np.isin(c, codes).sum())
            out[f"has_{k}"].append(float(n > 0))
            out[f"n_{k}"].append(float(n))
        out["n_distinct_moves"].append(float(fits.sum()))
        p, s, b = best_partition(tuple(int(x) for x in h))
        out["plays"].append(float(p))
        out["loose_singles"].append(float(s))
        out["cards_in_big"].append(float(-b))
    return {k: np.array(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--rows", type=int, default=60000)
    cfg = ap.parse_args()
    d = dict(np.load(cfg.npz))
    rng = np.random.default_rng(0)
    pr = np.flatnonzero(d["side"] == 1)
    idx = np.sort(rng.choice(pr, min(cfg.rows, len(pr)), replace=False))
    hand = d["hand"][idx].astype(np.int64)
    test = (d["gidx"][idx] % 5) == 0
    H = hand_facts(hand)
    inp = np.concatenate(
        [
            enc(hand, False),
            enc(d["oppmax"][idx].astype(np.int64), True),
            np.stack([d["osz"][idx], d["usz"][idx]], 1),
        ],
        1,
    )
    z = d["z"][idx].astype(np.float32)
    raw = hand.astype(float)

    print(f"{'fact':24s} {'mean':>6s} {'ceiling':>8s} {'inp':>7s} {'z':>7s}")
    for k, y in H.items():
        if y.std() < 1e-9:
            continue
        gb = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(
            raw[~test], y[~test]
        )
        ceil = r2_score(y[test], gb.predict(raw[test]))
        print(
            f"{k:24s} {y.mean():6.2f} {ceil:8.3f} {r2(inp[~test], y[~test], inp[test], y[test]):7.3f} "
            f"{r2(z[~test], y[~test], z[test], y[test]):7.3f}"
        )

    # Value error vs hand facts (+ the earlier public concepts), owner-to-move rows.
    C = build_concepts(d, idx)
    resid = C["value_t"] - d["v"][idx]
    public = [
        k
        for k in C
        if not k.startswith("opp_")
        or k
        in (
            "opp_passes",
            "opp_declined_single_max",
            "opp_declined_single_n",
            "opp_leads",
            "opp_last_lead_rank",
        )
    ]
    public = [k for k in public if k not in ("value_t", "margin_t", "plays_diff")]
    sets = {
        "earlier public concepts": [C[k] for k in public],
        "hand facts only": list(H.values()),
        "both": [C[k] for k in public] + list(H.values()),
        "raw hand counts + sizes": [*raw.T, C["usz"], C["osz"]],
    }
    print(
        "\nvalue error (result - v) explained, held-out R^2 (0 = nothing systematic missed):"
    )
    for lab, cols in sets.items():
        X = np.stack(cols, 1)
        m = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=0
        ).fit(X[~test], resid[~test])
        print(f"  {lab:28s} {r2_score(resid[test], m.predict(X[test])):+.4f}")
    # A positive control: the same error explained by the opponent's real hand counts.
    X = np.concatenate([d["opp_true"][idx].astype(float), raw], 1)
    m = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, random_state=0
    ).fit(X[~test], resid[~test])
    print(
        f"  {'control: + opponent real hand':28s} {r2_score(resid[test], m.predict(X[test])):+.4f}"
    )


if __name__ == "__main__":
    main()
