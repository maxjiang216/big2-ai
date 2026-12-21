"""Linear probes for game concepts, and what the value head misses.

    .venv/bin/python -m nn.interp.probes runs/interp/gen20_on23.npz [--rows 60000]

For each concept: held-out R^2 (ridge, split by game) from
  inp    the net's raw side inputs (hand exact 48, oppmax thermo 48, sizes, side)
  h      the transformer's history hidden (128)
  inp+h  both: what history adds on top of counting = (inp+h) - inp
  z      the shared trunk every head reads (256)
Hidden concepts (opp_*) are invisible to the net: their probes ask what it infers.
Residual: gradient boosting of (result - value head) on the concepts. Concepts that
explain the residual but probe poorly from z are candidates for aux targets or inputs.
Writes runs/interp/probes.json next to the npz.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from nn.dataset import RANK_MAX_COUNTS
from nn.interp.concepts import build_concepts

RMAX = np.asarray(RANK_MAX_COUNTS)


def enc(counts: np.ndarray, thermo: bool) -> np.ndarray:
    out = []
    for r, mx in enumerate(RMAX):
        k = np.arange(1, mx + 1)
        c = counts[:, r : r + 1]
        out.append((c >= k) if thermo else (c == k))
    return np.concatenate(out, 1).astype(np.float32)


def r2(Xtr, ytr, Xte, yte, alpha=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    m = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
    return r2_score(yte, m.predict((Xte - mu) / sd))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()
    d = dict(np.load(cfg.npz))
    rng = np.random.default_rng(cfg.seed)
    idx = np.sort(rng.choice(len(d["side"]), cfg.rows, replace=False))
    C = build_concepts(d, idx)
    g = d["gidx"][idx]
    test = (g % 5) == 0
    inp = np.concatenate(
        [
            enc(d["hand"][idx], False),
            enc(d["oppmax"][idx], True),
            np.stack([d["osz"][idx], d["usz"][idx], d["side"][idx]], 1),
        ],
        1,
    )
    h = d["h"][idx].astype(np.float32)
    z = d["z"][idx].astype(np.float32)
    feats = {"inp": inp, "h": h, "inp+h": np.concatenate([inp, h], 1), "z": z}

    res = {}
    print(
        f"{'concept':28s} {'mean':>6s} "
        + " ".join(f"{k:>7s}" for k in feats)
        + "   hist adds"
    )
    for name, y in C.items():
        if y.std() < 1e-9:
            continue
        row = {k: r2(X[~test], y[~test], X[test], y[test]) for k, X in feats.items()}
        row["mean"] = float(y.mean())
        res[name] = row
        print(
            f"{name:28s} {y.mean():6.2f} "
            + " ".join(f"{row[k]:7.3f}" for k in feats)
            + f"   {row['inp+h'] - row['inp']:+.3f}"
        )

    # Value residual: what the value head gets wrong, explained by concepts (player rows).
    pr = d["side"][idx] == 1
    resid = C["value_t"] - d["v"][idx]
    names = [k for k in C if k not in ("value_t", "margin_t")]
    X = np.stack([C[k] for k in names], 1)
    tr, te = pr & ~test, pr & test
    gb = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0
    ).fit(X[tr], resid[tr])
    rr2 = r2_score(resid[te], gb.predict(X[te]))
    pi = permutation_importance(gb, X[te], resid[te], n_repeats=5, random_state=0)
    order = np.argsort(-pi.importances_mean)
    print(f"\nvalue residual (result - v), player rows: R^2 from concepts = {rr2:.4f}")
    imp = []
    for j in order[:12]:
        print(f"  {names[j]:28s} {pi.importances_mean[j]:+.5f}")
        imp.append((names[j], float(pi.importances_mean[j])))
    # Same but hidden-only vs public-only concepts, to separate "unknowable" from "missed"
    hidden = [
        i
        for i, k in enumerate(names)
        if k.startswith("opp_")
        and k
        not in (
            "opp_passes",
            "opp_declined_single_max",
            "opp_declined_single_n",
            "opp_leads",
            "opp_last_lead_rank",
        )
    ] + [names.index("plays_diff")]
    public = [
        i for i in range(len(names)) if i not in hidden and names[i] != "opp_plays"
    ]
    out = {"probes": res, "resid_r2_all": rr2, "resid_importance": imp}
    for lab, cols in (("public", public), ("hidden", hidden)):
        m = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=0
        ).fit(X[tr][:, cols], resid[tr])
        out[f"resid_r2_{lab}"] = r2_score(resid[te], m.predict(X[te][:, cols]))
        print(f"  residual R^2 from {lab} concepts only: {out[f'resid_r2_{lab}']:.4f}")
    bce = lambda t, p: float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))
    print(
        f"  value BCE (player rows, test): {bce(C['value_t'][te], d['v'][idx][te]):.4f}"
    )
    with open(os.path.join(os.path.dirname(cfg.npz), "probes.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
