"""Chance to win a series (first to 50) from every score, from single-hand results.

A score is (a, b): points of the player who opens the next hand (the last winner; at 0-0 the
lowest spade) and of the other. Working back from the end,
  V(a, b) = sum over hand results of P(result | a, b) * V(score after it).

P(result | a, b) is one distribution for all scores (--shared: hands played without regard to
the score, as single games are), or a mix of the hands near (a, b) and that distribution. The
mix is used only if it predicts held-out hands better. The table is then made monotone (more
points of ours never hurt, more of theirs never help), which the search relies on; the largest
correction is printed and a big one stops the script.

  python -m analysis.series_table --games data/x_games.parquet --out data/x_table.csv [--shared]
"""

import argparse
import sys

import numpy as np
import pyarrow.parquet as pq

N = 50
POINTS = np.array([*range(1, 13), 20, 30, 40, 50])  # by cards left, 1..16


def points(cards):
    return POINTS[np.asarray(cards) - 1]


def load(paths):
    """Per hand: a, b (opener's view) and the result: 0-15 the opener wins and leaves 1-16
    cards, 16-31 it loses with 1-16 cards."""
    out = []
    for p in paths:
        t = pq.read_table(
            p, columns=["first_player", "winner", "loser_cards", "pts0", "pts1"]
        ).to_pandas()
        pts = t[["pts0", "pts1"]].to_numpy()
        i, first = np.arange(len(t)), t.first_player.to_numpy()
        res = t.loser_cards.to_numpy() - 1 + 16 * (t.winner.to_numpy() != first)
        out.append(np.stack([pts[i, first], pts[i, 1 - first], res], 1))
    return np.concatenate(out)


def counts(h):
    c = np.zeros((N, N, 32))
    np.add.at(c, (h[:, 0], h[:, 1], h[:, 2]), 1.0)
    return c


def blur(c, width):
    d = np.arange(N)[:, None] - np.arange(N)[None]
    k = np.exp(-0.5 * (d / width) ** 2)
    return np.einsum("ia,jb,abr->ijr", k, k, c, optimize=True)


def model(c, width, trust):
    """P(result | a, b): hands nearby, weighted by distance, plus `trust` hands of the average."""
    shared = c.sum((0, 1)) / c.sum()
    if width is None:
        return np.broadcast_to(shared, c.shape)
    near = blur(c, width)
    return (near + trust * shared) / (near.sum(-1, keepdims=True) + trust)


def choose(h, seed=0):
    """(width, trust) that predicts held-out hands best; (None, 0) unless clearly better than shared."""
    half = np.random.default_rng(seed).permutation(len(h)) % 2 == 0
    train, test = counts(h[half]), h[~half]
    at = (test[:, 0], test[:, 1], test[:, 2])
    base = np.log(np.maximum(model(train, None, 0)[at], 1e-9))
    best, pick = 0.0, (None, 0)
    for width in (2, 4, 8, 16):
        for trust in (100, 400, 1600):
            d = np.log(np.maximum(model(train, width, trust)[at], 1e-9)) - base
            z = d.mean() / (d.std() / len(d) ** 0.5)
            print(
                f"  width {width:2d} trust {trust:4d}: {1000 * d.mean():+.2f} millinats per hand (z {z:+.1f})"
            )
            if z > 2 and d.mean() > best:
                best, pick = d.mean(), (width, trust)
    return pick


def solve(P):
    """V and the expected number of hands per series that start at each score."""
    V, nat = np.zeros((N, N)), np.zeros((N, N))
    nat[0, 0] = 1.0
    order = [
        (a, s - a)
        for s in range(2 * N - 1)
        for a in range(max(0, s - N + 1), min(s, N - 1) + 1)
    ]
    for a, b in reversed(order):
        v = 0.0
        for k, p in enumerate(POINTS):
            v += P[a, b, k] * (1.0 if a + p >= N else V[a + p, b])
            v += P[a, b, 16 + k] * (0.0 if b + p >= N else 1.0 - V[b + p, a])
        V[a, b] = v
    for a, b in order:
        for k, p in enumerate(POINTS):
            if a + p < N:
                nat[a + p, b] += nat[a, b] * P[a, b, k]
            if b + p < N:
                nat[b + p, a] += nat[a, b] * P[a, b, 16 + k]
    return V, nat


def monotone(V):
    """The middle of the smallest monotone table above V and the largest one below it."""
    up = np.maximum.accumulate(np.maximum.accumulate(V, 0)[:, ::-1], 1)[:, ::-1]
    low = np.minimum.accumulate(np.minimum.accumulate(V[::-1], 0)[::-1], 1)
    return (up + low) / 2


def read(path):
    V, nat = np.zeros((N, N)), np.zeros((N, N))
    for line in open(path):
        if line[0].isdigit():
            a, b, v, n = line.split(",")
            V[int(a), int(b)], nat[int(a), int(b)] = float(v), float(n)
    return V, nat


def after_win(V, winner_pts, loser_pts, cards):
    """The winner's chance in the series after a hand (series_value_after_win)."""
    w = np.asarray(winner_pts) + points(cards)
    return np.where(w >= N, 1.0, V[np.minimum(w, N - 1), loser_pts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shared", action="store_true")
    a = ap.parse_args()
    h = load(a.games)
    width, trust = (None, 0) if a.shared else choose(h)
    V, nat = solve(model(counts(h), width, trust))
    M = monotone(V)
    fix = np.abs(M - V).max()
    how = (
        "one distribution for all scores"
        if width is None
        else f"nearby hands (width {width}, trust {trust})"
    )
    print(
        f"[table] {len(h)} hands, {how}; V(0,0) {M[0, 0]:.4f}, {nat.sum():.2f} hands per series, "
        f"opener wins {np.mean(h[:, 2] < 16):.4f}, largest monotone correction {fix:.4f}"
    )
    assert (np.diff(M, axis=0) >= 0).all() and (np.diff(M, axis=1) <= 0).all()
    if fix > 0.03:
        sys.exit("[table] the table is far from monotone: a bug or too few hands")
    with open(a.out, "w") as f:
        f.write(
            f"# {how}; {len(h)} hands from {' '.join(a.games)}\na,b,v,natural_freq\n"
        )
        for i in range(N):
            for j in range(N):
                f.write(f"{i},{j},{M[i, j]:.6f},{nat[i, j]:.8f}\n")


if __name__ == "__main__":
    main()
