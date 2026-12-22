"""Checks for series training.
  --data PREFIX --table T   every row's label is the table's value for its hand's result, every
                            score is there, openers and points make sense
  --model M --table T       what the net thinks a new hand is worth at some scores (mean over
                            real deals) against the table, and how much its moves change with
                            the score. Fails if the net ignores the score.
"""

import argparse
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

from analysis.series_table import N, after_win, read

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--table", required=True)
ap.add_argument("--model")
a = ap.parse_args()
V, nat = read(a.table)
g = pq.read_table(f"{a.data}_games.parquet").to_pandas()

if not a.model:
    pts, i = g[["pts0", "pts1"]].to_numpy(), np.arange(len(g))
    w, f = g.winner.to_numpy(), g.first_player.to_numpy()
    value = after_win(V, pts[i, w], pts[i, 1 - w], g.loser_cards.to_numpy())
    op, ot = pts[i, f], pts[i, 1 - f]
    assert ((op > 0) | (ot == 0)).all(), "an opener with no points at a later score"
    row = np.full(g.game_id.max() + 1, -1)
    row[g.game_id] = i
    for kind in ("player", "opp"):
        t = pq.read_table(
            f"{a.data}_{kind}.parquet",
            columns=["game_id", "owner_seat", "value", "margin"],
        ).to_pandas()
        r = row[t.game_id]
        won = t.owner_seat.to_numpy() == w[r]
        bad = np.abs(t.value.to_numpy() - np.where(won, value[r], 1 - value[r])) > 1e-4
        m = np.where(won, 1, -1) * g.loser_cards.to_numpy()[r]
        assert not bad.any(), f"{kind}: {bad.sum()} labels differ from the table"
        assert (t.margin.to_numpy() == m).all(), f"{kind}: margins differ"
    n = np.zeros((N, N))
    np.add.at(n, (op, ot), 1)
    reach = np.ones((N, N), bool)
    reach[0] = False
    reach[0, 0] = True
    print(
        f"[check] {len(g)} hands, labels match the table; hands per score: least {n[reach].min():.0f}, "
        f"median {np.median(n[reach]):.0f}, 0-0 {n[0, 0]:.0f}; cards left {g.loser_cards.mean():.2f}, "
        f"13+ {np.mean(g.loser_cards >= 13):.3f}"
    )
    sys.exit()

from nn.dataset_seq import make_seq_split
from nn.model_az import load_compose_matrix
from nn.train_az import masked_log_softmax
from nn.train_az_seq import _gather_h

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.jit.load(a.model, map_location=dev).eval()
C = load_compose_matrix().to(dev)
tl, _ = make_seq_split(
    [(f"{a.data}_games.parquet", f"{a.data}_player.parquet", f"{a.data}_opp.parquet")],
    2048,
    dev,
    val_frac=0.0,
    seed=0,
    validate=False,
    series_v=None,
)
b = next(iter(tl))
with torch.no_grad():
    H = model.forward_full(b["tokens"])
    h = _gather_h(H, b["p_local"], b["p_hist"])
    first = b["p_hist"] == 0

    def run(x, y):
        k = len(h)
        c = lambda z: torch.full((k,), float(z), device=dev)
        v, pol, *_ = model.readout(
            h,
            b["p_hand"],
            b["p_opp"],
            b["p_osz"],
            b["p_usz"],
            c(1),
            c(x / 50),
            c(y / 50),
        )
        return v, masked_log_softmax(pol @ C.t(), b["p_mask"])

    grid = [
        (0, 0),
        (10, 10),
        (25, 5),
        (5, 25),
        (25, 25),
        (45, 5),
        (5, 45),
        (40, 40),
        (45, 30),
        (30, 45),
        (49, 49),
    ]
    v0, l0 = run(49, 49)
    net, tab = [], []
    print("score    net   table  moves changed vs 49-49")
    for x, y in grid:
        v, l = run(x, y)
        net.append(v[first].mean().item())
        tab.append(V[x, y])
        print(
            f"{x:2d}-{y:<2d}   {net[-1]:.3f}  {tab[-1]:.3f}  {(l.argmax(1) != l0.argmax(1)).float().mean().item():.3f}"
        )
err, r = np.abs(np.array(net) - tab).mean(), np.corrcoef(net, tab)[0, 1]
print(f"[check] {a.model}: mean difference {err:.3f}, correlation {r:.3f}")
if r < 0.95 or err > 0.06:
    sys.exit("[check] the net does not follow the score")
