"""Turn single hands into hands of a series, to teach a single-game net what a score is worth
before it plays any. Each hand gets a score (half by how often it comes up in a series, half
even), and every row the chance to win the series after the hand's result, from the table.
The moves stay those of play that only wants to win the hand.

  python -m scripts.series_relabel --table data/series1_table0.csv --init models/x.pt \
      --init-out models/series1_init.pt --out data/series1_boot1 --data data/climb2_seq_gen34
"""

import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from analysis.series_table import N, after_win, read

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument(
    "--data", required=True, help="prefix of _games, _player and _opp.parquet"
)
ap.add_argument("--out", required=True)
ap.add_argument("--init")
ap.add_argument("--init-out")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
V, nat = read(a.table)

games = pq.read_table(f"{a.data}_games.parquet")
g = games.select(["game_id", "first_player", "winner", "loser_cards"]).to_pandas()
n = len(g)
scores = np.array([(0, 0)] + [(x, y) for x in range(1, N) for y in range(N)])
p = nat[scores[:, 0], scores[:, 1]]
pick = rng.choice(len(scores), n, p=p / p.sum())
even = rng.permutation(n)[: n // 2]
pick[even] = rng.permutation(np.arange(len(even)) % len(scores))
opener, other = scores[pick].T
first, win = g.first_player.to_numpy(), g.winner.to_numpy()
pts = np.where(first[:, None] == np.arange(2), opener[:, None], other[:, None])
i = np.arange(n)
value = after_win(
    V, pts[i, win], pts[i, 1 - win], g.loser_cards.to_numpy()
)  # the winner's


def put(t, name, x):
    k = t.schema.get_field_index(name)
    return t.set_column(k, t.schema.field(k), pa.array(x, type=t.schema.field(k).type))


games = put(put(games, "pts0", pts[:, 0]), "pts1", pts[:, 1])
pq.write_table(games, f"{a.out}_games.parquet")
row = np.full(g.game_id.max() + 1, -1)
row[g.game_id] = i
for kind in ("player", "opp"):
    t = pq.read_table(f"{a.data}_{kind}.parquet")
    r = row[t.column("game_id").to_numpy()]
    assert (r >= 0).all()
    won = t.column("owner_seat").to_numpy() == win[r]
    assert (
        won == (t.column("value").to_numpy() == 1.0)
    ).all(), "labels disagree with the winner"
    pq.write_table(
        put(t, "value", np.where(won, value[r], 1 - value[r]).astype(np.float32)),
        f"{a.out}_{kind}.parquet",
    )
print(f"[relabel] {n} hands -> {a.out}, {len(set(pick))} scores")

if a.init:
    # The net has only seen 49-49, so its two score weights mean nothing. Start them small and
    # random, with the bias moved so that nothing changes at 49-49.
    m = torch.jit.load(a.init, map_location="cpu")
    w = dict(m.named_parameters())
    key = next(k for k in w if k.endswith("size_embed.weight"))
    W, b = w[key], w[key.replace("weight", "bias")]
    with torch.no_grad():
        new = (
            torch.randn(W.shape[0], 2, generator=torch.Generator().manual_seed(1))
            * 0.25
        )
        b += ((W[:, 3:] - new) * 49 / 50).sum(1)
        W[:, 3:] = new
    m.save(a.init_out)
