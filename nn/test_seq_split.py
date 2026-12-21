"""Validation games: held out, whole, and only from the newest file.

Run:  python -m nn.test_seq_split NEWEST_TAG OLDER_TAG   (data/TAG_{games,player,opp}.parquet)
"""

import sys

import numpy as np
import pyarrow.parquet as pq
import torch

from nn.dataset_seq import make_seq_split

t = [
    tuple(f"data/{x}_{k}.parquet" for k in ("games", "player", "opp"))
    for x in sys.argv[1:3]
]
tl, vl = make_seq_split(t, 256, torch.device("cpu"), mix_decay=0.5, validate=False)
tr, va = (np.asarray(x.rows) for x in (tl, vl))
newest = pq.read_metadata(t[0][0]).num_rows
assert not set(tr) & set(va), "a game is in both sets"
assert len(tr) + len(va) == len(vl.tokens), "games lost"
assert va.max() < newest, "validation uses an older game"
assert tr.max() >= newest, "older games missing from training"
assert len(va) == int(newest * 0.1)
print(f"ok: {len(tr)} training games, {len(va)} held out of the newest {newest}")
