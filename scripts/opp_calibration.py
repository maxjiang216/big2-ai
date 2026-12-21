"""Calibration of the opponent (behavior) head on self-play opp rows.

    .venv/bin/python scripts/opp_calibration.py MODEL.pt data/RUN_genN [max_games]

Use data the model generated itself (self-play by that champion) so that it predicts
its own play. For every opp row, every possible reply gets the net's probability (the
search's masked softmax over the observer's possible moves); buckets compare the
predicted probability with how often that reply was actually played. Also: by
opponent hand size, by reply kind, and answers to a triple by rank.
"""
import json
import sys

import numpy as np
import torch

from nn.dataset_seq import SeqData, SeqLoader
from nn.model_az_seq import Big2NetSeqAZ, load_token_feats
from nn.train_az import masked_log_softmax
from nn.train_az_seq import _gather_h

model_path, run = sys.argv[1], sys.argv[2]
max_games = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Big2NetSeqAZ(
    load_token_feats(), d_model=128, n_layers=3, n_heads=4, d_ff=256
).to(dev)
src = torch.jit.load(model_path, map_location=dev)
sd = dict(src.state_dict())
msd = model.state_dict()
for k in msd:
    if k in sd and sd[k].shape == msd[k].shape:
        msd[k] = sd[k]
model.load_state_dict(msd)
model.eval()

data = SeqData(
    [(f"{run}_games.parquet", f"{run}_player.parquet", f"{run}_opp.parquet")],
    validate=False,
)
rows = np.arange(min(data.G, max_games))
loader = SeqLoader(data, rows, 128, dev, shuffle=False)

moves = json.load(open("web/az_moves.json"))["moves"]
slot_combo = {}
slot_rank = {}
slot_total = {}
for m in moves:
    slot_combo.setdefault(m["oppHead"], m["combo"])
    slot_rank.setdefault(m["oppHead"], int(np.argmax(m["cards"])))
    slot_total.setdefault(m["oppHead"], m["total"])

P, Y, OSZ, KIND, TRIPLE_ANS = [], [], [], [], []
with torch.no_grad():
    for b in loader:
        H = model.forward_full(b["tokens"])
        ho = _gather_h(H, b["o_local"], b["o_hist"])
        n = ho.shape[0]
        z = torch.zeros(n, device=dev)
        out = model.readout_train(
            ho,
            b["o_hand"],
            b["o_opp"],
            b["o_osz"],
            b["o_usz"],
            z,
            b["o_mpts"],
            b["o_opts"],
        )
        prob = masked_log_softmax(out[2], b["o_mask"]).exp()
        mask = b["o_mask"].bool()
        tgt = b["o_target"]
        r, c = mask.nonzero(as_tuple=True)
        P.append(prob[r, c].cpu().numpy())
        Y.append((c == tgt[r]).cpu().numpy())
        OSZ.append(b["o_osz"][r].cpu().numpy())
        KIND.append(c.cpu().numpy())
        # rows answering a triple: every possible non-pass reply is a triple (combo of the slot)
        TRIPLE_ANS.append(np.zeros(len(r), dtype=bool))
        cc = c.cpu().numpy()
        rr = r.cpu().numpy()
        for row in np.unique(rr):
            sel = rr == row
            combos = {slot_combo.get(int(s)) for s in cc[sel] if s != 0}
            totals = {slot_total.get(int(s)) for s in cc[sel] if s != 0}
            if len(totals) == 1 and totals == {3} and len(combos) == 1:
                TRIPLE_ANS[-1][sel] = True
P, Y, OSZ, KIND, TA = map(np.concatenate, (P, Y, OSZ, KIND, TRIPLE_ANS))
osz = OSZ * 16 if OSZ.max() <= 1.0 else OSZ
print(
    f"{len(P):,} (row, possible reply) pairs from {len(rows)} games; replies played {Y.sum():,}"
)


def table(sel, title):
    print(f"-- {title}: predicted -> actual (pairs)")
    edges = [0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        s = sel & (P >= lo) & (P < hi)
        if s.sum() < 30:
            continue
        out.append(
            f"   [{lo:.2f},{hi:.2f}) {P[s].mean():.3f} -> {Y[s].mean():.3f}  ({s.sum():,})"
        )
    print("\n".join(out))


table(np.ones_like(Y, dtype=bool), "all")
for lo, hi in [(1, 3), (3, 6), (6, 11), (11, 17)]:
    table((osz >= lo) & (osz < hi), f"opponent holds {lo}-{hi - 1} cards")
pas = KIND == 0
print(f"-- pass: predicted {P[pas].mean():.3f}, actual {Y[pas].mean():.3f}")
for t in (1, 2, 3, 4, 5):
    s = np.array([slot_total.get(int(k)) == t for k in KIND]) & ~pas
    print(
        f"-- {t}-card replies: mean predicted {P[s].mean():.4f}, actual {Y[s].mean():.4f}, ratio {P[s].mean() / max(Y[s].mean(), 1e-9):.2f}"
    )
print(
    "-- answers to a triple, by rank of the triple played: predicted share, actual share"
)
RN = "3 4 5 6 7 8 9 10 J Q K A 2".split()
s = TA & ~pas
for rk in range(13):
    q = s & np.array([slot_rank.get(int(k)) == rk for k in KIND])
    if q.sum() >= 30:
        print(
            f"   {RN[rk]:>2}: predicted {P[q].mean():.3f}  actual {Y[q].mean():.3f}  ({q.sum():,} pairs)"
        )
