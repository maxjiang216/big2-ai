"""Which turns of self-play did the old recorder leave out, and what did it cost?

    uv run python scripts/audit_training_rows.py data/TAG models/az_seq.pt

Needs games recorded WITH hidden forced turns (TAG_{games,player,opp}.parquet).
Classifies every turn, then scores a net on the turns by class and by single rank.
"""

import json
import sys

import numpy as np
import pandas as pd
import torch

from nn.dataset_seq import SeqData, encode_exact_t, encode_thermo_t

tag, model_path = sys.argv[1], sys.argv[2]
moves = json.load(open("web/az_moves.json"))["moves"]
cards = np.array([m["cards"] for m in moves])
total = np.array([m["total"] for m in moves])
games = pd.read_parquet(f"{tag}_games.parquet")
player = pd.read_parquet(f"{tag}_player.parquet")
opp = pd.read_parquet(f"{tag}_opp.parquet")
hist = dict(zip(games["game_id"], games["moves"]))
prow = {
    (g, h): len(v)
    for g, h, v in zip(player["game_id"], player["hist_idx"], player["visit_moves"])
}
orow = {(g, h): i for i, (g, h) in enumerate(zip(opp["game_id"], opp["hist_idx"]))}
kinds = []
for g, ms in hist.items():
    first = games.loc[games["game_id"] == g, "first_player"].iloc[0]
    size = [16, 16]
    for h, m in enumerate(ms):
        seat = (first + h) % 2
        if prow.get((g, h)):
            k = "move trained"  # real choices, and proven wins in data made after 2026-12-20
        elif total[m] != size[seat] and m != 0 and size[1 - seat] == 1:
            k = "opponent on 1 card"
        elif total[m] == size[seat]:
            k = "goes out"
        elif m == 0:
            k = "forced pass"
        else:
            k = "proven win"
        size[seat] -= total[m]
        kinds.append((g, h, k, m, ms[h - 1] if h else 0))
t = pd.DataFrame(kinds, columns=["game_id", "hist_idx", "kind", "move", "last"])
t["in_opp"] = [(g, h) in orow for g, h in zip(t["game_id"], t["hist_idx"])]
print(f"{len(games)} games, {len(t)} turns")
print(
    t.groupby("kind")
    .agg(turns=("move", "size"), hidden_from_observer=("in_opp", "sum"))
    .assign(share=lambda d: d["turns"] / len(t))
    .round(3)
)
absent = [tgt not in set(l) for tgt, l in zip(opp["target_idx"], opp["legal"])]
print(f"actual reply missing from the observer's possible list: {np.mean(absent):.4%}")

net = torch.jit.load(model_path, map_location="cpu").eval()
data = SeqData([tuple(f"{tag}_{x}.parquet" for x in ("games", "player", "opp"))])
d = data.o
gid = games["game_id"].to_numpy()[d["grow"]]
kind = t.set_index(["game_id", "hist_idx"])
meta = kind.loc[list(zip(gid, d["hist"]))].reset_index()
T = lambda x: torch.as_tensor(x)


@torch.no_grad()
def run(idx, hand, oppmax, osz, usz, to_move):
    g, h = T(d["grow"][idx]), T(d["hist"][idx])
    z = torch.zeros(len(idx))
    return net(
        data.tokens[g].long(),
        h,
        encode_exact_t(T(hand[idx])),
        encode_thermo_t(T(oppmax[idx])),
        T(osz[idx]).float() / 16,
        T(usz[idx]).float() / 16,
        torch.full_like(z, to_move),
        z,
        z,
    )


# Observer's view: does it expect the move, and what does it think follows it?
out = {k: [] for k in ("p_pass", "node", "after")}
off, flat = d["legal_off"], d["legal_flat"]
pass_slot = d["target"][(meta["move"] == 0).to_numpy()][0]
for idx in np.array_split(np.arange(len(d["grow"])), max(1, len(d["grow"]) // 1024)):
    _, _, beh, qa = run(idx, d["hand"], d["oppmax"], d["osz"], d["usz"], 0.0)
    mask = torch.zeros_like(beh, dtype=torch.bool)
    for r, i in enumerate(idx):
        mask[r, T(flat[off[i] : off[i + 1]])] = True
    p = beh.masked_fill(~mask, -1e9).softmax(-1)
    out["p_pass"].append(p[:, pass_slot] * mask[:, pass_slot])
    out["node"].append((p * qa).sum(-1))
    out["after"].append(qa.gather(1, T(d["target"][idx]).unsqueeze(1)).squeeze(1))
for k in ("p_pass", "node", "after"):
    meta[k] = torch.cat(out[k]).numpy()
meta["won"] = d["value"]
meta["passed"] = meta["move"] == 0
meta["reply"] = meta["last"] != 0


def table(g):
    return g.agg(
        n=("won", "size"),
        pass_expected=("p_pass", "mean"),
        pass_real=("passed", "mean"),
        win_est=("node", "mean"),
        win_est_after_move=("after", "mean"),
        win_real=("won", "mean"),
    ).round(3)


pd.set_option("display.width", 160)
print("\nobserver's estimates on opponent replies, by what the opponent's turn was")
print(table(meta[meta["reply"]].groupby("kind")))
ranks = "3 4 5 6 7 8 9 10 J Q K A 2".split()
single = meta[(meta["reply"]) & (total[meta["last"]] == 1)].copy()
single["beating"] = cards[single["last"]].argmax(1)
print("\nsame, replies to a single, by its rank")
tab = table(single.groupby("beating"))
tab.index = [ranks[i] for i in tab.index]
print(tab)

# Mover's own view at leads it can prove it wins (search asks the net about these
# inside the lookahead, though it was never trained on them). Right answer: 1.0.
idx = np.flatnonzero((meta["kind"] == "proven win").to_numpy())
mover = d["opp_hand"]
disc = data._cumdisc(cards)[d["grow"], d["hist"]]
left = np.clip(np.array([4] * 11 + [3, 1]) - mover - disc, 0, None)
v = run(idx, mover, left, d["usz"], d["osz"], 1.0)[0].numpy()
print(
    f"\nproven wins, mover's own estimate (should be 1.0): n={len(v)} mean {v.mean():.3f},"
    f" below 0.9: {np.mean(v < 0.9):.1%}, below 0.5: {np.mean(v < 0.5):.1%}"
)
