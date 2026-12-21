"""Where is the opponent model (behavior head) wrong? Shallow trees on its error.

    .venv/bin/python -m nn.interp.behavior_tree data/climb2_seq_gen23 models/climb2_seq_gen20.pt \\
        [--games 10000] [--play-tau 0.015] [--tau 0.0455]

Self-play of a net against itself, so at each opponent turn the truth is known: the
opponent drew its move from its own search, at play_tau. Its policy target is
1e5 * exp((v - top) / tau) per move, so the play distribution is that target raised to
tau / play_tau. Behavior is trained on played moves, so this is what it should predict.

The opponent's search saw its own hand and the observer's net does not: part of any gap
is unavoidable. Signed errors are the clean test: a calibrated net has mean
(truth - prediction) = 0 in every slice of public facts, whatever the hidden cards.
Targets (every opponent turn the observer could not call for certain; forced moves count
as certain truth, since the observer cannot tell them apart):
  d_pass   P_true(pass) - P_net(pass)
  d_bomb   P_true(bomb) - P_net(bomb)
  d_rank   E_true[rank of reply] - E_net[...], over non-pass replies, renormalised
  kl       KL(true || net): the whole gap, unavoidable part included
Features: the observer's hand and public facts, as error_tree (my_* = observer).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.tree import DecisionTreeRegressor

from nn.dataset_seq import SeqData
from nn.interp.error_tree import describe, features
from scripts.move_ledger import predict

MOVES = json.load(open("web/az_moves.json"))["moves"]
HEAD = np.array([m["oppHead"] for m in MOVES])
COMBO = np.array([m["combo"] for m in MOVES])
RANK = np.array([m["rank"] for m in MOVES]) - 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("model")
    ap.add_argument("--games", type=int, default=10000)
    ap.add_argument("--play-tau", type=float, default=0.015)
    ap.add_argument("--tau", type=float, default=0.0455)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--min-leaf", type=float, default=0.03)
    ap.add_argument("--out", default="")
    cfg = ap.parse_args()
    torch.set_num_threads(4)

    data = SeqData(
        [tuple(f"{cfg.data}_{x}.parquet" for x in ("games", "player", "opp"))]
    )
    import pyarrow.parquet as pq

    gid = (
        pq.read_table(f"{cfg.data}_games.parquet", columns=["game_id"])
        .column(0)
        .to_numpy()
    )
    keep_g = np.zeros(data.G, bool)
    keep_g[
        np.random.default_rng(0).choice(data.G, min(cfg.games, data.G), replace=False)
    ] = True

    p_net, target = predict(data, torch.jit.load(cfg.model, map_location="cpu").eval())
    o, p = data.o, data.p

    # The opponent's own decision at the same moment: player row with the other seat.
    key_p = {
        (int(g), int(h), int(s)): i
        for i, (g, h, s) in enumerate(zip(p["grow"], p["hist"], p["owner"]))
    }
    slot_pass = HEAD[0]
    slot_bomb = np.zeros(p_net.shape[1], bool)
    slot_bomb[HEAD[COMBO == 5]] = True
    slot_rank = np.full(p_net.shape[1], np.nan)
    for m in MOVES[1:]:
        slot_rank[m["oppHead"]] = m["rank"] - 3

    expo = cfg.tau / cfg.play_tau
    rows, feats, ys = (
        [],
        [],
        {"d_pass": [], "d_bomb": [], "d_rank": [], "kl": [], "ll_played": []},
    )
    extra = {
        "p_pass": [],
        "q_pass": [],
        "played_pass": [],
        "p_bomb": [],
        "q_bomb": [],
        "played_bomb": [],
    }
    tokens = data.tokens.numpy()
    first = data.first_player.numpy()
    for i in range(len(o["grow"])):
        g, h, s = int(o["grow"][i]), int(o["hist"][i]), int(o["owner"][i])
        if not keep_g[g]:
            continue
        # Every turn the observer had to guess counts: with no recorded decision (forced
        # move) or a single option, the truth is the played move for certain.
        j = key_p.get((g, h, 1 - s))
        q = np.zeros(p_net.shape[1])
        vm = []
        if j is not None:
            vm = p["vm_flat"][p["vm_off"][j] : p["vm_off"][j + 1]]
            vc = p["vc_flat"][p["vm_off"][j] : p["vm_off"][j + 1]].astype(float)
        if len(vm) >= 2:
            q_mv = (vc / vc.max()) ** expo
            q_mv /= q_mv.sum()
            np.add.at(q, HEAD[vm], q_mv)
        else:
            q[target[i]] = 1.0
        if int((pn_mask := p_net[i] > 0).sum()) < 2:
            continue  # observer knew the move: nothing to guess
        pn = p_net[i].astype(float)
        if (
            q[pn <= 0].sum() > 1e-6
        ):  # truth outside the observer's legal set: data mismatch
            continue
        nz = q > 0
        ys["kl"].append(
            float((q[nz] * (np.log(q[nz]) - np.log(np.maximum(pn[nz], 1e-9)))).sum())
        )
        ys["d_pass"].append(q[slot_pass] - pn[slot_pass])
        extra["p_pass"].append(pn[slot_pass])
        extra["q_pass"].append(q[slot_pass])
        extra["played_pass"].append(float(target[i] == slot_pass))
        extra["p_bomb"].append(pn[slot_bomb].sum())
        extra["q_bomb"].append(q[slot_bomb].sum())
        extra["played_bomb"].append(float(slot_bomb[target[i]]))
        ys["d_bomb"].append(q[slot_bomb].sum() - pn[slot_bomb].sum())
        nr = ~np.isnan(slot_rank)
        qa, pa = q[nr].sum(), pn[nr].sum()
        if qa > 1e-6 and pa > 1e-6:
            ys["d_rank"].append(
                (q[nr] * slot_rank[nr]).sum() / qa - (pn[nr] * slot_rank[nr]).sum() / pa
            )
        else:
            ys["d_rank"].append(np.nan)
        ys["ll_played"].append(np.log(max(q[target[i]], 1e-9)))
        hand = o["hand"][i].astype(np.int64)
        f = features(hand, list(tokens[g]), h, int(first[g]), s)
        f["opp_cards"] = int(o["osz"][i])
        f["opp_moves"] = max(len(vm), 1)
        f["forced"] = int(len(vm) < 2)
        feats.append(f)
        rows.append((gid[g], h, s))
    F = pd.DataFrame(feats)
    print(
        f"opponent turns: {len(F):,} (observer saw 2+ possible moves) from {keep_g.sum():,} games"
    )
    ll = np.array(ys.pop("ll_played"))
    print(
        f"check: played move's mean log-prob under the reconstructed truth {ll.mean():.3f} "
        f"(near 0 = sharp; -inf would mean the reconstruction is wrong)"
    )
    test = (np.array([r[0] for r in rows]) % 5) == 0
    hidden = [
        "opp_moves",
        "forced",
    ]  # not public: a calibrated net need not be unbiased within them
    names = [c for c in F.columns if c not in hidden]
    X = F[names].values.astype(float)
    print(f"forced opponent moves: {F.forced.mean():.1%} of turns")
    for label, t in ys.items():
        t = np.asarray(t, float)
        ok = ~np.isnan(t)
        print(f"\n[{label}] overall mean {t[ok].mean():+.4f}")
        tree = DecisionTreeRegressor(
            max_depth=cfg.depth,
            min_samples_leaf=int(cfg.min_leaf * (ok & ~test).sum()),
            random_state=0,
        ).fit(X[ok & ~test], t[ok & ~test])
        describe(
            tree,
            names,
            X[ok & test],
            t[ok & test],
            float(t[ok & ~test].mean()),
            "dv" if label != "kl" else "kl",
        )
        imp = sorted(zip(tree.feature_importances_, names), reverse=True)[:6]
        print("  splits on: " + ", ".join(f"{n} {v:.2f}" for v, n in imp if v > 0))
    if cfg.out:
        F.assign(
            **{k: np.asarray(v, float) for k, v in ys.items()},
            **{k: np.asarray(v, float) for k, v in extra.items()},
            game_id=[r[0] for r in rows],
            hist_idx=[r[1] for r in rows],
            seat=[r[2] for r in rows],
        ).to_parquet(cfg.out)


if __name__ == "__main__":
    main()
