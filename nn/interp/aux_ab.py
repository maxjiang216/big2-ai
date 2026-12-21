"""Screening A/B for an extra aux head on the opponent's hand STRUCTURE.

    .venv/bin/python -m nn.interp.aux_ab --lam-struct 0   # control
    .venv/bin/python -m nn.interp.aux_ab --lam-struct 1   # with the head

Fine-tunes the gen-20 champion on gens 21-23 (validation = 10% of gen-23 games, the
trainer's split) with the production losses (_step), plus, when lam > 0, a struct head
on the shared trunk predicting from the opponent's real hand:
  opp holds a bomb (BCE), opp's top card beats my top card (BCE),
  opp's top rank (14-way CE: 13 ranks or empty).
Both arms build the head (same RNG use) and see the same batches. Compare the
validation v/p/b/q losses: a screen only, not strength.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn.dataset_seq import make_seq_split
from nn.interp.collect import load_model
from nn.model_az import load_compose_matrix
from nn.train_az_seq import _step


def top_rank(cnt):  # [N, 13] -> [N] 0..12, 13 = empty
    has = cnt > 0
    r = 12 - torch.argmax(has.flip(1).int(), 1)
    return torch.where(has.any(1), r, torch.full_like(r, 13))


def struct_targets(batch):
    ot = torch.cat([batch["p_opp_hand_cnt"], batch["o_opp_hand_cnt"]]).long()
    hand_cnt = torch.cat([_counts(batch["p_hand"]), _counts(batch["o_hand"])])
    bomb = (ot == 4).any(1).float()
    otop, mtop = top_rank(ot), top_rank(hand_cnt)
    beats = ((otop < 13) & ((mtop == 13) | (otop > mtop))).float()
    return bomb, beats, otop


_OFF = None


def _counts(exact48):
    from nn.dataset import RANK_MAX_COUNTS

    global _OFF
    if _OFF is None:
        _OFF = torch.cat([torch.arange(1, m + 1) for m in RANK_MAX_COUNTS]).float()
        _OFF = (
            _OFF,
            torch.repeat_interleave(torch.arange(13), torch.tensor(RANK_MAX_COUNTS)),
        )
    w, rk = _OFF[0].to(exact48.device), _OFF[1].to(exact48.device)
    out = torch.zeros(exact48.shape[0], 13, device=exact48.device)
    out.index_add_(1, rk, exact48 * w)
    return out.round().long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="models/climb2_seq_gen20.pt")
    ap.add_argument("--gens", default="21,22,23")
    ap.add_argument("--lam-struct", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-margin", type=float, default=1.0)
    ap.add_argument("--lam-ohand", type=float, default=1.0)
    cfg = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    model = load_model(cfg.init, dev)
    head = nn.Linear(256, 2 + 14).to(dev)
    C = load_compose_matrix().to(dev)
    triples = [
        tuple(f"data/climb2_seq_gen{g}_{s}.parquet" for s in ("games", "player", "opp"))
        for g in cfg.gens.split(",")
    ]
    tl, vl = make_seq_split(triples, 256, dev, val_frac=0.1, seed=0)
    stash = {}
    orig = model._readout_x

    def hooked(*a):
        x = orig(*a)
        stash["z"] = x
        return x

    model._readout_x = hooked
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-5)
    total = cfg.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=total, pct_start=0.05, final_div_factor=100
    )

    def struct_loss(batch):
        s = head(stash["z"])
        bomb, beats, otop = struct_targets(batch)
        return (
            F.binary_cross_entropy_with_logits(s[:, 0], bomb)
            + F.binary_cross_entropy_with_logits(s[:, 1], beats)
            + F.cross_entropy(s[:, 2:], otop)
        ), s

    def evaluate():
        model.eval()
        sums = torch.zeros(7)
        n = torch.zeros(7)
        with torch.no_grad():
            for b in vl:
                _, parts, (n_p, n_o) = _step(model, C, b)
                ls, _ = struct_loss(b)
                w = [n_p, n_p, n_o, n_o, n_p + n_o, n_p + n_o, n_p + n_o]
                for i, (x, wi) in enumerate(zip(list(parts) + [ls], w)):
                    sums[i] += float(x) * wi
                    n[i] += wi
        model.train()
        return (sums / n).tolist()

    t0 = time.time()
    r = evaluate()
    print(
        f"start  v={r[0]:.4f} p={r[1]:.4f} b={r[2]:.4f} q={r[3]:.4f} ohand={r[5]:.4f} struct={r[6]:.4f}"
    )
    for ep in range(1, cfg.epochs + 1):
        model.train()
        for b in tl:
            loss, _, _ = _step(
                model, C, b, lam_margin=cfg.lam_margin, lam_ohand=cfg.lam_ohand
            )
            ls, _ = struct_loss(b)
            # control: the head still trains (on a detached trunk) so its probe loss is comparable
            if cfg.lam_struct > 0:
                loss = loss + cfg.lam_struct * ls
            else:
                s = head(stash["z"].detach())
                bomb, beats, otop = struct_targets(b)
                loss = loss + (
                    F.binary_cross_entropy_with_logits(s[:, 0], bomb)
                    + F.binary_cross_entropy_with_logits(s[:, 1], beats)
                    + F.cross_entropy(s[:, 2:], otop)
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            sched.step()
        r = evaluate()
        print(
            f"epoch {ep} v={r[0]:.4f} p={r[1]:.4f} b={r[2]:.4f} q={r[3]:.4f} "
            f"core={sum(r[:4]):.4f} ohand={r[5]:.4f} struct={r[6]:.4f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
