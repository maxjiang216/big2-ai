"""Input-group ablations and attention-head roles.

    .venv/bin/python -m nn.interp.ablate_attn --model models/climb2_seq_gen20.pt \\
        --data data/climb2_seq_gen23 [--games 4000]

Ablations (player rows: value BCE, policy CE vs visit targets; opp rows: behavior NLL):
replace one input group by its batch mean (h = history hidden, hand, oppmax, sizes) or
zero h (the memory-off control). Attention: for each layer/head, the mean share of the
readout position's attention on BOS, the last move, the last pass, own vs opponent moves,
passes vs plays, and the mean distance back.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from nn.dataset_seq import make_seq_split
from nn.interp.collect import load_model
from nn.model_az import load_compose_matrix
from nn.train_az_seq import _gather_h, masked_log_softmax

EPS = 1e-6


def losses(model, C, batch, h_p, h_o, mod):
    out = {}
    for pre, h, otm in (("p", h_p, 1.0), ("o", h_o, 0.0)):
        n = h.shape[0]
        a = dict(
            h=h,
            hand=batch[f"{pre}_hand"],
            opp=batch[f"{pre}_opp"],
            osz=batch[f"{pre}_osz"],
            usz=batch[f"{pre}_usz"],
        )
        if mod:
            a = mod(a)
        z = model._readout_x(
            a["h"],
            a["hand"],
            a["opp"],
            a["osz"],
            a["usz"],
            torch.full((n,), otm, device=h.device),
            batch[f"{pre}_mpts"],
            batch[f"{pre}_opts"],
        )
        if pre == "p":
            v = model.value_head(z).clamp(EPS, 1 - EPS)
            out["value_bce"] = F.binary_cross_entropy(
                v, batch["p_value"], reduction="sum"
            ).item()
            lp = masked_log_softmax(model.policy_head(z) @ C.t(), batch["p_mask"])
            out["policy_ce"] = -(batch["p_policy"] * lp).sum().item()
            out["np"] = n
        else:
            lb = masked_log_softmax(model.behavior_head(z), batch["o_mask"])
            out["behavior_nll"] = F.nll_loss(
                lb, batch["o_target"], reduction="sum"
            ).item()
            out["no"] = n
    return out


def mean_of(x):
    return x.mean(0, keepdim=True).expand_as(x)


ABL = {
    "none": None,
    "h=0 (no memory)": lambda a: {**a, "h": torch.zeros_like(a["h"])},
    "h=mean": lambda a: {**a, "h": mean_of(a["h"])},
    "hand=mean": lambda a: {**a, "hand": mean_of(a["hand"])},
    "oppmax=mean": lambda a: {**a, "opp": mean_of(a["opp"])},
    "sizes=mean": lambda a: {**a, "osz": mean_of(a["osz"]), "usz": mean_of(a["usz"])},
}


def attention_maps(model, tokens):
    """Per layer: attention probs [B, H, S, S] of the full causal pass."""
    x = model._embed(tokens)
    S = x.shape[1]
    causal = torch.triu(torch.full((S, S), float("-inf"), device=x.device), diagonal=1)
    maps = []
    for blk in model.blocks:
        q, k, v = blk.qkv_proj(x)
        att = (q @ k.transpose(-1, -2)) / (q.shape[-1] ** 0.5) + causal
        p = att.softmax(-1)
        maps.append(p)
        x = blk.post(x, p @ v)
    return maps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cfg = ap.parse_args()
    dev = torch.device(cfg.device)
    model = load_model(cfg.model, dev)
    C = load_compose_matrix().to(dev)
    triple = (
        f"{cfg.data}_games.parquet",
        f"{cfg.data}_player.parquet",
        f"{cfg.data}_opp.parquet",
    )
    _, loader = make_seq_split([triple], 128, dev, val_frac=0.5, seed=1)

    tot = {k: {} for k in ABL}
    L, Hh = model.n_layers, model.n_heads
    cats = [
        "BOS",
        "last move",
        "2 back",
        "own moves",
        "opp moves",
        "passes",
        "plays",
        "dist",
    ]
    acc = np.zeros((L, Hh, len(cats)))
    nrow = 0
    seen = 0
    with torch.no_grad():
        for batch in loader:
            Hs = model.forward_full(batch["tokens"])
            hp = _gather_h(Hs, batch["p_local"], batch["p_hist"])
            ho = _gather_h(Hs, batch["o_local"], batch["o_hist"])
            for name, mod in ABL.items():
                for k, v in losses(model, C, batch, hp, ho, mod).items():
                    tot[name][k] = tot[name].get(k, 0.0) + v
            # attention at player readouts (owner to move) with hist >= 2
            maps = attention_maps(model, batch["tokens"])
            loc, hi = batch["p_local"], batch["p_hist"]
            keep = hi >= 2
            loc, hi = loc[keep], hi[keep]
            tok = batch["tokens"]
            S = tok.shape[1] + 1
            ar = torch.arange(S, device=dev)
            # key j>=1 is move j-1; owner to move at hist => move j-1 by opp iff (hist-(j-1)) odd
            for li, p in enumerate(maps):
                a = p[loc, :, hi, :]  # [n, H, S]
                valid = (ar.unsqueeze(0) <= hi.unsqueeze(1)).float()  # [n, S]
                mvid = torch.cat([torch.zeros_like(tok[:, :1]), tok], 1)[
                    loc
                ]  # key j -> move id
                is_pass = ((mvid == 0) & (ar.unsqueeze(0) >= 1)).float() * valid
                is_play = ((mvid != 0) & (ar.unsqueeze(0) >= 1)).float() * valid
                opp = (
                    ((hi.unsqueeze(1) - (ar.unsqueeze(0) - 1)) % 2) == 1
                ).float() * valid
                opp[:, 0] = 0
                own = valid.clone()
                own[:, 0] = 0
                own = own - opp
                masks = [
                    (ar.unsqueeze(0) == 0).float().expand_as(valid),
                    (ar.unsqueeze(0) == hi.unsqueeze(1)).float(),
                    (ar.unsqueeze(0) == hi.unsqueeze(1) - 1).float(),
                    own,
                    opp,
                    is_pass,
                    is_play,
                ]
                for ci, m in enumerate(masks):
                    acc[li, :, ci] += (a * m.unsqueeze(1)).sum((0, 2)).cpu().numpy()
                dist = (hi.unsqueeze(1) - ar.unsqueeze(0)).clamp(min=0).float() * valid
                acc[li, :, 7] += (a * dist.unsqueeze(1)).sum((0, 2)).cpu().numpy()
            nrow += loc.numel()
            seen += batch["tokens"].shape[0]
            if seen >= cfg.games:
                break

    print(
        f"ablations over {seen} games ({tot['none']['np']:.0f} player rows, {tot['none']['no']:.0f} opp rows)"
    )
    print(f"{'ablation':20s} {'value BCE':>10s} {'policy CE':>10s} {'behav NLL':>10s}")
    for name, t in tot.items():
        print(
            f"{name:20s} {t['value_bce'] / t['np']:10.4f} {t['policy_ce'] / t['np']:10.4f} "
            f"{t['behavior_nll'] / t['no']:10.4f}"
        )
    print(
        f"\nattention from the readout (owner to move, hist >= 2; {nrow} rows). Shares; dist = mean moves back"
    )
    print("layer.head " + " ".join(f"{c:>9s}" for c in cats))
    for li in range(L):
        for hh in range(Hh):
            r = acc[li, hh] / nrow
            print(f"  {li}.{hh}     " + " ".join(f"{x:9.3f}" for x in r))


if __name__ == "__main__":
    main()
