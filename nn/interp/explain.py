"""Why did the net say that? Attribution for single decisions, as text.

    .venv/bin/python -m nn.interp.explain runs/interp/gen20_on23.npz --rows 12 [--seed 0]
    .venv/bin/python -m nn.interp.explain runs/interp/gen20_on23.npz --index 12345

For a player-row decision: the position (as the net sees it), then integrated gradients
(32 steps, baseline = all-zero token features and an empty hand bit) of
  value      the net's win chance
  move       the log-probability of its favourite move
with respect to each history move's token features and each rank of my hand. Positive
= pushes it up. History attributions say which past moves the net leans on (e.g. an
opponent's pass that marks a weakness); hand attributions which of my cards carry the
value. Text output, meant to be read by people or handed to an LLM for a narrative.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from nn.interp.collect import load_model
from nn.interp.concepts import RANKS, move_text
from nn.interp.sae import position_text
from nn.model_az import load_compose_matrix
from nn.dataset_seq import encode_exact_t, encode_thermo_t

STEPS = 32


def forward_from_feats(model, C, tokfeat, hand48, opp48, osz, usz, legal_mask):
    """tokfeat [1, T, 48] card features per history move (differentiable)."""
    x = model.tok_proj(tokfeat)
    B, T, _ = x.shape
    x = (
        torch.cat([model.bos.view(1, 1, -1).expand(B, 1, -1), x], 1)
        + model.pos_emb[: T + 1]
    )
    S = T + 1
    causal = torch.triu(torch.full((S, S), model.neg_mask, device=x.device), diagonal=1)
    for blk in model.blocks:
        q, k, v = blk.qkv_proj(x)
        x = blk.post(x, F.scaled_dot_product_attention(q, k, v, attn_mask=causal))
    h = model.ln_f(x)[:, -1]
    one = torch.ones(B, device=x.device)
    z = model._readout_x(h, hand48, opp48, osz, usz, one, 0 * one, 0 * one)
    v = model.value_head(z)
    logits = model.policy_head(z) @ C.t()
    logits = logits.masked_fill(~legal_mask, -1e9)
    return v, logits.log_softmax(-1)


def explain_row(model, C, d, i, dev) -> str:
    hist = int(d["hist"][i])
    tok = torch.as_tensor(d["tokens"][i][:hist].astype(np.int64), device=dev).view(
        1, -1
    )
    feats = F.embedding(tok, model.token_feats)  # [1, T, 48]
    hand = torch.as_tensor(d["hand"][i].astype(np.int64), device=dev).view(1, 13)
    hand48 = encode_exact_t(hand)
    opp48 = encode_thermo_t(
        torch.as_tensor(d["oppmax"][i].astype(np.int64), device=dev).view(1, 13)
    )
    osz = torch.tensor([d["osz"][i] / 16.0], device=dev, dtype=torch.float32)
    usz = torch.tensor([d["usz"][i] / 16.0], device=dev, dtype=torch.float32)
    top = int(d["ptop"][i])
    # legal mask: approximate with "playable from my hand" moves the net put weight on — use
    # the move table: every move whose cards fit my hand (+ pass); beats-the-trick is not
    # needed for attribution of the favourite move's log-prob relative to that set.
    from nn.interp.concepts import CARDS

    fits = torch.as_tensor((CARDS <= d["hand"][i][None, :]).all(1), device=dev).view(
        1, -1
    )
    fits[0, 0] = True
    out = []
    for target in ("value", "move"):
        gt = torch.zeros_like(feats)
        gh = torch.zeros_like(hand48)
        for s in range(1, STEPS + 1):
            a = s / STEPS
            f = (feats * a).requires_grad_(True)
            hh = (hand48 * a).requires_grad_(True)
            v, lp = forward_from_feats(model, C, f, hh, opp48, osz, usz, fits)
            y = v.sum() if target == "value" else lp[0, top]
            gf, ghh = torch.autograd.grad(y, (f, hh))
            gt += gf
            gh += ghh
        at = (gt / STEPS * feats).sum(-1)[0].detach().cpu().numpy()  # per history move
        ah = (gh / STEPS * hand48)[0].detach().cpu().numpy()  # per hand bit
        # per rank
        from nn.dataset import RANK_MAX_COUNTS

        off = np.r_[0, np.cumsum(RANK_MAX_COUNTS)[:-1]]
        ar = np.array(
            [ah[off[r] : off[r] + RANK_MAX_COUNTS[r]].sum() for r in range(13)]
        )
        side = int(d["side"][i])
        lab = "win chance" if target == "value" else f"choosing {move_text(top)}"
        out.append(f"\nattribution for {lab}:")
        order = np.argsort(-np.abs(at))[:5]
        for j in order:
            if abs(at[j]) < 1e-3:
                continue
            who = "me" if ((hist - j) % 2) == (1 - side) else "opp"
            out.append(
                f"  history #{j + 1} {who}: {move_text(int(tok[0, j]))}: {at[j]:+.3f}"
            )
        hr = [r for r in np.argsort(-np.abs(ar)) if d["hand"][i][r] > 0][:5]
        out.append(
            "  my cards: "
            + ", ".join(f"{RANKS[r]}x{int(d['hand'][i][r])} {ar[r]:+.3f}" for r in hr)
        )
    return position_text(d, i) + "\n" + "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--model", default="models/climb2_seq_gen20.pt")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--index", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg.model, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    C = load_compose_matrix().to(dev)
    d = dict(np.load(cfg.npz))
    if cfg.index >= 0:
        ids = [cfg.index]
    else:
        rng = np.random.default_rng(cfg.seed)
        cand = np.where((d["side"] == 1) & (d["hist"] >= 4) & (d["nlegal"] > 2))[0]
        ids = rng.choice(cand, cfg.rows, replace=False)
    for i in ids:
        print(f"\n===== row {i} =====")
        print(explain_row(model, C, d, int(i), dev))


if __name__ == "__main__":
    main()
