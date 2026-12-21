"""Calibration of the opp_hand aux head (P(opponent holds >= k of each rank)).

    .venv/bin/python -m nn.check_opp_hand --model models/climb2_seq_gen20.pt \\
        --data data/climb2_seq_gen23 [--frac 0.25]

Use self-play the model never trained on (a later generation's games). Reports,
over every (row, rank, k) bit: mean predicted vs actual (bias), a reliability
table, bias by k and by opponent hand size, and log-loss against the exact
counting baseline: the opponent's cards drawn uniformly from the cards it could
hold (hypergeometric), which ignores the history.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from nn.dataset_seq import RANK_MAX_COUNTS, make_seq_split
from nn.model_az_seq import Big2NetSeqAZ, load_token_feats
from nn.train_az_seq import _gather_h

RMAX = np.asarray(RANK_MAX_COUNTS)
RANK_OF_BIT = np.repeat(np.arange(13), RMAX)
K_OF_BIT = np.concatenate([np.arange(1, m + 1) for m in RMAX])


def hyper_tail(cap: np.ndarray, pool: np.ndarray, n: np.ndarray) -> np.ndarray:
    """[N, 48] P(>= k of rank r among n cards drawn from `pool` cards, cap[r] of them rank r)."""
    out = np.zeros((cap.shape[0], 48))
    for i in range(cap.shape[0]):
        N, d = int(pool[i]), int(n[i])
        for b in range(48):
            r, k = RANK_OF_BIT[b], K_OF_BIT[b]
            K = int(cap[i, r])
            if k > K or k > d:
                continue
            tot = math.comb(N, d)
            p = sum(
                math.comb(K, j) * math.comb(N - K, d - j)
                for j in range(k, min(K, d) + 1)
            )
            out[i, b] = p / tot
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--data", required=True, help="prefix: PREFIX_games/_player/_opp.parquet"
    )
    ap.add_argument("--frac", type=float, default=0.25, help="share of games to use")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cfg = ap.parse_args()
    dev = torch.device(cfg.device)

    scripted = torch.jit.load(cfg.model, map_location="cpu")
    n_layers, n_heads, _hd, d_model, seq_cap = scripted.config()
    sd = scripted.state_dict()
    model = Big2NetSeqAZ(
        load_token_feats(),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=sd["blocks.0.ff1.weight"].shape[0],
        seq_cap=seq_cap,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    model.to(dev).eval()

    triple = (
        f"{cfg.data}_games.parquet",
        f"{cfg.data}_player.parquet",
        f"{cfg.data}_opp.parquet",
    )
    _, loader = make_seq_split([triple], 256, dev, val_frac=cfg.frac, seed=1)

    preds, tgts, caps, sizes, side = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            H = model.forward_full(batch["tokens"])
            for pre, otm in (("p", 1.0), ("o", 0.0)):
                h = _gather_h(H, batch[f"{pre}_local"], batch[f"{pre}_hist"])
                n = h.shape[0]
                if n == 0:
                    continue
                *_, oh = model.readout_train(
                    h,
                    batch[f"{pre}_hand"],
                    batch[f"{pre}_opp"],
                    batch[f"{pre}_osz"],
                    batch[f"{pre}_usz"],
                    torch.full((n,), otm, device=dev),
                    batch[f"{pre}_mpts"],
                    batch[f"{pre}_opts"],
                )
                preds.append(torch.sigmoid(oh).cpu().numpy())
                tgts.append(batch[f"{pre}_opp_hand"].cpu().numpy())
                caps.append(
                    np.add.reduceat(
                        batch[f"{pre}_opp"].cpu().numpy(),
                        np.r_[0, np.cumsum(RMAX)[:-1]],
                        axis=1,
                    )
                )
                sizes.append(
                    np.rint(batch[f"{pre}_osz"].cpu().numpy() * 16).astype(int)
                )
                side.append(np.full(n, pre))
    P, T = np.concatenate(preds), np.concatenate(tgts)
    C, S, side = (
        np.concatenate(caps).round().astype(int),
        np.concatenate(sizes),
        np.concatenate(side),
    )
    print(
        f"rows: {len(P):,} (to move {np.sum(side == 'p'):,}, waiting {np.sum(side == 'o'):,})"
    )

    # Only bits that can still be true (k <= cards it could hold of that rank).
    valid = K_OF_BIT[None, :] <= C[:, RANK_OF_BIT]
    print(
        f"\nall valid bits: mean predicted {P[valid].mean():.4f}  actual {T[valid].mean():.4f}  "
        f"(bias {P[valid].mean() - T[valid].mean():+.4f})"
    )

    print("\nreliability (predicted bin: n, mean predicted, actual)")
    bins = np.clip((P[valid] * 10).astype(int), 0, 9)
    for b in range(10):
        m = bins == b
        if m.sum():
            print(
                f"  {b / 10:.1f}-{(b + 1) / 10:.1f}: {m.sum():>9,}  {P[valid][m].mean():.3f}  {T[valid][m].mean():.3f}"
            )

    print("\nby k (at least k of a rank): mean predicted / actual")
    for k in range(1, 5):
        m = valid & (K_OF_BIT[None, :] == k)
        print(
            f"  k={k}: {P[m].mean():.4f} / {T[m].mean():.4f}  (bias {P[m].mean() - T[m].mean():+.4f})"
        )

    print("\nby opponent hand size: mean predicted / actual, bias")
    for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 10), (11, 17)):
        rows = (S >= lo) & (S <= hi)
        m = valid & rows[:, None]
        if m.sum():
            print(
                f"  {lo:>2}-{hi:<2}: {P[m].mean():.4f} / {T[m].mean():.4f}  ({P[m].mean() - T[m].mean():+.4f})"
            )

    print("\nby rank (k=1 only): mean predicted / actual, bias")
    names = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"]
    for r in range(13):
        b = int(np.r_[0, np.cumsum(RMAX)[:-1]][r])
        m = valid[:, b]
        print(
            f"  {names[r]:>2}: {P[m, b].mean():.4f} / {T[m, b].mean():.4f}  ({P[m, b].mean() - T[m, b].mean():+.4f})"
        )

    # Log-loss vs the counting baseline on a subsample (the baseline is slow in Python).
    rng = np.random.default_rng(0)
    idx = rng.choice(len(P), size=min(20000, len(P)), replace=False)
    B = hyper_tail(C[idx], C[idx].sum(1), S[idx])
    v = valid[idx]
    eps = 1e-6

    def ll(p, t):
        p = np.clip(p, eps, 1 - eps)
        return -(t * np.log(p) + (1 - t) * np.log(1 - p))

    print(
        f"\nlog-loss per valid bit ({len(idx):,} rows): head {ll(P[idx], T[idx])[v].mean():.4f}  "
        f"counting baseline {ll(B, T[idx])[v].mean():.4f}"
    )
    print(f"baseline mean predicted {B[v].mean():.4f} vs actual {T[idx][v].mean():.4f}")
    for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 10), (11, 17)):
        rows = (S[idx] >= lo) & (S[idx] <= hi)
        m = v & rows[:, None]
        if m.sum():
            print(
                f"  size {lo:>2}-{hi:<2}: head {ll(P[idx], T[idx])[m].mean():.4f}  baseline {ll(B, T[idx])[m].mean():.4f}"
            )


if __name__ == "__main__":
    main()
