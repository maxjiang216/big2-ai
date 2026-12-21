"""Dump activations and facts for interpretability work.

    .venv/bin/python -m nn.interp.collect --model models/climb2_seq_gen20.pt \\
        --data data/climb2_seq_gen23 --frac 0.5 --out runs/interp/gen20_on23.npz

Use games the net never trained on (a later generation's self-play). One row per
decision, both sides of the readout:
  side       1 = owner to move (player row), 0 = owner waiting (opp row)
  hist       readout index into the move sequence (moves played so far)
  tokens     [64] the game's move ids (padded with 0), so history concepts can be rebuilt
  hand, oppmax, opp_true   [13] card counts: our hand, cards the opponent could hold,
                           the opponent's real hand
  osz, usz   hand sizes; value_t = game result for the owner; margin = signed loser cards
  h          [128] transformer readout hidden (history only)
  z          [256] shared trunk (after the two res blocks), what every head reads
  v, m       value and margin head outputs; oh [48] opp-hand head (sigmoid)
  ptop       player rows: the policy head's top move id (concrete), else -1
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from nn.dataset_seq import make_seq_split
from nn.model_az_seq import Big2NetSeqAZ, load_token_feats
from nn.train_az_seq import _gather_h


def load_model(path: str, dev) -> Big2NetSeqAZ:
    scripted = torch.jit.load(path, map_location="cpu")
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
    return model.to(dev).eval()


def trunk(model, h, hand, opp, osz, usz, otm, mpts, opts):
    return model._readout_x(h, hand, opp, osz, usz, otm, mpts, opts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cfg = ap.parse_args()
    dev = torch.device(cfg.device)
    model = load_model(cfg.model, dev)
    triple = (
        f"{cfg.data}_games.parquet",
        f"{cfg.data}_player.parquet",
        f"{cfg.data}_opp.parquet",
    )
    _, loader = make_seq_split([triple], 128, dev, val_frac=cfg.frac, seed=cfg.seed)

    from nn.model_az import load_compose_matrix
    from nn.train_az_seq import masked_log_softmax

    C = load_compose_matrix().to(dev)
    keys = [
        "side",
        "hist",
        "tokens",
        "hand",
        "oppmax",
        "opp_true",
        "osz",
        "usz",
        "value_t",
        "margin",
        "h",
        "z",
        "v",
        "m",
        "oh",
        "ptop",
        "ptop_p",
        "nlegal",
        "gidx",
    ]
    out = {k: [] for k in keys}
    goff = 0
    with torch.no_grad():
        for batch in loader:
            H = model.forward_full(batch["tokens"])
            tok = torch.zeros(batch["tokens"].shape[0], 64, dtype=torch.int16)
            tok[:, : batch["tokens"].shape[1]] = batch["tokens"].cpu().short()
            for pre, otm in (("p", 1.0), ("o", 0.0)):
                local = batch[f"{pre}_local"]
                n = local.shape[0]
                if n == 0:
                    continue
                h = _gather_h(H, local, batch[f"{pre}_hist"])
                args = (
                    batch[f"{pre}_hand"],
                    batch[f"{pre}_opp"],
                    batch[f"{pre}_osz"],
                    batch[f"{pre}_usz"],
                    torch.full((n,), otm, device=dev),
                    batch[f"{pre}_mpts"],
                    batch[f"{pre}_opts"],
                )
                z = trunk(model, h, *args)
                v = model.value_head(z)
                m = torch.tanh(model.margin_head(z)).squeeze(-1)
                oh = torch.sigmoid(model.opp_hand_head(z))
                if pre == "p":
                    lp = masked_log_softmax(
                        model.policy_head(z) @ C.t(), batch["p_mask"]
                    )
                    pv, pi = lp.exp().max(1)
                    nl = batch["p_mask"].sum(1)
                else:
                    pi = torch.full((n,), -1, device=dev)
                    pv = torch.zeros(n, device=dev)
                    nl = batch["o_mask"].sum(1)
                lc = local.cpu()
                out["side"].append(np.full(n, int(otm), np.int8))
                out["hist"].append(batch[f"{pre}_hist"].cpu().numpy().astype(np.int16))
                out["tokens"].append(tok[lc].numpy())
                out["gidx"].append((lc + goff).numpy().astype(np.int32))
                out["hand"].append(
                    batch[f"{pre}_hand_cnt"].cpu().numpy().astype(np.int8)
                    if f"{pre}_hand_cnt" in batch
                    else _exact_to_counts(batch[f"{pre}_hand"])
                )
                out["oppmax"].append(
                    batch[f"{pre}_oppmax_cnt"].cpu().numpy().astype(np.int8)
                )
                out["opp_true"].append(
                    batch[f"{pre}_opp_hand_cnt"].cpu().numpy().astype(np.int8)
                )
                out["osz"].append(
                    np.rint(batch[f"{pre}_osz"].cpu().numpy() * 16).astype(np.int8)
                )
                out["usz"].append(
                    np.rint(batch[f"{pre}_usz"].cpu().numpy() * 16).astype(np.int8)
                )
                out["value_t"].append(
                    batch[f"{pre}_value"].cpu().numpy().astype(np.float32)
                )
                out["margin"].append(
                    batch[f"{pre}_margin_raw"].cpu().numpy().astype(np.int8)
                )
                out["h"].append(h.cpu().numpy().astype(np.float16))
                out["z"].append(z.cpu().numpy().astype(np.float16))
                out["v"].append(v.cpu().numpy().astype(np.float32))
                out["m"].append(m.cpu().numpy().astype(np.float32))
                out["oh"].append(oh.cpu().numpy().astype(np.float16))
                out["ptop"].append(pi.cpu().numpy().astype(np.int16))
                out["ptop_p"].append(pv.cpu().numpy().astype(np.float32))
                out["nlegal"].append(nl.cpu().numpy().astype(np.int16))
            goff += batch["tokens"].shape[0]
    res = {k: np.concatenate(v) for k, v in out.items()}
    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
    np.savez_compressed(cfg.out, **res)
    print(
        f"{len(res['side']):,} rows ({res['side'].sum():,} to move) from {goff:,} games -> {cfg.out}"
    )


def _exact_to_counts(e: torch.Tensor) -> np.ndarray:
    """[N, 48] exact one-hot -> [N, 13] counts."""
    from nn.dataset import RANK_MAX_COUNTS

    e = e.cpu().numpy()
    out = np.zeros((e.shape[0], 13), np.int8)
    o = 0
    for r, mx in enumerate(RANK_MAX_COUNTS):
        out[:, r] = (e[:, o : o + mx] * np.arange(1, mx + 1)).sum(1)
        o += mx
    return out


if __name__ == "__main__":
    main()
