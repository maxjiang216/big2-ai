"""TopK sparse autoencoder on the trunk z, and per-feature dossiers for auto-interp.

    .venv/bin/python -m nn.interp.sae train runs/interp/gen20_on23.npz [--width 1024 --k 16]
    .venv/bin/python -m nn.interp.sae dossiers runs/interp/gen20_on23.npz --n 12
    .venv/bin/python -m nn.interp.sae score runs/interp/gen20_on23.npz runs/interp/predicates.py

train:    fits the SAE on rows with gidx % 5 != 0 (the split the probes use), saves sae.pt,
          reports explained variance and value/policy fidelity of the reconstruction.
dossiers: picks features (frequency 0.3-15%, poorly explained by the hand-written concepts,
          plus two well-explained controls), writes one text dossier per feature:
          top-activating positions and quiet ones, as text. Hidden info is left out.
          Also writes positions.json-style accessors so predicates can be scored.
score:    runs predicates.py (def feature_<id>(pos) -> float) on held-out rows
          (gidx % 5 == 0) and reports Pearson correlation with each feature's activation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os

import numpy as np
import torch
import torch.nn as nn

from nn.interp.concepts import RANKS, build_concepts, hand_text, move_text

OUT = "runs/interp"


class TopKSAE(nn.Module):
    def __init__(self, d: int, width: int, k: int):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d, width)
        self.dec = nn.Linear(width, d, bias=False)
        self.b = nn.Parameter(torch.zeros(d))
        with torch.no_grad():
            self.dec.weight.copy_(self.enc.weight.t())
            self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True)

    def code(self, x):
        a = torch.relu(self.enc(x - self.b))
        v, i = a.topk(self.k, dim=-1)
        return torch.zeros_like(a).scatter_(-1, i, v)

    def forward(self, x):
        c = self.code(x)
        return self.dec(c) + self.b, c


def load(npz):
    return dict(np.load(npz))


def train(cfg):
    d = load(cfg.npz)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = torch.from_numpy(d["z"].astype(np.float32))
    tr = torch.from_numpy(d["gidx"] % 5 != 0)
    mu, sd = z[tr].mean(0), z[tr].std(0).mean()  # one global scale keeps geometry
    zn = ((z - mu) / sd).to(dev)
    sae = TopKSAE(z.shape[1], cfg.width, cfg.k).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    Xtr = zn[tr.to(dev)]
    n = Xtr.shape[0]
    steps = cfg.epochs * n // 4096
    last_fire = torch.zeros(cfg.width, device=dev)
    for s in range(steps):
        x = Xtr[torch.randint(0, n, (4096,), device=dev)]
        xh, c = sae(x)
        loss = ((xh - x) ** 2).mean()
        # aux-k style revival: dead features try to explain the residual
        dead = last_fire > 2000
        if dead.any():
            a = torch.relu(sae.enc(x - sae.b))[:, dead]
            v, i = a.topk(min(32, int(dead.sum())), dim=-1)
            cd = torch.zeros_like(a).scatter_(-1, i, v)
            rec = cd @ sae.dec.weight[:, dead].t()
            loss = loss + 0.03 * ((rec - (x - xh).detach()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.dec.weight /= sae.dec.weight.norm(dim=0, keepdim=True)
            fired = (c > 0).any(0)
            last_fire = torch.where(fired, torch.zeros_like(last_fire), last_fire + 1)
        if s % 2000 == 0:
            print(f"step {s}/{steps} mse {loss.item():.4f} dead {int(dead.sum())}")
    sae.eval()
    with torch.no_grad():
        te = ~tr.to(dev)
        xh, c = sae(zn[te])
        ev = 1 - ((xh - zn[te]) ** 2).sum() / ((zn[te] - zn[te].mean(0)) ** 2).sum()
        freq = (c > 0).float().mean(0)
    print(
        f"held-out explained variance {ev.item():.3f}; dead (never fires on test) "
        f"{int((freq == 0).sum())}/{cfg.width}; median freq {freq.median().item():.4f}"
    )
    torch.save(
        {
            "sd": sae.state_dict(),
            "mu": mu,
            "sd_scale": sd,
            "width": cfg.width,
            "k": cfg.k,
        },
        f"{OUT}/sae.pt",
    )
    # Fidelity: value head on reconstructed z
    from nn.interp.collect import load_model

    model = load_model(cfg.model, dev)
    with torch.no_grad():
        zr = xh * sd.to(dev) + mu.to(dev)
        v0 = model.value_head(z[~tr].to(dev))
        v1 = model.value_head(zr)
        t = torch.from_numpy(d["value_t"])[~tr].to(dev)
        side = torch.from_numpy(d["side"])[~tr].to(dev) == 1
        bce = lambda v: torch.nn.functional.binary_cross_entropy(
            v[side].clamp(1e-6, 1 - 1e-6), t[side]
        ).item()
        print(
            f"value BCE (player rows): original z {bce(v0):.4f}, SAE reconstruction {bce(v1):.4f}, "
            f"mean |dv| {(v1 - v0).abs().mean().item():.4f}"
        )


def codes(d, dev="cpu"):
    ck = torch.load(f"{OUT}/sae.pt")
    sae = TopKSAE(d["z"].shape[1], ck["width"], ck["k"])
    sae.load_state_dict(ck["sd"])
    z = torch.from_numpy(d["z"].astype(np.float32))
    out = []
    with torch.no_grad():
        for s in range(0, len(z), 65536):
            out.append(
                sae.code((z[s : s + 65536] - ck["mu"]) / ck["sd_scale"])
                .numpy()
                .astype(np.float16)
            )
    return np.concatenate(out), sae


def position_text(d, i) -> str:
    """A decision as the net sees it, without the opponent's real hand."""
    hist, side = int(d["hist"][i]), int(d["side"][i])
    tok = d["tokens"][i][:hist].astype(int)
    lines = []
    seq = []
    for j, m in enumerate(tok):
        who = "me " if ((hist - j) % 2) == (1 - side) else "opp"
        seq.append(f"{who}: {move_text(m)}")
    to_move = "me" if side == 1 else "opp"
    lines.append(
        f"to move: {to_move} | my cards ({int(d['usz'][i])}): {hand_text(d['hand'][i])}"
    )
    lines.append(
        f"opp holds {int(d['osz'][i])} cards; unseen cards (opp's are among these): "
        f"{hand_text(d['oppmax'][i])}"
    )
    lines.append("history: " + (" | ".join(seq) if seq else "(start of hand)"))
    lead = hist == 0 or tok[-1] == 0
    lines.append(
        f"trick: {'open (to-mover leads)' if lead else 'must beat ' + move_text(tok[-1])}"
    )
    # The value head only trains on owner-to-move rows: elsewhere its output is meaningless.
    if side == 1:
        lines.append(
            f"net: my win chance {d['v'][i]:.2f}, net's favourite move "
            f"{move_text(int(d['ptop'][i]))} ({d['ptop_p'][i]:.0%})"
        )
    return "\n".join(lines)


def pos_dict(d, i) -> dict:
    """Structured position for predicates (no hidden info)."""
    hist, side = int(d["hist"][i]), int(d["side"][i])
    tok = [int(m) for m in d["tokens"][i][:hist]]
    return {
        "me_to_move": side == 1,
        "hand": [
            int(x) for x in d["hand"][i]
        ],  # counts by rank, index 0 = '3' .. 12 = '2'
        "unseen": [int(x) for x in d["oppmax"][i]],
        "my_size": int(d["usz"][i]),
        "opp_size": int(d["osz"][i]),
        "history": [
            {"by_me": ((hist - j) % 2) == (1 - side), "move": m}
            for j, m in enumerate(tok)
        ],
        "net_win_chance": float(d["v"][i]),
    }


def dossiers(cfg):
    d = load(cfg.npz)
    c, _ = codes(d)
    tr = d["gidx"] % 5 != 0
    freq = (c[tr] > 0).mean(0)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(np.where(tr)[0], 30000, replace=False))
    C = build_concepts(d, sub)
    names = list(C)
    Cm = np.stack([C[k] for k in names], 1)
    Cm = (Cm - Cm.mean(0)) / (Cm.std(0) + 1e-9)
    a = c[sub].astype(np.float32)
    an = (a - a.mean(0)) / (a.std(0) + 1e-9)
    corr = np.abs(an.T @ Cm) / len(sub)  # [width, n_concepts]
    best = corr.max(1)
    bestn = [names[j] for j in corr.argmax(1)]
    ok = (freq > 0.003) & (freq < 0.15)
    cand = np.where(ok)[0]
    low = cand[np.argsort(best[cand])][: cfg.n - 2]
    high = cand[np.argsort(-best[cand])][:2]
    pick = list(low) + list(high)
    os.makedirs(f"{OUT}/dossiers", exist_ok=True)
    meta = {}
    for f in pick:
        act = c[:, f].astype(np.float32)
        idx_tr = np.where(tr & (act > 0))[0]
        top = idx_tr[np.argsort(-act[idx_tr])][:12]
        # also a spread sample of weaker activations (not just the extremes)
        mid = rng.choice(idx_tr, min(6, len(idx_tr)), replace=False)
        quiet = rng.choice(np.where(tr & (act == 0))[0], 8, replace=False)
        txt = [f"# Feature {f}\nfires on {freq[f]:.1%} of positions.\n"]
        for lab, ids in (
            ("STRONGEST activations", top),
            ("TYPICAL activations", mid),
            ("NOT active (activation 0)", quiet),
        ):
            txt.append(f"\n## {lab}\n")
            for i in ids:
                txt.append(f"\n[activation {act[i]:.2f}]\n{position_text(d, i)}\n")
        with open(f"{OUT}/dossiers/feature_{f}.txt", "w") as fh:
            fh.write("".join(txt))
        meta[int(f)] = {
            "freq": float(freq[f]),
            "best_concept": bestn[f],
            "best_corr": float(best[f]),
        }
        print(
            f"feature {f}: freq {freq[f]:.3f}, best concept {bestn[f]} |r|={best[f]:.2f}"
        )
    json.dump(meta, open(f"{OUT}/dossiers/meta.json", "w"), indent=1)


def score(cfg):
    d = load(cfg.npz)
    c, _ = codes(d)
    spec = importlib.util.spec_from_file_location("preds", cfg.preds)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    te = np.where(d["gidx"] % 5 == 0)[0]
    rng = np.random.default_rng(1)
    te = rng.choice(te, 8000, replace=False)
    P = [pos_dict(d, i) for i in te]
    meta = json.load(open(f"{OUT}/dossiers/meta.json"))
    res = {}
    for name in dir(mod):
        if not name.startswith("feature_"):
            continue
        f = int(name.split("_")[1])
        fn = getattr(mod, name)
        p = np.array([float(fn(x)) for x in P])
        a = c[te, f].astype(np.float32)
        r = float(np.corrcoef(p, a)[0, 1]) if p.std() > 0 else 0.0
        fire = a > 0
        res[f] = {
            "corr": r,
            "pred_rate": float((p > 0).mean()),
            "fire_rate": float(fire.mean()),
            "precision": float(fire[p > 0].mean()) if (p > 0).any() else 0.0,
            "recall": float((p > 0)[fire].mean()) if fire.any() else 0.0,
            **meta.get(str(f), {}),
        }
        print(
            f"feature {f}: predicate r={r:.3f} precision {res[f]['precision']:.2f} "
            f"recall {res[f]['recall']:.2f} | best hand-written concept "
            f"{meta.get(str(f), {}).get('best_concept')} |r|={meta.get(str(f), {}).get('best_corr', 0):.2f}"
        )
    json.dump(res, open(f"{OUT}/autointerp_scores.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "dossiers", "score"])
    ap.add_argument("npz")
    ap.add_argument("preds", nargs="?")
    ap.add_argument("--model", default="models/climb2_seq_gen20.pt")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n", type=int, default=12)
    cfg = ap.parse_args()
    {"train": train, "dossiers": dossiers, "score": score}[cfg.cmd](cfg)


if __name__ == "__main__":
    main()
