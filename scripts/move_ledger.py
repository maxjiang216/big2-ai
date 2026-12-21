"""Expected against actual count of every opponent move.

    uv run python -m scripts.move_ledger data/TAG models/az_seq.pt

TAG may contain {} where the role goes, e.g. data/az_{}_gen6.

Adds up the probability the net gave each move over all opponent turns, and compares
it with how often the move was played. An honest net matches for every move, whatever
the mix of positions. Errors that cancel inside a total are caught by splitting turns
by something known before the move: here, passes by the single being answered. The turns must be ALL turns the observer had to guess: scoring
only the training rows hides whatever the recorder left out.
"""

import json
import sys

import numpy as np
import pandas as pd
import torch

from nn.dataset_seq import SINGLE_GAME_PTS, SeqData, encode_exact_t, encode_thermo_t
from nn.model_az import OPP_HEAD_DIM

RANKS = "3 4 5 6 7 8 9 10 J Q K A 2".split()
KINDS = ["pass", "single", "pair", "triple", "full house", "bomb"]


@torch.no_grad()
def predict(data: SeqData, net) -> tuple[np.ndarray, np.ndarray]:
    """[turns, slots] probabilities over the observer's possible moves, and targets.

    The history is read once per game and shared by all its turns (the net only looks
    back, so a turn sees the same thing as when its history is read alone)."""
    d, t = data.o, torch.as_tensor
    out = np.empty((len(d["grow"]), OPP_HEAD_DIM), dtype=np.float32)
    # Rows are sorted by game: csr[g]:csr[g + 1] are the turns of game g.
    for g in range(0, data.G, 256):
        end = min(g + 256, data.G)
        lo, hi = d["csr"][g], d["csr"][end]
        if lo == hi:
            continue
        idx = np.arange(lo, hi)
        hist = t(d["hist"][idx])
        hidden = net.forward_full(data.tokens[g:end, : max(1, int(hist.max()))].long())
        zero = torch.zeros(len(idx))
        single = zero + SINGLE_GAME_PTS / 50
        beh = net.readout(
            hidden[t(d["grow"][idx] - g), hist],
            encode_exact_t(t(d["hand"][idx])),
            encode_thermo_t(t(d["oppmax"][idx])),
            t(d["osz"][idx]).float() / 16,
            t(d["usz"][idx]).float() / 16,
            zero,
            single,
            single,
        )[2]
        off = d["legal_off"][lo : hi + 1]
        row = np.repeat(np.arange(len(idx)), np.diff(off))
        mask = torch.zeros_like(beh, dtype=torch.bool)
        mask[t(row), t(d["legal_flat"][off[0] : off[-1]])] = True
        out[lo:hi] = beh.masked_fill(~mask, -torch.inf).softmax(-1).numpy()
    return out, d["target"]


def ledger(p: np.ndarray, played: np.ndarray) -> pd.DataFrame:
    """One row per column of p. z: gap in standard errors (predictions are made in
    sequence, so the variances of an honest net add up)."""
    exp, real = p.sum(0), played.sum(0)
    sd = np.sqrt((p * (1 - p)).sum(0))
    return pd.DataFrame(
        {"expected": exp, "actual": real, "z": (real - exp) / np.maximum(sd, 1e-9)}
    )


def main() -> None:
    tag, model = sys.argv[1:3]
    name = tag if "{}" in tag else tag + "_{}"
    data = SeqData(
        [tuple(name.format(x) + ".parquet" for x in ("games", "player", "opp"))]
    )
    p, target = predict(data, torch.jit.load(model, map_location="cpu").eval())
    played = np.zeros_like(p)
    played[np.arange(len(target)), target] = 1

    slot = {}
    for m in json.load(open("web/az_moves.json"))["moves"]:
        kind = (
            KINDS[m["combo"]]
            if m["combo"] < 6
            else ("straight" if m["combo"] <= 14 else "sisters+")
        )
        top = RANKS[m["rank"] - 3] if m["rank"] >= 3 else "2"
        name = kind if kind == "pass" else f"{kind} {top}"
        slot.setdefault(m["oppHead"], (kind, name))
    kinds = list(dict.fromkeys(k for k, _ in slot.values()))
    names = list(dict.fromkeys(n for _, n in slot.values()))

    def grouped(labels, which):
        g = np.zeros((p.shape[1], len(labels)))
        for s, v in slot.items():
            g[s, labels.index(v[which])] = 1
        t = ledger(p @ g, played @ g)
        t.index = labels
        return t

    print(f"{len(target)} opponent turns in {data.G} games")
    print("\nby kind of move")
    print(grouped(kinds, 0).round(1).to_string())
    prev = data.tokens.numpy()[data.o["grow"], np.maximum(data.o["hist"] - 1, 0)]
    prev = np.where(data.o["hist"] > 0, prev, 0)
    pass_slot = next(s for s, v in slot.items() if v[0] == "pass")
    print("\npasses, by the single being answered")
    rows = [
        ledger(p[prev == m, pass_slot, None], played[prev == m, pass_slot, None])
        for m in range(1, 14)
    ]
    print(pd.concat(rows).set_axis(RANKS).round(1).to_string())

    by_move = grouped(names, 1)
    worst = by_move.reindex(by_move["z"].abs().sort_values(ascending=False).index)
    print(
        f"\n15 largest gaps of {len(names)} moves (chance alone: |z| above 3.5 is rare)"
    )
    print(worst.head(15).round(1).to_string())


if __name__ == "__main__":
    main()
