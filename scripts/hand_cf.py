"""Counterfactual playouts for decisions in one saved web hand.

    python3 scripts/hand_cf.py make HAND.json SPEC N pos.txt     (also writes pos.txt.meta.json)
    bin-cf/eval_az_match --positions pos.txt ... --dump dump.txt
    python3 scripts/hand_cf.py report pos.txt dump.txt

SPEC: "ply:base:alt1,alt2;ply:base:alt..." with moves written as rank strings
(0 = ten, PASS), e.g. "1:55553:PASS,55554;3:4:9,66777".

For each decision the mover's dealt hand is kept and the opponent's hidden cards
are re-dealt N times, uniformly from the cards the mover has not seen (no
inference from the opponent's play). Every alternative is played from the same
N deals as the move actually chosen, so the comparison is paired. The answer is
"which move wins more against a random hand consistent with what the mover
saw", judged by the same net playing out both sides.
"""

import json
import random
import sys

import numpy as np

MOVES = json.load(open("web/az_moves.json"))["moves"]
BY_CARDS = {tuple(m["cards"]): m["id"] for m in MOVES}
RANKS = "3 4 5 6 7 8 9 0 J Q K A 2".split()
DECK = [4] * 11 + [3, 1]  # util.h max_cards_in_deck_for_rank: three aces, one 2


def name(m: int) -> str:
    return (
        "PASS"
        if m == 0
        else "".join(RANKS[r] * c for r, c in enumerate(MOVES[m]["cards"]))
    )


def mid(s: str) -> int:
    if s == "PASS":
        return 0
    v = [0] * 13
    for ch in s:
        v[RANKS.index(ch)] += 1
    return BY_CARDS[tuple(v)]


def counts(cards) -> np.ndarray:
    v = np.zeros(13, int)
    for c in cards:
        v[c["number"] - 3] += 1
    return v


def make(hand_file: str, spec: str, n: int, out: str) -> None:
    plies = json.load(open(hand_file))["plies"]
    seat = {"cpu": 0, "player": 1}
    first = seat[plies[0]["who"]]
    dealt = {0: counts(plies[0]["cpuHand"]), 1: counts(plies[0]["playerHand"])}
    rng = random.Random(0)
    meta = []
    lines = []
    for item in spec.split(";"):
        ply, base, alts = item.split(":")
        ply = int(ply)
        hist = [p["moveId"] for p in plies[:ply]]
        mover = seat[plies[ply]["who"]]
        opp = 1 - mover
        played_opp = sum(
            (
                np.array(MOVES[p["moveId"]]["cards"])
                for p in plies[:ply]
                if seat[p["who"]] == opp
            ),
            np.zeros(13, int),
        )
        held_opp = dealt[opp].sum() - played_opp.sum()
        pool = [
            r
            for r in range(13)
            for _ in range(DECK[r] - dealt[mover][r] - played_opp[r])
        ]
        deals = []
        for _ in range(n):
            h = played_opp.copy()
            for r in rng.sample(pool, int(held_opp)):
                h[r] += 1
            deals.append(h)
        b = mid(base)
        for alt in alts.split(","):
            a = mid(alt)
            for h in deals:
                hands = {mover: dealt[mover], opp: h}
                lines.append(
                    " ".join(
                        map(str, [first, *hands[0], *hands[1], len(hist), *hist, b, a])
                    )
                )
                meta.append([ply, plies[ply]["who"], base, alt])
    json.dump(meta, open(out + ".meta.json", "w"))
    open(out, "w").write("\n".join(lines) + "\n")


def report(pos: str, dump: str) -> None:
    meta = json.load(open(pos + ".meta.json"))
    won = {int(a): int(b) for a, b, *_ in (l.split() for l in open(dump))}
    assert len(won) == 2 * len(meta)
    groups = {}
    for i, (ply, who, base, alt) in enumerate(meta):
        groups.setdefault((ply, who, base, alt), []).append(
            (won[2 * i], won[2 * i + 1])
        )
    print(
        f"{'ply':>3} {'who':6} {'played':>8} {'alt':>8} {'n':>4} {'played%':>8} {'alt%':>6} "
        f"{'alt-played':>10}  95% CI"
    )
    for (ply, who, base, alt), r in groups.items():
        r = np.array(r)
        d = r[:, 1] - r[:, 0]
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        print(
            f"{ply:>3} {who:6} {base:>8} {alt:>8} {len(d):>4} {r[:, 0].mean():>8.3f} "
            f"{r[:, 1].mean():>6.3f} {m:>+10.3f}  [{m - 1.96 * se:+.3f}, {m + 1.96 * se:+.3f}]"
        )


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        report(sys.argv[2], sys.argv[3])
