"""Hand-written game concepts per collected row (rules facts, history facts, hidden facts).

    from nn.interp.concepts import build_concepts
    C = build_concepts(d, idx)   # dict name -> float array over rows idx

All from the OWNER's point of view (the player whose hand the net sees). "opp_*" facts
that use opp_true are hidden from the net: probing them asks how well the net infers them.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

MOVES = json.load(open("web/az_moves.json"))["moves"]
CARDS = np.array([m["cards"] for m in MOVES], dtype=np.int64)  # [468, 13]
RANK = np.array([m["rank"] for m in MOVES])  # face 3..15
COMBO = np.array(
    [m["combo"] for m in MOVES]
)  # 0 pass, 1 single, 2 pair, 3 triple, 4 fh, 5 bomb, else straights
TOTAL = np.array([m["total"] for m in MOVES])
NONPASS = np.arange(1, len(MOVES))
BY_LOW = [
    NONPASS[(CARDS[NONPASS, r] > 0) & (CARDS[NONPASS, :r].sum(1) == 0)]
    for r in range(13)
]
RANKS = "3 4 5 6 7 8 9 10 J Q K A 2".split()


@lru_cache(maxsize=None)
def plays(hand: tuple) -> int:
    """Fewest legal plays that empty the hand."""
    h = np.array(hand)
    if not h.any():
        return 0
    low = int(np.argmax(h > 0))
    best = 99
    for m in BY_LOW[low]:
        if (CARDS[m] <= h).all():
            best = min(best, 1 + plays(tuple(h - CARDS[m])))
    return best


def shape_name(m: int) -> str:
    c = int(COMBO[m])
    return {
        0: "pass",
        1: "single",
        2: "pair",
        3: "triple",
        4: "full house",
        5: "bomb",
    }.get(c, "straight")


def move_text(m: int) -> str:
    if m == 0:
        return "pass"
    cards = " ".join(
        RANKS[r] * 1 if False else " ".join([RANKS[r]] * int(CARDS[m, r]))
        for r in range(13)
        if CARDS[m, r]
    )
    return f"{shape_name(m)} [{cards}]"


def hand_text(counts) -> str:
    return (
        " ".join(" ".join([RANKS[r]] * int(counts[r])) for r in range(13) if counts[r])
        or "-"
    )


def history_facts(tokens: np.ndarray, hist: int, side: int) -> dict:
    """Facts readable from the move list alone. Owner moved move j iff (hist - j) % 2 == 1 - side."""
    mv = tokens[:hist].astype(np.int64)
    own = ((hist - np.arange(hist)) % 2) == (1 - side)
    last = int(mv[-1]) if hist else 0
    # Current trick: moves since the last pass (a pass ends the trick in 2-player play).
    lead = hist == 0 or last == 0
    f = {}
    f["lead"] = float(lead)
    f["trick_rank"] = float(RANK[last] - 3) if not lead else -1.0
    f["trick_single"] = float(not lead and COMBO[last] == 1)
    f["trick_pair"] = float(not lead and COMBO[last] == 2)
    f["trick_5card"] = float(not lead and TOTAL[last] == 5)
    # Trick length: non-pass moves since the last pass.
    k = 0
    for j in range(hist - 1, -1, -1):
        if mv[j] == 0:
            break
        k += 1
    f["trick_len"] = float(k)
    opp_moves = mv[~own]
    own_moves = mv[own]
    f["opp_passes"] = float((opp_moves == 0).sum())
    f["own_passes"] = float((own_moves == 0).sum())
    # Opponent passed facing a single: highest single rank it declined (evidence it lacks higher).
    declined = []
    for j in range(1, hist):
        if not own[j] and mv[j] == 0 and mv[j - 1] != 0 and COMBO[mv[j - 1]] == 1:
            declined.append(RANK[mv[j - 1]] - 3)
    f["opp_declined_single_max"] = float(max(declined)) if declined else -1.0
    f["opp_declined_single_n"] = float(len(declined))
    # Opponent's last lead shape (what it chose to lead with).
    lead_ranks = [
        RANK[mv[j]] - 3
        for j in range(hist)
        if not own[j] and mv[j] != 0 and (j == 0 or mv[j - 1] == 0)
    ]
    f["opp_leads"] = float(len(lead_ranks))
    f["opp_last_lead_rank"] = float(lead_ranks[-1]) if lead_ranks else -1.0
    f["hist"] = float(hist)
    return f


def build_concepts(d, idx: np.ndarray, with_plays: bool = True) -> dict:
    hand = d["hand"][idx].astype(np.int64)
    om = d["oppmax"][idx].astype(np.int64)
    ot = d["opp_true"][idx].astype(np.int64)
    side = d["side"][idx]
    hist = d["hist"][idx]
    tok = d["tokens"][idx]
    C: dict[str, np.ndarray] = {}
    C["side"] = side.astype(float)
    C["usz"] = d["usz"][idx].astype(float)
    C["osz"] = d["osz"][idx].astype(float)
    # Rules facts on our hand
    C["our_2s"] = hand[:, 12].astype(float)
    C["our_bomb"] = (hand == 4).any(1).astype(float)
    C["our_pairs"] = (hand >= 2).sum(1).astype(float)
    C["our_max_rank"] = np.where(
        hand.any(1), 12 - np.argmax(hand[:, ::-1] > 0, 1), -1
    ).astype(float)
    # Unknown-card facts (from oppmax: what the opponent could hold) — public counting
    C["unk_2s"] = om[:, 12].astype(float)
    C["unk_max_rank"] = np.where(
        om.any(1), 12 - np.argmax(om[:, ::-1] > 0, 1), -1
    ).astype(float)
    C["we_boss_single"] = (C["our_max_rank"] > C["unk_max_rank"]).astype(float)
    # Hidden facts (opponent's real hand)
    C["opp_2s"] = ot[:, 12].astype(float)
    C["opp_has_2"] = (ot[:, 12] > 0).astype(float)
    C["opp_has_A_or_2"] = ((ot[:, 11] + ot[:, 12]) > 0).astype(float)
    C["opp_bomb"] = (ot == 4).any(1).astype(float)
    C["opp_pairs"] = (ot >= 2).sum(1).astype(float)
    C["opp_max_rank"] = np.where(
        ot.any(1), 12 - np.argmax(ot[:, ::-1] > 0, 1), -1
    ).astype(float)
    C["opp_beats_our_max"] = (C["opp_max_rank"] > C["our_max_rank"]).astype(float)
    C["opp_low_cards"] = ot[:, :5].sum(1).astype(float)  # 3..7
    # History facts
    H = [history_facts(tok[i], int(hist[i]), int(side[i])) for i in range(len(idx))]
    for k in H[0]:
        C[k] = np.array([h[k] for h in H])
    if with_plays:
        C["our_plays"] = np.array([plays(tuple(h)) for h in hand], float)
        C["opp_plays"] = np.array([plays(tuple(h)) for h in ot], float)
        C["plays_diff"] = C["opp_plays"] - C["our_plays"]
    # Outcome
    C["value_t"] = d["value_t"][idx].astype(float)
    C["margin_t"] = d["margin"][idx].astype(float)
    return C
