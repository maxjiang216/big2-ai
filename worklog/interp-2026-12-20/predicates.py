"""Blind auto-interp predicates for SAE features (written from dossiers only).

Each feature_<ID>(pos) returns a graded score >= 0. Index convention for
13-count vectors: 0='3', 1='4', ..., 7='10', 8='J', 9='Q', 10='K', 11='A', 12='2'.
"""
import json

import numpy as np

_MOVES = json.load(open("/home/max/projects/big2-ai-d2/web/az_moves.json"))["moves"]

PLAIN_STRAIGHT = set(range(6, 15))  # combos 6..14: plain straights of length 5..13
PAIR_RUN = set(range(15, 22))  # consecutive pairs
TRIPLE_RUN = set(range(22, 26))  # consecutive triples


# ----------------------------------------------------------------- helpers
def _mv(mid):
    return _MOVES[mid] if 0 <= mid < len(_MOVES) else _MOVES[0]


def _top_idx(mid):
    """Highest rank index (0..12) among the move's cards, -1 for pass."""
    c = _mv(mid)["cards"]
    nz = [i for i, x in enumerate(c) if x > 0]
    return max(nz) if nz else -1


def _hist(pos):
    return pos.get("history") or []


def _trick_open(pos):
    h = _hist(pos)
    return len(h) == 0 or h[-1]["move"] == 0


def _last(pos):
    h = _hist(pos)
    return h[-1] if h else None


def _last_nonpass(pos):
    for e in reversed(_hist(pos)):
        if e["move"] != 0:
            return e
    return None


def _runs(hand, lo=0, hi=12):
    """List of (start, length) of maximal runs of ranks with count>=1 in [lo, hi]."""
    out, s = [], None
    for i in range(lo, hi + 2):
        have = i <= hi and hand[i] > 0
        if have and s is None:
            s = i
        elif not have and s is not None:
            out.append((s, i - s))
            s = None
    return out


def _run_from(hand, start):
    """Length of run of present ranks beginning exactly at index start."""
    n = 0
    i = start
    while i <= 12 and hand[i] > 0:
        n += 1
        i += 1
    return n


def _low_run(hand):
    """Longest run starting at '3' or '4' (index 0 or 1)."""
    return max(_run_from(hand, 0), _run_from(hand, 1))


def _run_covering(hand, a, b):
    """Length of the maximal run that covers all indices a..b, else 0."""
    for s, L in _runs(hand):
        if s <= a and s + L - 1 >= b:
            return L
    return 0


def _n_single_moves(pos):
    return sum(1 for e in _hist(pos) if _mv(e["move"])["combo"] == 1)


def _n_nonpass(pos):
    return sum(1 for e in _hist(pos) if e["move"] != 0)


# ----------------------------------------------------------------- features
def feature_132(pos):
    """Open trick, mid-size hand (<=13) built around a 5+ straight from 3..6, few high cards,
    and an earlier trick of singles was closed by an A or 2 (Aces mostly gone)."""
    if not _trick_open(pos) or pos["my_size"] > 13:
        return 0.0
    if pos["opp_size"] <= 2:
        return 0.0
    hand = pos["hand"]
    L = max(_run_from(hand, s) for s in range(0, 4))
    if L < 5:
        return 0.0
    high = sum(hand[9:13])  # Q K A 2
    if high > 2:
        return 0.0
    h = _hist(pos)
    ace_trick = any(
        _mv(h[i]["move"])["combo"] == 1
        and _top_idx(h[i]["move"]) >= 11
        and h[i + 1]["move"] == 0
        for i in range(len(h) - 1)
    )
    s = (L - 4) * 0.8 + (1.0 if ace_trick else 0.0)
    if pos["unseen"][11] <= 1:
        s += 0.5
    return float(min(s, 4.0))


def feature_144(pos):
    """No A in my hand, a 5+ low straight (from 3/4/5), hand <=14, after a singles-heavy history."""
    hand = pos["hand"]
    if hand[11] > 0 or pos["my_size"] > 14:
        return 0.0
    L = max(_run_from(hand, s) for s in range(0, 3))
    if L < 5:
        return 0.0
    ns = _n_single_moves(pos)
    if ns < 2:
        return 0.0
    s = (L - 4) * 0.5 + min(ns, 8) * 0.15
    if pos["me_to_move"]:
        s += 0.5
    if _trick_open(pos):
        s += 0.5
    return float(min(s, 3.5))


def _first_multi_trick(pos):
    """True if the hand opened with a 3+ card non-plain-straight combo (pair-run, triple, full house...)."""
    h = _hist(pos)
    if not h:
        return False
    m = _mv(h[0]["move"])
    return m["total"] >= 3 and m["combo"] not in PLAIN_STRAIGHT and m["combo"] != 5


def feature_145(pos):
    """The hand opened with a multi-card trick (pair-run / triple / full house) that spent my low cards;
    I now hold a high run reaching K/A (e.g. 9-10-J-Q-K-A) and few 4-6s; usually facing a low single.
    """
    if not _first_multi_trick(pos):
        return 0.0
    hand = pos["hand"]
    if sum(hand[1:4]) > 2:  # 4,5,6 mostly gone
        return 0.0
    high_run = 0
    for s, L in _runs(hand, 5, 12):
        if s + L - 1 >= 10:
            high_run = max(high_run, L)
    if high_run < 3:
        return 0.0
    s = 0.5 + (high_run - 2) * 0.5
    last = _last(pos)
    if (
        pos["me_to_move"]
        and last is not None
        and not last["by_me"]
        and _mv(last["move"])["combo"] == 1
        and _top_idx(last["move"]) <= 4
    ):
        s += 1.0
    return float(min(s, 3.5))


def feature_355(pos):
    """Hand <=13 with NO 6 (and usually no 5) but a run starting at 7/8 (7-8-9-10-J-Q): the mid straight is cut off below."""
    hand = pos["hand"]
    if pos["my_size"] > 13 or hand[3] > 0:
        return 0.0
    L = max(_run_from(hand, 4), _run_from(hand, 5))
    distinct = sum(1 for i in range(4, 10) if hand[i] > 0)
    if L < 4 and distinct < 5:
        return 0.0
    s = max(L, distinct - 1) * 0.6
    if hand[2] == 0:
        s += 0.5
    if pos["me_to_move"] and _trick_open(pos):
        s += 0.8
    s *= min(1.0, 9.0 / max(pos["my_size"], 1))
    return float(min(s, 4.5))


def feature_371(pos):
    """Sevens are used up: a 4+ card combo containing two 7s was played (6677(88) pair-run, full house
    with 7s), I hold no 7, and at most two 7s and two 8s remain unseen; trick usually open.
    """
    hand, un = pos["hand"], pos["unseen"]
    if hand[4] > 0 or un[4] > 2 or un[5] > 2:
        return 0.0
    seven_combo = any(
        _mv(e["move"])["total"] >= 4 and _mv(e["move"])["cards"][4] >= 2
        for e in _hist(pos)
    )
    if not seven_combo:
        return 0.0
    s = 1.5 + (2 - un[4]) * 0.3
    if _trick_open(pos):
        s += 0.5
    return float(min(s, 3.0))


def feature_447(pos):
    """Me to move with a clumsy LOW hand: a triple (or more) among 3-6 plus other low pairs, no bomb,
    almost nothing above 10 and at most one A/2. Losing pattern."""
    if not pos["me_to_move"]:
        return 0.0
    hand = np.array(pos["hand"])
    n = int(hand.sum())
    if n < 4 or n > 12:
        return 0.0
    if (hand >= 4).any():
        return 0.0
    if not (hand[:4] >= 3).any():
        return 0.0
    if hand[11] + hand[12] > 1:
        return 0.0
    low_multi = int(((hand[:6] >= 2)).sum())
    s = 1.0 + 0.5 * (low_multi - 1) + 2.0 * hand[:4].sum() / n - 0.5 * hand[8:].sum()
    if _trick_open(pos):
        s += 0.5
    return float(max(0.0, min(s, 4.0)))


def feature_573(pos):
    """A 5+ low straight from 3/4 while the opponent is short (<=7, strongest 1-4) and most low
    cards (3..7) are already gone from the unseen pool; strongest when I lead with a small hand.
    """
    hand, un = pos["hand"], pos["unseen"]
    L = _low_run(hand)
    if L < 5 or pos["opp_size"] > 7:
        return 0.0
    s = 1.0 + (8 - pos["opp_size"]) * 0.5
    if sum(un[0:5]) <= 7:
        s += 1.0
    if pos["me_to_move"] and _trick_open(pos):
        s += 2.0
    if pos["my_size"] <= 8:
        s += 1.0
    return float(min(s, 7.5))


def feature_652(pos):
    """Opponent is down to 1 card (strongest when opp leads into an open trick)."""
    o = pos["opp_size"]
    if o == 1:
        if not pos["me_to_move"]:
            return 20.0 if _trick_open(pos) else 10.0
        return 5.0
    if o == 2:
        return 2.0
    if o == 3:
        return 1.0
    return 0.0


def feature_723(pos):
    """Opp to move, opponent short (<=11), and I hold a long straight covering 9-10-J (e.g. 7..Q / 8..Q)."""
    if pos["me_to_move"] or pos["opp_size"] > 11 or len(_hist(pos)) < 4:
        return 0.0
    hand = pos["hand"]
    L = _run_covering(hand, 6, 8)
    if L < 5:
        return 0.0
    s = 1.0 + (L - 5) * 0.4
    last = _last(pos)
    if (
        last is not None
        and last["by_me"]
        and _mv(last["move"])["combo"] == 1
        and _top_idx(last["move"]) >= 11
    ):
        s += 1.5
    return float(min(s, 4.0))


def feature_761(pos):
    """Facing a combo (trick not open) after a singles war (>=4 singles), holding the 7..J middle
    (7, 9, 10, J present) with at most one K/A: a straight-heavy hand that can't answer well.
    """
    if _trick_open(pos):
        return 0.0
    hand = pos["hand"]
    if not all(hand[i] > 0 for i in (4, 6, 7, 8)):
        return 0.0
    if hand[10] + hand[11] > 1:
        return 0.0
    ns = _n_single_moves(pos)
    if ns < 4:
        return 0.0
    s = 1.0 + min(ns, 12) * 0.1
    last = _last(pos)
    if (
        last is not None
        and _mv(last["move"])["combo"] == 2
        and _top_idx(last["move"]) <= 2
    ):
        s += 1.0
    return float(min(s, 3.5))


def feature_828(pos):
    """Late game: opp must answer a LOW pair I just led (often 5-5), I hold few cards."""
    last = _last(pos)
    if last is None or _mv(last["move"])["combo"] != 2:
        return 0.0
    r = _top_idx(last["move"])
    if r > 4:
        return 0.0
    if not last["by_me"]:
        base = 0.5  # mirrored case: I face opp's low pair late in game
    else:
        base = 1.0
    late = min(len(_hist(pos)), 24) / 24.0
    small = max(0.0, (10 - pos["my_size"]) / 8.0)
    return float(5.0 * base * late * min(small, 1.0) * (1.0 if r >= 1 else 0.7))


def feature_967(pos):
    """Earlier a multi-card combo (straight, pair-run, full house) was directly beaten by the same
    type from the other player, and I still hold a 4+ low run (from 3/4/5)."""
    h = _hist(pos)
    fought = False
    for i in range(len(h) - 1):
        a, b = _mv(h[i]["move"]), _mv(h[i + 1]["move"])
        if (
            a["total"] >= 4
            and b["total"] == a["total"]
            and h[i]["by_me"] != h[i + 1]["by_me"]
            and (
                a["combo"] == b["combo"]
                or (a["combo"] in PLAIN_STRAIGHT and b["combo"] in PLAIN_STRAIGHT)
            )
        ):
            fought = True
            break
    if not fought:
        return 0.0
    hand = pos["hand"]
    L = max(_run_from(hand, s) for s in range(0, 3))
    if L < 4 or pos["my_size"] > 14:
        return 0.0
    s = 1.5 + 0.3 * min(L - 4, 3)
    return float(min(s, 3.2))


ALL = {
    int(k.split("_")[1]): v
    for k, v in dict(globals()).items()
    if k.startswith("feature_") and callable(v)
}
