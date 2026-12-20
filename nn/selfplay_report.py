"""What the self-play games of one generation looked like.

    uv run python -m nn.selfplay_report --stats data/az_stats_gen6.parquet \\
        --player data/az_player_gen6.parquet --games data/az_games_gen6.parquet \\
        --gen 6 --append logs/az_metrics.jsonl

Prints a report and appends one JSON line per generation, so runs can be compared
over time. Compare generations with:  python -m nn.selfplay_report --history FILE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = [0, 0.001, 0.01, 0.05, 0.2, 1.01]
BAND_NAMES = ["<0.1%", "0.1-1%", "1-5%", "5-20%", ">20%"]
KINDS = ["pass", "single", "pair", "triple", "full house", "bomb"]
MOVES = Path(__file__).resolve().parent.parent / "web" / "az_moves.json"
KEY = ["game_id", "hist_idx"]


def kind(combo: int) -> str:
    if combo < len(KINDS):
        return KINDS[combo]
    return "straight" if combo <= 14 else "sisters+"


def claimed_vs_real(played: pd.DataFrame, by: str) -> dict:
    """Played moves: estimate minus outcome, with a 95% margin clustered by game.

    Moves are sampled by visit count, so groups are not a random draw of legal
    moves: compare the gaps between groups and across generations.
    """
    out = {}
    for name, g in played.groupby(by, observed=True):
        gap = g["value"] - g["target"]
        per_game = (gap - gap.mean()).groupby(g["game_id"]).sum()
        out[str(name)] = {
            "n": len(g),
            "claimed": g["value"].mean(),
            "real": g["target"].mean(),
            "gap": gap.mean(),
            "margin": 1.96 * float(np.sqrt((per_game**2).sum())) / len(g),
        }
    return out


def entropy(p: pd.Series, key) -> float:
    terms = -(p * np.log(p.clip(lower=1e-12)))
    return float(terms.groupby(key).sum().mean())


def build(stats: pd.DataFrame, player: pd.DataFrame, games: pd.DataFrame) -> dict:
    combos = {m["id"]: m["combo"] for m in json.loads(MOVES.read_text())["moves"]}
    e = stats.copy()
    e["kind"] = e["move_id"].map(combos).map(kind)
    e["band"] = pd.cut(e["prior"], BANDS, right=False, labels=BAND_NAMES)
    e["dec"] = e.groupby(KEY).ngroup()
    e["unseen"] = e["visits"] == 0
    choice = e[e.groupby("dec")["move_id"].transform("size") > 1]
    top = lambda col: choice.loc[choice.groupby("dec")[col].idxmax()].set_index("dec")
    by_prior, by_visits = top("prior")["move_id"], top("visits")["move_id"]
    by_value = top("value")["move_id"]
    share = choice["visits"] / choice.groupby("dec")["visits"].transform("sum")

    target = player[KEY + ["value"]].rename(columns={"value": "target"})
    played = e[(e["played"] == 1) & ~e["unseen"]].merge(target, on=KEY, how="inner")
    root = played[["root_nn", "root_value", "target"]]
    buckets = {}
    for lo in np.arange(0, 1, 0.1):
        g = root[(root["root_value"] >= lo) & (root["root_value"] < lo + 0.1 + 1e-9)]
        if len(g):
            buckets[f"{lo:.1f}"] = {
                "n": len(g),
                "claimed": g["root_value"].mean(),
                "real": g["target"].mean(),
            }
    moves = games["moves"].map(tuple)
    return {
        "games": len(games),
        "decisions": int(e["dec"].nunique()),
        "legal_per_decision": len(e) / e["dec"].nunique(),
        "unseen": float(choice["unseen"].mean()),
        "unseen_by_instinct": choice.groupby("band", observed=True)["unseen"]
        .mean()
        .to_dict(),
        "unseen_by_kind": choice.groupby("kind")["unseen"].mean().to_dict(),
        "played_by_kind": e[e["played"] == 1]["kind"]
        .value_counts(normalize=True)
        .to_dict(),
        "played_by_instinct": played["band"].value_counts(normalize=True).to_dict(),
        "search_changes_instinct": float((by_visits != by_prior).mean()),
        "eval_pick_differs_from_visits": float((by_value != by_visits).mean()),
        "instinct_entropy": entropy(choice["prior"], choice["dec"]),
        "visit_entropy": entropy(share, choice["dec"]),
        "brier_net": float(((root["root_nn"] - root["target"]) ** 2).mean()),
        "brier_search": float(((root["root_value"] - root["target"]) ** 2).mean()),
        "bias_net": float((root["root_nn"] - root["target"]).mean()),
        "bias_search": float((root["root_value"] - root["target"]).mean()),
        "calibration": buckets,
        "gap_by_kind": claimed_vs_real(played, "kind"),
        "gap_by_instinct": claimed_vs_real(played, "band"),
        "gap_by_no_reply": claimed_vs_real(played, "no_reply"),
        "game_length": float(moves.map(len).mean()),
        "distinct_openings": int(moves.map(lambda m: m[:1]).nunique()),
        "distinct_first_4_moves": float(moves.map(lambda m: m[:4]).nunique())
        / len(games),
        "first_player_wins": float((games["first_player"] == games["winner"]).mean()),
        "mean_loser_cards": float(games["loser_cards"].mean()),
    }


def show(r: dict) -> None:
    line = lambda d, f="{:.0%}": "  ".join(f"{k} {f.format(v)}" for k, v in d.items())
    rate = f", {r['games'] / r['seconds']:.1f} games/s" if r.get("seconds") else ""
    print(f"-- self-play report, gen {r.get('gen')}: {r['games']} games{rate}")
    print(
        f"   {r['decisions']} decisions, {r['legal_per_decision']:.1f} legal moves each"
    )
    print(
        f"   legal moves never looked at: {r['unseen']:.1%}   ({line(r['unseen_by_instinct'])})"
    )
    print(f"     by kind: {line(r['unseen_by_kind'])}")
    print(f"   search overrules instinct: {r['search_changes_instinct']:.1%}")
    print(
        f"   best estimate is not the most looked at: {r['eval_pick_differs_from_visits']:.1%}"
    )
    print(
        f"   spread (entropy): instinct {r['instinct_entropy']:.2f}, looks {r['visit_entropy']:.2f}"
    )
    print(
        f"   win estimate error (squared): net {r['brier_net']:.4f}, search {r['brier_search']:.4f};"
        f" bias: net {r['bias_net']:+.3f}, search {r['bias_search']:+.3f}"
    )
    print("   claimed -> real win estimate by level:")
    print(
        "     "
        + "  ".join(
            f"{b['claimed']:.2f}->{b['real']:.2f}" for b in r["calibration"].values()
        )
    )
    for title, k in (
        ("kind", "gap_by_kind"),
        ("instinct", "gap_by_instinct"),
        ("unanswerable", "gap_by_no_reply"),
    ):
        print(f"   played moves by {title}: claimed, real, gap")
        for name, g in r[k].items():
            print(
                f"     {name:12}{g['n']:8} {g['claimed']:6.3f} {g['real']:6.3f} {g['gap']:+.3f} ±{g['margin']:.3f}"
            )
    print(
        f"   games: {r['game_length']:.1f} turns, opener wins {r['first_player_wins']:.1%},"
        f" loser holds {r['mean_loser_cards']:.1f}, {r['distinct_openings']} openings,"
        f" {r['distinct_first_4_moves']:.1%} distinct first 4 moves"
    )


def history(path: str) -> None:
    rows = [json.loads(l) for l in open(path)]
    cols = [
        "gen",
        "games",
        "unseen",
        "search_changes_instinct",
        "eval_pick_differs_from_visits",
        "instinct_entropy",
        "brier_net",
        "brier_search",
        "bias_search",
        "distinct_first_4_moves",
    ]
    print(pd.DataFrame(rows)[cols].round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats")
    ap.add_argument("--player")
    ap.add_argument("--games")
    ap.add_argument("--gen", type=int)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--append", help="add one JSON line to this file")
    ap.add_argument("--history", help="print the trend from an --append file")
    a = ap.parse_args()
    if a.history:
        return history(a.history)
    r = build(*(pd.read_parquet(p) for p in (a.stats, a.player, a.games)))
    r.update(gen=a.gen, seconds=a.seconds)
    show(r)
    if a.append:
        with open(a.append, "a") as f:
            f.write(json.dumps(r, default=float) + "\n")


if __name__ == "__main__":
    main()
