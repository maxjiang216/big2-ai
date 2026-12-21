"""Compare nets: python3 net_metrics_summary.py LOG [LOG ...]   (from net_metrics.mjs)"""
import json, math, sys

BANDS = [(0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 1.01)]


def ms(xs):
    if not xs:
        return "-"
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1) / len(xs))
    return f"{m:.3f} ±{1.96 * se:.3f}"


for path in sys.argv[1:]:
    gs = [json.loads(l[3:]) for l in open(path) if l.startswith("NM ")]
    ps = [g["probe"] for g in gs if g["probe"]]
    print(f"\n=== {path}: {len(gs)} games, {len(ps)} forced moves")
    print("claimed minus real win rate by first instinct (0 = honest, + = overrated)")
    print(
        f"  {'instinct':14}{'n':>5}  {'real':16}{'at a glance':18}{'after 100 looks':18}"
    )
    for lo, hi in BANDS:
        b = [p for p in ps if lo <= p["prior"] < hi]
        gap = lambda k: ms([p[k] - p["real"] for p in b])
        name = f"{lo:.1%}-{min(hi, 1):.1%}"
        print(
            f"  {name:14}{len(b):5}  {ms([p['real'] for p in b]):16}{gap('glance'):18}{gap('searched'):18}"
        )
    rows = [
        (k, [p for p in ps if p["kind"] == k]) for k in sorted({p["kind"] for p in ps})
    ]
    rows += [("no reply possible", [p for p in ps if p["noReply"]])]
    rows += [("reply possible", [p for p in ps if not p["noReply"]])]
    print(
        "same, by class. Last column: extra bias against the usual move from the same deal"
    )
    for name, b in rows:
        gap = lambda k: ms([p[k] - p["real"] for p in b])
        rel = [
            (p["searched"] - p["real"]) - (p["ref"]["searched"] - p["ref"]["real"])
            for p in b
            if "ref" in p
        ]
        print(
            f"  {name:18}{len(b):5}  {gap('glance'):18}{gap('searched'):18}{ms(rel)} (n={len(rel)})"
        )
    brier = lambda k: ms([(p[k] - p["real"]) ** 2 for p in ps])
    print(
        f"  squared error (0.25 = coin flip): glance {brier('glance')}, searched {brier('searched')}"
    )
    looks = [x for g in gs for x in g["looks"]]
    print(
        f"legal moves never looked at: {sum(b for _, b in looks) / sum(a for a, _ in looks):.1%}"
    )
    opp = [x for g in gs for x in g["opp"]]
    print(
        f"opponent prediction: loss {ms([x[0] for x in opp])}, it expects {ms([x[1] for x in opp])}, guessing {ms([x[2] for x in opp])}"
    )
    print(
        f"value change when the score changes: {ms([g['score'] for g in gs if g['score'] is not None])} (0 = ignores score)"
    )
