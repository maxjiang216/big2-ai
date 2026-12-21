"""Summarise calib.mjs output: python3 calib_summary.py LOG"""
import collections, json, math, random, sys

games = collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("CAL "):
        g = json.loads(line[4:])
        games[g["opp"]].append(g)


def ci(gs, f):
    """Mean over pooled items with a bootstrap CI that resamples whole games."""
    per = [f(g) for g in gs]
    per = [(sum(x), len(x)) for x in per if x]
    mean = lambda ps: sum(a for a, _ in ps) / sum(n for _, n in ps)
    if not per:
        return "n/a"
    rng = random.Random(0)
    bs = sorted(mean(rng.choices(per, k=len(per))) for _ in range(300))
    return f"{mean(per):+.3f} [{bs[7]:+.3f},{bs[292]:+.3f}]"


for opp, gs in games.items():
    print(
        f"\n=== opponent: {opp}, {len(gs)} games, {sum(len(g['behav']) for g in gs)} opponent turns ==="
    )
    for name, keep in (("leads", True), ("replies", False)):
        sel = lambda g: [b for b in g["behav"] if b["lead"] == keep]
        nll = lambda b: -math.log(max(b["pAct"], 1e-12))
        print(f"-- {name}")
        print("  log loss              ", ci(gs, lambda g: [nll(b) for b in sel(g)]))
        print("  its own expected loss ", ci(gs, lambda g: [b["H"] for b in sel(g)]))
        print(
            "  gap (>0 overconfident)",
            ci(gs, lambda g: [nll(b) - b["H"] for b in sel(g)]),
        )
        print(
            "  uniform-guess loss    ",
            ci(gs, lambda g: [math.log(b["n"]) for b in sel(g)]),
        )
        print("  top guess: claimed    ", ci(gs, lambda g: [b["pTop"] for b in sel(g)]))
        print(
            "  top guess: correct    ",
            ci(gs, lambda g: [float(b["hit"]) for b in sel(g)]),
        )
        kinds = sorted({k for g in gs for b in sel(g) for k in b["kind"]})
        print("  bias by kind: predicted, actual, predicted - actual [95% CI]")
        for k in kinds:
            it = [b for g in gs for b in sel(g)]
            p = sum(b["kind"].get(k, 0) for b in it) / len(it)
            a = sum(b["act"] == k for b in it) / len(it)
            print(
                f"    {k:10}{p:7.3f}{a:7.3f}  ",
                ci(
                    gs,
                    lambda g: [b["kind"].get(k, 0) - (b["act"] == k) for b in sel(g)],
                ),
            )
    for j, name in ((0, "net at first glance"), (1, "after 100-sim search")):
        print(
            f"-- win estimate, {name}: estimate - outcome",
            ci(gs, lambda g: [v[j] - g["result"] for v in g["vals"]]),
        )
        for lo in (0, 0.2, 0.4, 0.6, 0.8):
            f = lambda g: [
                v[j] - g["result"]
                for v in g["vals"]
                if lo <= v[j] < lo + 0.2 or (lo == 0.8 and v[j] >= 1)
            ]
            print(
                f"    said {lo:.1f}-{lo+.2:.1f}: n={sum(len(f(g)) for g in gs):6}",
                ci(gs, f),
            )
