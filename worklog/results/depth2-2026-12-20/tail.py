import pandas as pd, numpy as np

good = []
for l in open("/tmp/claude-1000/s/078395947129/scratchpad/replies.csv"):
    try:
        v = list(map(float, l.split(",")))
        assert (
            len(v) == 11
            and all(0 <= x <= 1 for x in v[4:8])
            and 0 <= v[3] < 468
            and 0 <= v[2] < 468
            and v[9] in (0, 1)
        )
        good.append(v)
    except Exception:
        pass
d = pd.DataFrame(good, columns="game turn move reply p q nn val n term opp".split())
k = ["game", "turn", "move"]
d["mass"] = d.groupby(k).p.transform("sum")
d = d[d.mass > 0.98].copy()
d["err"] = d.p * (d.q - d.nn)
d = d.sort_values(k + ["p"])
d["cum"] = d.groupby(k).p.cumsum()
N = d.groupby(k).ngroups
print("moves with every reply looked at", N, "replies each %.1f" % (len(d) / N))


def rep(skip, name):
    s = d[skip]
    e = (
        s.groupby(k)
        .err.sum()
        .abs()
        .reindex(pd.MultiIndex.from_frame(d[k].drop_duplicates()), fill_value=0)
    )
    m = s.groupby(k).p.sum()
    print(
        f"{name:28} looks saved {len(s)/len(d):.0%}  skipped likelihood mean {m.sum()/N:.4f} | change in move value: mean {e.mean():.5f} p99 {e.quantile(.99):.4f} max {e.max():.4f}"
    )


for c in (0.0003, 0.001, 0.003, 0.01):
    rep(d.p < c, f"each reply under {c:.2%}")
for c in (0.005, 0.01, 0.02, 0.05):
    rep(d.cum <= c, f"least likely {c:.1%} in total")
