import pandas as pd, numpy as np, json

T = "/tmp/claude-1000/s/078395947129/scratchpad/"
good = []
bad = 0
for l in open(T + "replies.csv"):
    f = l.rstrip("\n").split(",")
    try:
        v = list(map(float, f))
        assert (
            len(v) == 11
            and all(0 <= x <= 1 for x in v[4:8])
            and 0 <= v[3] < 468
            and 0 <= v[2] < 468
            and v[9] in (0, 1)
        )
        good.append(v)
    except Exception:
        bad += 1
d = pd.DataFrame(good, columns="game turn move reply p q nn val n term opp".split())
print(len(d), "replies, dropped lines", bad)
C = {m["id"]: m["combo"] for m in json.load(open("web/az_moves.json"))["moves"]}


def row(x, name):
    w = x.p
    if len(x) < 50 or w.sum() == 0:
        return
    f = lambda a: np.average(a, weights=w)
    g = (x.nn - x.q).groupby(x.game).mean()
    print(
        f"{name:24} n={len(x):7} | plain: q {x.q.mean():.3f} looked {x.nn.mean():.3f} searched {x.val.mean():.3f} gap {(x.nn-x.q).mean():+.3f} ±{1.96*g.sem():.3f} | by likelihood: q {f(x.q):.3f} looked-q {f(x.nn-x.q):+.3f} searched-looked {f(x.val-x.nn):+.3f} | typical miss {(x.nn-x.q).abs().mean():.3f}"
    )


row(d, "all")
row(d[d.term == 0], "no instant win for us")
row(d[d.term == 1], "instant win for us")
row(d[d.reply == 0], "pass")
k = d.reply.astype(int).map(C)
for c, x in d.groupby(k):
    row(x, f"combo {c}")
for lo, hi in ((0, 0.001), (0.001, 0.01), (0.01, 0.1), (0.1, 1.01)):
    row(d[(d.p >= lo) & (d.p < hi)], f"likelihood {lo}-{hi}")
for lo, hi in ((1, 2), (2, 3), (3, 6), (6, 1e9)):
    row(d[(d.n >= lo) & (d.n < hi) & (d.term == 0)], f"looks {lo}-{hi:.0f}")
m = d.groupby(["game", "turn", "move"]).apply(
    lambda x: pd.Series(
        {"mass": x.p.sum(), "shift": np.average(x.nn - x.q, weights=x.p + 1e-9)}
    ),
    include_groups=False,
)
m = m[m.mass > 0.98]
print(
    "per move (all replies looked at): mean shift %+.3f, spread %.3f, n=%d"
    % (m["shift"].mean(), m["shift"].std(), len(m))
)
