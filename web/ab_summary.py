"""Summarise ab_root.mjs PAIR lines: python3 ab_summary.py LOG"""
import collections, math, re, sys

rows = collections.defaultdict(dict)
for m in re.finditer(r"PAIR (\w+) (\d+) (\S+) (\S+)", open(sys.argv[1]).read()):
    rows[m[1]][int(m[2])] = (float(m[3]), float(m[4]))
print(
    f"{'arm':10}{'pairs':>6}{'hand win (95% CI)':>25}{'series value (95% CI)':>27}{'z':>7}"
)
for arm, d in sorted(
    rows.items(), key=lambda kv: -sum(v[1] for v in kv[1].values()) / len(kv[1])
):
    n, out = len(d), []
    for k in (0, 1):
        xs = [v[k] for v in d.values()]
        mu = sum(xs) / n
        se = math.sqrt(sum((x - mu) ** 2 for x in xs) / max(n - 1, 1) / n)
        out.append((mu, se))
    (w, ws), (v, vs) = out
    print(
        f"{arm:10}{n:6}{w:12.4f} ±{1.96*ws:.4f}{v:18.4f} ±{1.96*vs:.4f}{(v-.5)/vs if vs else 0:10.2f}"
    )
