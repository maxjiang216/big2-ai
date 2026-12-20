"""Where CPU time went, from an AZ_PROF_PC sample file (src/players/az_search/prof.h).

python3 scripts/prof_symbols.py SAMPLES [rows]
"""

import bisect
import collections
import subprocess
import sys

maps, pcs = open(sys.argv[1]).read().split("---\n")
regions, base = [], {}
for line in maps.splitlines():
    f = line.split()
    if len(f) < 6 or not f[5].startswith("/"):
        continue
    a, b = (int(x, 16) for x in f[0].split("-"))
    base.setdefault(f[5], a - int(f[2], 16))
    regions.append((a, b, f[5]))
regions.sort()
starts = [r[0] for r in regions]
symbols = {}


def lookup(path, addr):
    if path not in symbols:
        out = ""
        for flags in (["-C"], ["-CD"]):
            out += subprocess.run(
                ["nm", *flags, "--defined-only", path], capture_output=True, text=True
            ).stdout
        rows = [x.split(" ", 2) for x in out.splitlines()]
        symbols[path] = sorted((int(r[0], 16), r[2]) for r in rows if r[1] in "tTwWi")
    s = symbols[path]
    i = bisect.bisect_right(s, (addr, "\x7f")) - 1
    return s[i][1][:90] if i >= 0 else "?"


count, libs = collections.Counter(), collections.Counter()
pcs = pcs.split()
for x in pcs:
    x = int(x, 16)
    i = bisect.bisect_right(starts, x) - 1
    if i < 0 or x >= regions[i][1]:
        count["[kernel/vdso/unknown]"] += 1
        libs["[kernel/vdso/unknown]"] += 1
        continue
    path = regions[i][2]
    lib = path.rsplit("/", 1)[1]
    libs[lib] += 1
    count[f"{lib[:24]:24} {lookup(path, x - base[path])}"] += 1
n = len(pcs)
print(f"{n} samples")
for table, k in ((libs, 10), (count, int(sys.argv[2]) if len(sys.argv) > 2 else 35)):
    for name, c in table.most_common(k):
        print(f"{c / n:6.1%}  {name}")
    print()
