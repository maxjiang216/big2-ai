import numpy as np

rng = np.random.default_rng(0)


def wilson_lb(p, n, z=1.96):
    return (p + z * z / 2 / n - z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (
        1 + z * z / n
    )


print(
    "observed matches: paired standard error against the one the Wilson interval uses"
)
for nm, a, b, s in (
    ("gen2 v champ", 100, 69, 1331),
    ("gen3 v champ", 151, 71, 1278),
    ("gen3 v gen2 mine", 22, 19, 359),
    ("gen2 v az_seq", 352, 67, 1081),
):
    n = a + b + s
    p = (a + s / 2) / n
    sd = np.sqrt((a + b) / n / 4 - (p - 0.5) ** 2)
    print(
        f"{nm:18} p={p:.4f} paired se={sd/n**.5:.4f} wilson se={.5/(2*n)**.5:.4f} ratio^2={(0.5/(2*n)**.5/(sd/n**.5))**2:.1f} z paired={(p-.5)/(sd/n**.5):.2f}"
    )
N = 20000
dec = 0.13


def sim(q, D):  # q: P(A sweeps | decisive)
    d = rng.random((N, D)) < dec
    a = d & (rng.random((N, D)) < q)
    return a.cumsum(1), (d & ~a).cumsum(1)


print("\nq = share of decisive deals won; win rate = .5+dec*(q-.5), decisive rate", dec)
print(
    "   q  winrate | now:3000 deals Wilson | paired z>1.96 3000 | paired 1500 | SPRT pass, mean deals (chunks 300, cap 3000)"
)
p1 = 0.58
la, lb = np.log(p1 / 0.5), np.log((1 - p1) / 0.5)
up, lo = np.log(0.975 / 0.025), np.log(0.05 / 0.975)
for q in (0.45, 0.5, 0.54, 0.58, 0.62, 0.68):
    A, B = sim(q, 3000)
    n = 3000
    p = 0.5 + (A[:, -1] - B[:, -1]) / 2 / n
    now = (wilson_lb(p, 2 * n) > 0.5).mean()
    z = lambda k: (A[:, k - 1] - B[:, k - 1]) / np.sqrt(
        np.maximum(A[:, k - 1] + B[:, k - 1], 1)
    )
    looks = np.arange(300, 3001, 300)
    L = A[:, looks - 1] * la + B[:, looks - 1] * lb
    hit = (L >= up) | (L <= lo)
    first = np.where(hit.any(1), hit.argmax(1), 9)
    final = L[np.arange(N), first]
    ok = final >= up
    print(
        f"{q:.2f}  {.5+dec*(q-.5):.4f}  | {now:6.3f} | {(z(3000)>1.96).mean():6.3f} | {(z(1500)>1.96).mean():6.3f} | {ok.mean():6.3f} {looks[first].mean():6.0f}"
    )
