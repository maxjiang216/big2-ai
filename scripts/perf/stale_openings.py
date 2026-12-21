import pandas as pd, numpy as np, sys, json

cards = np.array([m["cards"] for m in json.load(open("web/az_moves.json"))["moves"]])
for t, sl in [a.split(":") for a in sys.argv[1:]]:
    sl = int(sl)
    g = pd.read_parquet(f"{t}_games.parquet").set_index("game_id").sort_index()
    f = np.array([m[0] for m in g.moves])
    w = (g.winner == g.first_player).to_numpy()
    e = g.index.to_numpy() < sl
    try:
        first = (
            pd.read_parquet(f"{t}_stats.parquet")
            .query("hist_idx==0")
            .groupby("game_id")[["is_lead"]]
            .first()
            .is_lead
            if 0
            else None
        )
    except Exception:
        pass
    for n, k in (("first game in slot", e), ("later games", ~e)):
        if k.sum():
            print(
                f"{t.split('/')[-1]:14} {n:19} games {k.sum():6} start with a pass {np.mean(f[k]==0):.4f}  opener wins {w[k].mean():.4f}  distinct openings {len(set(f[k]))}"
            )
