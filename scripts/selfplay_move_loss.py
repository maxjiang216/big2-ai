import sys, numpy as np, pyarrow.parquet as pq

t = pq.read_table(
    sys.argv[1],
    columns=[
        "game_id",
        "hist_idx",
        "seat",
        "our_size",
        "root_value",
        "value",
        "played",
    ],
).to_pandas()
g = t.groupby(["game_id", "hist_idx", "seat"], sort=False)
best = g["value"].transform("max")
n = g["value"].transform("size")
t["best"], t["n"] = best, n
dec = t[(t.played == 1) & (t.n > 1)].copy()
dec["loss"] = (dec.best - dec.value) * 100
print(f"decisions with 2+ moves: {len(dec)}  (games {t.game_id.nunique()})")
print(f"played the best move: {(dec.loss < 1e-6).mean():.1%}")
print(
    f"mean points given up per decision: {dec.loss.mean():.2f}   median {dec.loss.median():.2f}"
)
for c in [1, 2, 5, 10, 20]:
    print(f"  gave up >{c:>2} points: {(dec.loss > c).mean():.1%}")
dec["stage"] = np.select(
    [dec.our_size >= 12, dec.our_size >= 6], ["12+ cards", "6-11 cards"], "1-5 cards"
)
print(
    dec.groupby("stage")
    .agg(
        decisions=("loss", "size"),
        best=("loss", lambda x: (x < 1e-6).mean()),
        mean_loss=("loss", "mean"),
    )
    .round(3)
    .to_string()
)
# per game: total points given up by one side's choices
pg = dec.groupby(["game_id", "seat"]).loss.sum()
print(f"points given up per player per game: mean {pg.mean():.1f}")


# what a sharper tau would do (recomputed from the same values)
def share_best(tau):
    t["w"] = np.exp((t.value - t.best) / tau)
    s = t.groupby(["game_id", "hist_idx", "seat"], sort=False)
    p_best = (t.w * (t.value == t.best)).groupby(
        [t.game_id, t.hist_idx, t.seat]
    ).sum() / s.w.sum()
    exp_loss = (
        (t.w * (t.best - t.value)).groupby([t.game_id, t.hist_idx, t.seat]).sum()
        / s.w.sum()
    ) * 100
    m = s.size() > 1
    return p_best[m].mean(), exp_loss[m].mean()


for tau in [0.0455, 0.03, 0.02, 0.015, 0.01]:
    pb, el = share_best(tau)
    print(f"tau {tau:<6}: P(best) {pb:.1%}, expected points given up {el:.2f}")
