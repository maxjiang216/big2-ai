"""Early-stop rules for the depth-2 search, replayed on a self-play trace.

    bin/az_selfplay ... --trace T.csv --stats-out S.parquet
    .venv/bin/python scripts/stop_rules.py T.csv S.parquet

The trace (az_selfplay --trace) has a row whenever a decision's leader or phase changes,
every 16 looks, and a final 'F' row. Ground truth is the full search: its leader at the
end, and every root move's final value from the stats file. A rule fires at the first
second-phase row that meets it; it is wrong when its leader then is not the final leader,
and its regret is the final value of the final leader minus that of its leader.

margin = leader's value - max(best other finished move, best case of any unfinished one).
The first phase ends only when no unfinished move can catch the leader, so margin >= 0
holds at every second-phase row and "margin >= 0" means "stop when the first phase ends".
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = ["game_id", "hist_idx", "seat"]
tr = pd.read_csv(sys.argv[1])
st = pq.read_table(sys.argv[2], columns=KEY + ["move_id", "value"]).to_pandas()
fin = tr[tr.kind == "F"].set_index(KEY)
steps = tr[tr.kind == "S"].copy()
steps["margin"] = steps.v_lead - np.maximum(steps.v_second, steps.max_bound)
steps = steps.join(
    fin[["leader", "looks"]].rename(columns={"leader": "final", "looks": "total"}),
    on=KEY,
)
steps = steps[steps.final.notna()]
val = st.set_index(KEY + ["move_id"]).value

n_dec = len(fin)
looks_all = fin.looks.sum()
p2 = steps[steps.phase2 == 1]
start2 = p2.groupby(KEY).looks.min()
print(f"decisions {n_dec}, looks {looks_all:,} ({looks_all / n_dec:.0f} each)")
print(
    f"phase 1 takes {(start2.sum()) / fin.loc[start2.index].looks.sum():.1%} of the looks "
    f"of decisions that reach phase 2 ({len(start2) / n_dec:.1%} of decisions)"
)


def regret(rows):
    k = list(zip(rows.game_id, rows.hist_idx, rows.seat))
    vf = val.reindex([a + (int(f),) for a, f in zip(k, rows.final)]).values
    vl = val.reindex([a + (int(l),) for a, l in zip(k, rows.leader)]).values
    return np.nan_to_num(vf - vl)


def report(name, fired):
    first = fired.groupby(KEY, sort=False).head(1)
    wrong = first.leader != first.final
    reg = regret(first)
    saved = (first.total - first.looks).sum()
    print(
        f"{name:<22}{len(first) / n_dec:>7.1%}{saved / looks_all:>9.1%}"
        f"{wrong.mean():>9.2%}{wrong.sum() / n_dec:>9.2%}"
        f"{reg.mean():>9.4f}{(reg > 0.02).sum() / n_dec:>9.2%}{reg.sum() / n_dec:>10.5f}"
    )


print(
    f"\n{'rule':<22}{'fires':>7}{'saved':>9}{'wrong':>9}{'wrong/all':>9}"
    f"{'regret':>9}{'>.02/all':>9}{'regret/dec':>10}"
)
print(f"{'':<22}{'(decs)':>7}{'(looks)':>9}{'(fired)':>9}{'':>9}{'(fired)':>9}")
report("lone finished move", p2[(p2.n_fin == 1)])
for g in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]:
    report(f"margin >= {g:.2f}", p2[p2.margin >= g])
for g in [0.05, 0.10, 0.20]:
    for f in [0.25, 0.5]:
        report(
            f"m>={g:.2f} after {f:.0%}",
            p2[(p2.margin >= g) & (p2.looks >= f * p2.total)],
        )

# Room to move (Search::uncertainty): does sd predict how far a finished move's value still
# drifts before the search ends?  Long table: one row per (trace row, traced move).
if "s_lead" in steps.columns:
    parts = [
        p2[KEY + ["looks", "total"]].assign(
            move=p2.leader, v=p2.v_lead, sd=p2.s_lead, lin=p2.u_lead
        )
    ]
    for i in range(1, 5):
        q = p2[p2[f"o{i}m"] >= 0]
        parts.append(
            q[KEY + ["looks", "total"]].assign(
                move=q[f"o{i}m"], v=q[f"o{i}v"], sd=q[f"o{i}s"], lin=q[f"o{i}u"]
            )
        )
    lt = pd.concat(parts, ignore_index=True)
    lt["final_v"] = val.reindex(
        list(zip(lt.game_id, lt.hist_idx, lt.seat, lt.move.astype(int)))
    ).values
    lt = lt[lt.final_v.notna()]
    lt["drift"] = (lt.final_v - lt.v).abs()
    lt["left"] = 1 - lt.looks / lt.total
    print(f"\ndrift of finished moves' values to the end ({len(lt):,} move-rows)")
    print(
        f"corr(drift, sd) {lt.drift.corr(lt.sd):.3f}  corr(drift, sd*sqrt(left)) "
        f"{lt.drift.corr(lt.sd * np.sqrt(lt.left)):.3f}  corr(drift, lin) {lt.drift.corr(lt.lin):.3f}  "
        f"corr(drift, left) {lt.drift.corr(lt.left):.3f}"
    )
    lt["sd_bin"] = pd.qcut(lt.sd, 10, duplicates="drop")
    t = lt.groupby("sd_bin", observed=True).drift.agg(
        ["size", "mean", lambda x: x.quantile(0.9), lambda x: x.quantile(0.99)]
    )
    t.columns = ["rows", "mean drift", "q90", "q99"]
    print(t.to_string(float_format=lambda x: f"{x:.4f}"))
    z = lt.drift / lt.sd.clip(lower=1e-4)
    print(
        "drift/sd quantiles: "
        + "  ".join(
            f"q{int(q * 100)} {z.quantile(q):.2f}" for q in [0.5, 0.9, 0.95, 0.99]
        )
    )
    others_hi = lambda k: np.maximum.reduce(
        [
            np.where(p2[f"o{i}m"] >= 0, p2[f"o{i}v"] + k * p2[f"o{i}s"], -9)
            for i in range(1, 5)
        ]
    )
    print(
        f"\n{'rule':<22}{'fires':>7}{'saved':>9}{'wrong':>9}{'wrong/all':>9}"
        f"{'regret':>9}{'>.02/all':>9}{'regret/dec':>10}"
    )
    report("lone finished move", p2[(p2.n_fin == 1)])
    for k in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        lo = p2.v_lead - k * p2.s_lead
        report(f"conf k={k}", p2[(lo > others_hi(k)) & (lo > p2.max_bound)])
        report(
            f"conf k={k} or lone",
            p2[((lo > others_hi(k)) & (lo > p2.max_bound)) | (p2.n_fin == 1)],
        )

# Which decisions stay competitive: the leader still changes in the second half.
ch = steps.sort_values(KEY + ["looks"])
ch["changed"] = ch.groupby(KEY).leader.diff().fillna(0).ne(0)
last = ch[ch.changed].groupby(KEY).looks.max().reindex(fin.index)
d = fin.copy()
d["late"] = (last / d.looks).fillna(0) > 0.5
d["phase2_flip"] = (
    ch[ch.changed & (ch.phase2 == 1)].groupby(KEY).size().reindex(fin.index).fillna(0)
    > 0
)
fm = steps.groupby(KEY).margin.last().reindex(fin.index)
d["final_margin"] = fm
print(
    f"\nleader changes after half the looks: {d.late.mean():.1%} of decisions; "
    f"any change in phase 2: {d.phase2_flip.mean():.1%}"
)
d["ours"] = pd.cut(
    d.our_size, [0, 3, 6, 10, 16], labels=["1-3", "4-6", "7-10", "11-16"]
)
d["theirs"] = pd.cut(
    d.opp_size, [0, 3, 6, 10, 16], labels=["1-3", "4-6", "7-10", "11-16"]
)
d["moves"] = pd.cut(d.n_moves, [0, 3, 8, 20, 500], labels=["2-3", "4-8", "9-20", "21+"])
for col in ["lead", "ours", "theirs", "moves"]:
    t = d.groupby(col, observed=True).agg(
        decisions=("late", "size"),
        late=("late", "mean"),
        phase2_flip=("phase2_flip", "mean"),
        looks=("looks", "mean"),
    )
    t["share_of_looks"] = d.groupby(col, observed=True).looks.sum() / looks_all
    print("\n" + t.to_string(float_format=lambda x: f"{x:.3f}"))
