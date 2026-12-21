# self-play output of several runs against one reference, all from the same seed
import sys, numpy as np, pandas as pd

S, ref, *tags = sys.argv[1:]


def load(t):
    r = lambda x: pd.read_parquet(f"{S}/{t}_{x}.parquet")
    g = r("games").set_index("game_id").sort_index()
    p = r("player")
    o = r("opp")
    st = r("stats")
    return g, p, o, st


R = load(ref)
sums = {}
for t in [ref] + tags:
    g, p, o, st = load(t) if t != ref else R
    same = np.mean(
        [
            len(a) == len(b) and (np.asarray(a) == np.asarray(b)).all()
            for a, b in zip(R[0]["moves"], g["moves"])
        ]
    )
    m1 = np.mean([a[0] == b[0] for a, b in zip(R[0]["moves"], g["moves"])])
    # first decision of every game: same position in both runs, so visit counts compare directly
    f = lambda s: s[s.hist_idx == 0].set_index(["game_id", "move_id"])["visits"]
    a, b = f(R[3]), f(st)
    j = pd.concat([a, b], axis=1).fillna(0).to_numpy()
    tv = np.abs(j[:, 0] - j[:, 1]).sum() / 2 / j[:, 0].sum()
    exact = (
        pd.Series(
            np.abs(j[:, 0] - j[:, 1]) == 0,
            index=pd.concat([a, b], axis=1).index.get_level_values(0),
        )
        .groupby(level=0)
        .all()
        .mean()
    )
    nn = st.drop_duplicates(["game_id", "hist_idx"])
    print(
        f"{t:12} games {len(g)} identical {same:.3f} first move same {m1:.4f} root visits same {exact:.3f} (moved {tv:.5f}) | turns/game {g.moves.str.len().mean():.2f} seat0 wins {1-g.winner.mean():.3f} player rows {len(p)} opp rows {len(o)} mean root value {nn.root_value.mean():.4f} max-visit share {(st.groupby(['game_id','hist_idx']).visits.max()/st.groupby(['game_id','hist_idx']).visits.sum()).mean():.4f}"
    )
sys.path.insert(0, ".")
from nn.dataset_seq import SeqData

for t in [ref] + tags:
    SeqData([tuple(f"{S}/{t}_{x}.parquet" for x in ("games", "player", "opp"))])
    print("loader checks pass", t)
