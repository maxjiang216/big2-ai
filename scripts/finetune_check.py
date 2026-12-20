"""Does a generation's training really stop helping after one epoch?

The usual validation games are drawn from all games in the window, and the champion was
trained on most of the older ones, so its loss starts too low. This trains exactly like a
generation but validates on newer games that no net has trained on.

    python -m scripts.finetune_check INIT VAL_TAG TRAIN_TAG [TRAIN_TAG ...]
"""

import contextlib
import io
import re
import sys
from types import SimpleNamespace

import nn.train_az_seq as T

init, val, *train = sys.argv[1:]
trip = lambda t: tuple(f"data/{t}_{x}.parquet" for x in ("games", "player", "opp"))
split = T.make_seq_split


def fresh_split(triples, *a, **k):
    tl, vl_usual = split(triples, *a, **k)
    k.update(val_frac=0.3)
    vl = split([trip(val)], *a, **k)[1]
    return tl, vl_usual if USUAL else vl


T.make_seq_split = fresh_split
for USUAL, lr, epochs in [
    (True, 3e-4, 10),
    (False, 3e-4, 10),
    (False, 1e-4, 10),
    (False, 3e-5, 10),
]:
    cfg = SimpleNamespace(
        games_data=[trip(t)[0] for t in train],
        player_data=[trip(t)[1] for t in train],
        opp_data=[trip(t)[2] for t in train],
        out="/tmp/finetune_check.pt",
        epochs=epochs,
        batch_games=256,
        d_model=128,
        layers=3,
        heads=4,
        d_ff=256,
        val_frac=0.1,
        lr=lr,
        lr_warmup=0.05,
        final_div_factor=100.0,
        sched="onecycle",
        ckpt_metric="blended",
        plateau_factor=0.3,
        plateau_patience=2,
        lr_floor=0.0,
        mix_decay=0.5,
        init=init,
        series_v="",
        lam_margin=1.0,
        lam_ohand=1.0,
        weight_decay=1e-5,
        grad_clip=0.5,
        seed=0,
        device="auto",
        no_memory=False,
        no_validate=True,
        net="seq",
    )
    # First a pass with no learning: the champion's own loss on the same games.
    for label, c in (
        ("champion", SimpleNamespace(**{**vars(cfg), "epochs": 1, "lr": 1e-12})),
        ("trained", cfg),
    ):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            T.train(c)
        rows = re.findall(r"epoch (\d+)/\d+\s+(val=.*?\])", buf.getvalue())
        print(f"-- {'usual' if USUAL else 'fresh'} validation, lr {lr:g}, {label}")
        for e, r in rows:
            print(f"   {e:>2} {r}", flush=True)
print("FINETUNE CHECK DONE")
