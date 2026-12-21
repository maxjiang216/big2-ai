# old v new move_ledger on the same games: predictions and time
import sys, time, importlib.util, torch, numpy as np


def mod(path):
    sp = importlib.util.spec_from_file_location("x" + str(abs(hash(path))), path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


old, new = mod("/home/max/projects/big2-ai-nohist/scripts/move_ledger.py"), mod(
    "scripts/move_ledger.py"
)
from nn.dataset_seq import SeqData

S = sys.argv[1]
t = time.time()
data = SeqData([tuple(f"{S}/spA_{x}.parquet" for x in ("games", "player", "opp"))])
print("load", time.time() - t)
for name in ("clean_gen3", *sys.argv[2:]):
    net = torch.jit.load(f"models/{name}.pt", map_location="cpu").eval()
    c = time.process_time()
    t = time.time()
    a, ta = old.predict(data, net)
    t1 = time.time() - t
    c1 = time.process_time() - c
    c = time.process_time()
    t = time.time()
    b, tb = new.predict(data, net)
    t2 = time.time() - t
    c2 = time.process_time() - c
    print(
        name,
        "rows",
        len(ta),
        "threads",
        torch.get_num_threads(),
        f"old {t1:.1f}s cpu {c1:.1f} new {t2:.1f}s cpu {c2:.1f}; targets equal {np.array_equal(ta,tb)}; max |dp| {np.abs(a-b).max():.2e}",
    )
