# time of each part of a training run on real data (CPU load, upload, batches, steps)
import sys, time, torch
from types import SimpleNamespace
import nn.train_az_seq as T, nn.dataset_seq as D
from nn.model_az_seq import Big2NetSeqAZ, load_token_feats
from nn.model_az import load_compose_matrix

d = torch.device("cuda")
tags = ["clean_gen3", "clean_gen2", "clean_gen1"]
tr = [tuple(f"data/{t}_{x}.parquet" for x in ("games", "player", "opp")) for t in tags]
t = time.time()
tl, vl = D.make_seq_split(tr, 256, d, mix_decay=0.5)
torch.cuda.synchronize()
print(f"load {time.time()-t:.1f}s games {tl.rows.numel()} batches {len(tl)}")
m = Big2NetSeqAZ(load_token_feats()).to(d)
C = load_compose_matrix().to(d)
o = T._make_optim(m, 1e-4, 1e-5)


def ep(step, sync):
    tb = ts = 0
    t0 = time.time()
    a = time.time()
    for b in tl:
        if sync:
            torch.cuda.synchronize()
            tb += time.time() - a
            a = time.time()
        if step:
            l, _, _ = T._step(m, C, b)
            o.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5)
            o.step()
            if sync:
                torch.cuda.synchronize()
                ts += time.time() - a
                a = time.time()
    torch.cuda.synchronize()
    return time.time() - t0, tb, ts


print("batches only", ep(0, 0))
print("epoch", ep(1, 0))
print("epoch sync (total, batch, step)", ep(1, 1))
print("epoch", ep(1, 0))
print("peak MB", torch.cuda.max_memory_allocated() / 1e6)
