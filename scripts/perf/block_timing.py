"""Time one move with all its replies in one row against one row per reply.

    uv run python -m scripts.perf.block_timing [models/az_seq.pt]

Today every reply is its own row with a copy of the game history. Here the history and
our move are shared: the row is [our move, reply 1, .., reply K] and the mask keeps the
replies from seeing each other. Both ways must give the same numbers.
"""
import sys
import time

import torch
import torch.nn.functional as F

from nn.model_az_seq import Big2NetSeqAZ, load_token_feats

DEV = "cuda"


def rows(net, pool, hlast, slot, plen, path, plens, feats):
    """One row per position: the current forward_leaf, gather included."""
    kv = pool.index_select(0, slot)
    return net.forward_leaf(kv, plen[slot], hlast[slot], path, plens, *feats)


def block(net, pool, slot, plen, move, replies, feats):
    """One row per move. slot, move [G]; replies [G, K]; feats are for the G*K replies."""
    G, K = replies.shape
    kv = pool.index_select(0, slot)
    P = kv.shape[4]
    toks = torch.cat([move[:, None], replies], 1)
    pos = plen[slot][:, None] + (torch.arange(K + 1, device=DEV) > 0)
    x = net.tok_proj(F.embedding(toks, net.token_feats)) + F.embedding(pos, net.pos_emb)
    own = torch.eye(K + 1, dtype=torch.bool, device=DEV)
    own[:, 0] = True
    seen = torch.arange(P, device=DEV)[None] < plen[slot][:, None]
    keep = torch.cat(
        [seen[:, None].expand(G, K + 1, P), own[None].expand(G, K + 1, K + 1)], 2
    )
    mask = torch.zeros_like(keep, dtype=x.dtype).masked_fill_(~keep, net.neg_mask)[
        :, None
    ]
    for i, b in enumerate(net.blocks):
        q, k, v = b.qkv_proj(x)
        a = F.scaled_dot_product_attention(
            q,
            torch.cat([kv[:, i, 0], k], 2),
            torch.cat([kv[:, i, 1], v], 2),
            attn_mask=mask,
        )
        x = b.post(x, a)
    return net.readout(net.ln_f(x)[:, 1:].reshape(G * K, -1), *feats)


def clock(f, n=60):
    for _ in range(15):
        f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n


@torch.no_grad()
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "models/az_seq.pt"
    net = Big2NetSeqAZ(load_token_feats())
    net.load_state_dict(torch.jit.load(path, map_location="cpu").state_dict())
    net = net.to(DEV).eval()
    torch.manual_seed(0)
    S, P = 2048, 18
    lens = torch.randint(0, P, (S,), device=DEV)
    pool, hlast = net.encode_prefix(torch.randint(1, 400, (S, P), device=DEV), lens)
    plen = lens + 1
    print(
        "replies  rows  | one row each, padded to 15 | one row each, no padding | one block | block gain   (ms)"
    )
    for half in (False, True):
        with torch.autocast("cuda", torch.float16, enabled=half):
            for K, total in (
                (8, 384),
                (8, 768),
                (8, 1536),
                (8, 3072),
                (8, 6144),
                (32, 768),
                (32, 3072),
                (32, 6144),
            ):
                G = total // K
                slot = torch.randint(0, S, (G,), device=DEV)
                move = torch.randint(1, 400, (G,), device=DEV)
                reps = torch.randint(1, 400, (G, K), device=DEV)
                n = G * K
                feats = [
                    torch.randint(0, 2, (n, 48), device=DEV).float() for _ in range(2)
                ]
                feats += [torch.rand(n, device=DEV) for _ in range(5)]
                flat = slot.repeat_interleave(K)
                two = torch.stack([move.repeat_interleave(K), reps.flatten()], 1)
                pad = F.pad(two, (0, 13))
                two_len = torch.full((n,), 2, device=DEV)
                old = lambda: rows(net, pool, hlast, flat, plen, pad, two_len, feats)
                tight = lambda: rows(net, pool, hlast, flat, plen, two, two_len, feats)
                new = lambda: block(net, pool, slot, plen, move, reps, feats)
                gap = max(
                    (a.float() - b.float()).abs().max().item()
                    for a, b in zip(old(), new())
                )
                t = [clock(f) for f in (old, tight, new)]
                print(
                    f"{K:5} {n:6}  {'16-bit' if half else '32-bit'} | {t[0]:8.2f} | {t[1]:8.2f} | {t[2]:8.2f} | "
                    f"{t[0] / t[2]:.1f}x, {t[1] / t[2]:.1f}x | largest difference {gap:.1e}"
                )
            for n in (384, 768, 1536, 2048):
                few = [f[:n] for f in feats]
                ro = clock(lambda: net.readout(hlast[:n], *few))
                print(f"      last step alone, {n} rows: {ro:.2f} ms")


if __name__ == "__main__":
    main()
