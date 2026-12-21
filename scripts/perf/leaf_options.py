import torch, time, sys
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_grad_enabled(False)
d = "cuda"
m = torch.jit.load("models/clean_gen3.pt", map_location=d).eval()
from nn.model_az_seq import Big2NetSeqAZ, load_token_feats

e = Big2NetSeqAZ(load_token_feats()).to(d).eval()
e.load_state_dict(m.state_dict())


def inputs(B):
    g = torch.Generator().manual_seed(1)
    pool = torch.randn(2048, 3, 2, 4, 66, 32, device=d).half()
    pl = torch.poisson(torch.full((B,), 5.8), generator=g).long().clamp(0, 14)
    pl[0] = 14
    plen = (torch.poisson(torch.full((B,), 5.8), generator=g).long() + 1).clamp(1, 18)
    plen[0] = 18
    path = torch.randint(0, 468, (B, 14), generator=g)
    f = lambda n: (torch.rand(B, n, generator=g) > 0.6).float()
    s = lambda: torch.rand(B, generator=g)
    side = [f(48), f(48), s(), s(), torch.ones(B), s() * 0, s() * 0]
    return (
        pool,
        torch.randperm(2048, generator=g)[:B].to(d),
        plen.to(d),
        torch.randn(B, 128, generator=g).to(d),
        path.to(d),
        pl.to(d),
        [x.to(d) for x in side],
    )


def bench(name, fn, n=25, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(5):
        a = time.perf_counter()
        for _ in range(n):
            r = fn()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - a) / n * 1e3)
    print(f"{name:46} {min(t):7.2f} ms  (median {sorted(t)[2]:.2f})", flush=True)
    return r


def run(B):
    pool, sl, plen, h, path, pl, side = inputs(B)
    P = int(plen.max())

    def orig():
        return m.forward_leaf(pool.index_select(0, sl), plen, h, path, pl, *side)

    def trim():
        return m.forward_leaf(
            pool[:, :, :, :, :P].index_select(0, sl), plen, h, path, pl, *side
        )

    def amp(dt):
        def f():
            with torch.autocast("cuda", dtype=dt):
                return trim()

        return f

    order = torch.argsort(pl)
    rk = [len(order) * 2 // 3, len(order)]

    def buckets(k):
        cuts = [0] + [len(order) * (i + 1) // k for i in range(k)]
        tm = [int(pl[order[cuts[i] : cuts[i + 1]]].max()) for i in range(k)]
        pm = [int(plen[order[cuts[i] : cuts[i + 1]]].max()) for i in range(k)]

        def f():
            out = []
            for i in range(k):
                o = order[cuts[i] : cuts[i + 1]]
                out.append(
                    m.forward_leaf(
                        pool[:, :, :, :, : pm[i]].index_select(0, sl[o]),
                        plen[o],
                        h[o],
                        path[o, : max(1, tm[i])],
                        pl[o],
                        *[x[o] for x in side],
                    )
                )
            r = [torch.cat(z) for z in zip(*out)]
            inv = torch.empty_like(order)
            inv[order] = torch.arange(len(order), device=d)
            return tuple(x[inv] for x in r)

        return f

    dt = torch.float16

    # packed: feed-forward work only on real path tokens; padded only inside attention
    def packed(dt):
        T = path.shape[1]
        H = 4
        Dh = 32
        val = torch.arange(T, device=d)[None] < pl[:, None]
        flat = val.flatten().nonzero().squeeze(1)
        tok = path.flatten()[flat]
        pos = (plen[:, None] + torch.arange(T, device=d)[None]).flatten()[flat]
        with torch.autocast("cuda", dtype=dt, enabled=dt != torch.float32):
            x = e.tok_proj(e.token_feats[tok]) + e.pos_emb[pos]
            kv = pool[:, :, :, :, :P].index_select(0, sl).to(dt)
            mask = torch.zeros(B, 1, T, P + T, dtype=dt, device=d)
            mask[..., :P].masked_fill_(
                (torch.arange(P, device=d)[None] >= plen[:, None])[:, None, None], -1e4
            )
            mask[..., P:].masked_fill_(
                torch.ones(T, T, device=d, dtype=torch.bool).triu(1), -1e4
            )
            for i, b in enumerate(e.blocks):
                z = torch.zeros(B * T, 384, dtype=dt, device=d)
                z[flat] = b.qkv(b.ln1(x)).to(dt)
                q, k, v = z.view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
                k = torch.cat([kv[:, i, 0], k], 2)
                v = torch.cat([kv[:, i, 1], v], 2)
                a = torch.softmax(
                    torch.matmul(q, k.transpose(2, 3)) * (Dh**-0.5) + mask, -1
                )
                a = torch.matmul(a, v).transpose(1, 2).reshape(B * T, 128)[flat]
                x = x + b.attn_out(a)
                x = x + b.ff2(F.gelu(b.ff1(b.ln2(x))))
            x = e.ln_f(x).float()
            hp = torch.zeros(B * T, 128, device=d)
            hp[flat] = x
            hp = hp.view(B, T, 128)[torch.arange(B, device=d), (pl - 1).clamp(min=0)]
            hp = torch.where((pl == 0)[:, None], h, hp)
            return e.readout(hp, *side)

    print("B", B, "P", P)
    r0 = bench("orig P=66", orig)
    rs = {}
    rs["trim"] = bench("trim", trim)
    rs["buckets2"] = bench("trim + 2 length buckets", buckets(2))
    rs["b3"] = bench("trim + 3 buckets", buckets(3))
    rs["packed32"] = bench("packed fp32", lambda: packed(torch.float32))
    rs["packed16"] = bench("packed fp16", lambda: packed(torch.float16))
    rs["amp16"] = bench("trim autocast16", amp(torch.float16))
    with torch.autocast("cuda", dtype=torch.float16):
        rs["b2amp"] = bench("buckets2 autocast16", buckets(2))
    bench("orig again", orig)
    bench("readout only", lambda: m.readout(h, *side))
    with torch.autocast("cuda", dtype=torch.float16):
        bench("readout only fp16", lambda: m.readout(h, *side))
    for k, r in rs.items():
        print(
            "  max abs diff",
            k,
            [f"{(a.float()-b).abs().max().item():.1e}" for a, b in zip(r, r0)],
        )


for B in [int(x) for x in sys.argv[1:]]:
    run(B)
