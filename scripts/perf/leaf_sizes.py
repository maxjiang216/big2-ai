import sys

src = open(sys.argv[1]).read().split("def run(B):")[0]
exec(src)
pk = torch.jit.load(sys.argv[2], map_location=d).eval()
for B in (170, 650, 1300, 2000):
    pool, sl, plen, h, path, pl, side = inputs(B)
    P = int(plen.max())
    f = lambda mm, p=P, T=14: (
        lambda: mm.forward_leaf(
            pool[:, :, :, :, :p].index_select(0, sl),
            plen,
            h,
            path[:, :T],
            pl.clamp(max=T),
            *side,
        )
    )
    print("B", B)
    ro = bench("orig 66", f(m, 66))
    bench("trim", f(m))
    rp = bench("packed", f(pk))
    print("   diff", [f"{(a-b).abs().max().item():.1e}" for a, b in zip(ro, rp)])
    bench("one new token only fp32 (P=32)", f(m, 32, 1))
    with torch.autocast("cuda", dtype=torch.float16):
        bench("trim fp16", f(m))
        bench("packed fp16", f(pk))
        bench("one new token only fp16 (P=32)", f(m, 32, 1))
    bench("readout", lambda: m.readout(h, *side))
