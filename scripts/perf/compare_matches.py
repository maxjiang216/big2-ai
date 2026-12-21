import sys

a, *bs = [open(f).read().splitlines() for f in sys.argv[1:]]
for n, b in zip(sys.argv[2:], bs):
    print(
        n.rsplit("/", 1)[1],
        f"games identical {sum(x==y for x,y in zip(a,b))}/{len(a)}  result identical {sum(x.split()[1]==y.split()[1] for x,y in zip(a,b))}",
    )
