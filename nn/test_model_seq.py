"""Unit tests for the history-transformer net (nn/model_az_seq.py).

Run:  uv run python -m nn.test_model_seq

Covers (plan Phase 3):
  (a) causal mask: future tokens never affect past hidden states
  (b) KV-cache equivalence: encode_prefix + forward_leaf == forward_full +
      readout at the same absolute index, INCLUDING mixed prefix/path lengths
      (and fp16 kv pools) in one batch
  (c) BOS / position alignment: empty history and empty path behave
  (d) token feature parity with the C++ dump
  (e) the whole surface survives torch.jit.script
"""

from __future__ import annotations

import numpy as np
import torch

from nn.model_az_seq import (
    NUM_MOVES,
    SEQ_CAP,
    Big2NetNoHistAZ,
    Big2NetSeqAZ,
    load_token_feats,
)

torch.manual_seed(0)
RNG = np.random.default_rng(0)


def _rand_inputs(B: int):
    hand = (torch.rand(B, 48) < 0.2).float()
    oppmax = (torch.rand(B, 48) < 0.5).float()
    osz = torch.rand(B)
    usz = torch.rand(B)
    otm = (torch.rand(B) < 0.5).float()
    mpts = torch.rand(B)
    opts = torch.rand(B)
    return hand, oppmax, osz, usz, otm, mpts, opts


def _rand_tokens(B: int, T: int) -> torch.Tensor:
    return torch.from_numpy(RNG.integers(0, NUM_MOVES, size=(B, T))).long()


def _full_readout(net, tokens, idx, sides):
    H = net.forward_full(tokens)
    B = tokens.shape[0]
    g = idx.view(B, 1, 1).expand(B, 1, net.d_model)
    h = H.gather(1, g).squeeze(1)
    return net.readout(h, *sides)


def test_token_feats():
    tf = load_token_feats()
    assert tf.shape == (NUM_MOVES, 48)
    assert tf[0].abs().sum() == 0, "pass token must be all-zero"
    # single 3 (move id 1): exactly the count==1 bit of rank 0
    assert tf[1][0] == 1.0 and tf[1].sum() == 1.0
    print("ok test_token_feats")


def test_causal(net):
    B, T = 4, 30
    toks = _rand_tokens(B, T)
    H1 = net.forward_full(toks)
    toks2 = toks.clone()
    toks2[:, 20:] = _rand_tokens(B, T - 20)  # perturb the future
    H2 = net.forward_full(toks2)
    # hidden at sequence index <= 20 (BOS + moves 0..19) must be unchanged
    assert torch.allclose(H1[:, :21], H2[:, :21], atol=1e-6), "causality broken"
    assert not torch.allclose(H1[:, 21:], H2[:, 21:], atol=1e-4), "future inert?!"
    print("ok test_causal")


def test_kv_equivalence(net, fp16_pool: bool = False):
    """Mixed prefix lengths (incl. 0) and path lengths (incl. 0) in ONE batch."""
    B = 6
    plens = [0, 0, 3, 17, 40, 61]  # true history move counts
    tlens = [0, 5, 1, 0, 12, 3]  # in-tree path lengths
    P = max(plens)
    T = max(max(tlens), 1)
    tokens = _rand_tokens(B, P)
    path = _rand_tokens(B, T)
    lens = torch.tensor(plens, dtype=torch.long)
    path_len = torch.tensor(tlens, dtype=torch.long)
    sides = _rand_inputs(B)

    kv, h_last = net.encode_prefix(tokens, lens)
    if fp16_pool:
        kv = kv.half()
    out_leaf = net.forward_leaf(kv, lens + 1, h_last, path, path_len, *sides)

    # Reference: per-row full recompute over concat(prefix, path).
    refs = []
    for b in range(B):
        seq = torch.cat([tokens[b, : plens[b]], path[b, : tlens[b]]]).unsqueeze(0)
        if seq.shape[1] == 0:
            seq = torch.zeros(1, 1, dtype=torch.long)  # dummy; read BOS at idx 0
        idx = torch.tensor([plens[b] + tlens[b]])
        refs.append(_full_readout(net, seq, idx, tuple(s[b : b + 1] for s in sides)))
    atol = 1e-2 if fp16_pool else 1e-4
    for j, name in enumerate(["value", "policy", "behavior", "qa"]):
        ref = torch.cat([r[j] for r in refs], dim=0)
        got = out_leaf[j]
        assert torch.allclose(got, ref, atol=atol), (
            f"kv-vs-full mismatch head={name} fp16={fp16_pool} "
            f"max={float((got - ref).abs().max())}"
        )
    print(f"ok test_kv_equivalence fp16={fp16_pool}")


def test_group(net):
    """forward_group == the full history read out once per position, with mixed history,
    path (0 allowed) and group sizes, some moves followed by a pass, and a position must
    not notice the others in its row."""
    G, P, T, K = 7, 12, 4, 9
    plens = torch.from_numpy(RNG.integers(0, P + 1, size=G)).long()
    for T in (0, 4):
        tlens = torch.from_numpy(RNG.integers(0, T + 1, size=G)).long()
        tlens[0] = 0
        prefix, path, own = _rand_tokens(G, P), _rand_tokens(G, T), _rand_tokens(G, K)
        after = torch.full((G, K), -1).long()
        for g in range(
            G
        ):  # the last g % 4 places are passes after one of the first moves
            for j in range(g % 4):
                own[g, K - 1 - j], after[g, K - 1 - j] = 0, 2 * j
        pick = torch.from_numpy(RNG.permutation(G * K)[:40]).long()
        n_ours = 23
        sides = _rand_inputs(len(pick))
        want = []
        for n, i in enumerate(pick.tolist()):
            g, k = divmod(i, K)
            mine = [own[g, k : k + 1]]
            if after[g, k] >= 0:
                mine.insert(0, own[g, after[g, k]][None])
            line = torch.cat([prefix[g, : plens[g]], path[g, : tlens[g]], *mine])
            v, pol, beh, qa = _full_readout(
                net,
                line[None],
                torch.tensor([len(line)]),
                [s[n : n + 1] for s in sides],
            )
            want.append(torch.cat([v.view(1, 1), pol] if n < n_ours else [beh, qa], 1))
        kv, _ = net.encode_prefix(prefix, plens)

        def run(own):
            return net.forward_group(
                kv, plens + 1, path, tlens, own, after, pick, n_ours, *sides
            )

        got = run(own)
        for x, y in zip(got, (torch.cat(want[:n_ours]), torch.cat(want[n_ours:]))):
            assert torch.allclose(x, y, atol=2e-5), (x - y).abs().max()
        other = own.clone()
        other[:, 1] = (other[:, 1] + 1) % 400  # nothing follows move 1
        again = run(other)
        hit = pick % K == 1
        for x, y, h in zip(got, again, (hit[:n_ours], hit[n_ours:])):
            assert torch.allclose(x[~h], y[~h], atol=2e-5)
    print("ok test_group")


def test_bos_alignment(net):
    # Empty history: readout at index 0 == BOS hidden; encode_prefix with
    # lens=0 must hand back the same h_last that forward_full produces.
    toks = _rand_tokens(1, 5)
    sides = _rand_inputs(1)
    kv, h_last = net.encode_prefix(toks[:, :0].long().view(1, 0), torch.zeros(1).long())
    H = net.forward_full(toks)
    # BOS hidden from a longer sequence equals h_last (BOS attends only itself)
    assert torch.allclose(H[:, 0], h_last, atol=1e-5), "BOS hidden drifts with tail"
    out_a = net.readout(h_last, *sides)
    out_b = _full_readout(net, toks, torch.zeros(1).long(), sides)
    for a, b in zip(out_a, out_b):
        assert torch.allclose(a, b, atol=1e-5)
    print("ok test_bos_alignment")


def test_scripted_roundtrip(net):
    s = torch.jit.script(net)
    assert s.config() == net.config()
    assert s.config()[3:] == [net.d_model, net.seq_cap]
    B = 3
    toks = _rand_tokens(B, 10)
    lens = torch.tensor([10, 4, 0], dtype=torch.long)
    path = _rand_tokens(B, 4)
    plen = torch.tensor([4, 2, 0], dtype=torch.long)
    sides = _rand_inputs(B)
    kv, h_last = s.encode_prefix(toks, lens)
    a = s.forward_leaf(kv, lens + 1, h_last, path, plen, *sides)
    b = net.forward_leaf(kv, lens + 1, h_last, path, plen, *sides)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6)
    print("ok test_scripted_roundtrip")


def test_history_use(net, uses_history: bool):
    """Both nets must react to the play on the table; only one to older moves."""
    B, n = 8, 12
    toks = torch.from_numpy(RNG.integers(1, NUM_MOVES, size=(B, n))).long()
    lens = torch.full((B,), n, dtype=torch.long)
    sides = _rand_inputs(B)

    def run(t, path, plen):
        kv, h = net.encode_prefix(t, lens)
        return torch.cat(
            [
                x.view(B, -1)
                for x in net.forward_leaf(kv, lens + 1, h, path, plen, *sides)
            ],
            dim=1,
        )

    none, zero = torch.zeros(B, 1).long(), torch.zeros(B).long()
    base = run(toks, none, zero)
    older = toks.clone()
    older[:, :-1] = toks[:, :-1].roll(1, dims=0)
    same = (run(older, none, zero) - base).abs().amax(1) < 1e-6
    assert same.all() if not uses_history else not same.any(), "older moves"
    table = toks.clone()
    table[:, -1] = table[:, -1] % (NUM_MOVES - 1) + 1
    assert ((run(table, none, zero) - base).abs().amax(1) > 1e-6).all(), "table play"
    # Inside the search the play to beat is the last move of the path.
    path = toks[:, :3]
    other = path.clone()
    other[:, 2] = other[:, 2] % (NUM_MOVES - 1) + 1
    three = torch.full((B,), 3, dtype=torch.long)
    d = (run(toks, path, three) - run(toks, other, three)).abs().amax(1)
    assert (d > 1e-6).all(), "table play inside the search"
    print(f"ok test_history_use uses_history={uses_history}")


def main():
    test_token_feats()
    for cls in (Big2NetSeqAZ, Big2NetNoHistAZ):
        net = cls(load_token_feats()).eval()
        n = sum(p.numel() for p in net.parameters())
        print(f"-- {cls.__name__}: {n:,} weights")
        with torch.no_grad():
            test_causal(net)
            test_kv_equivalence(net, fp16_pool=False)
            test_kv_equivalence(net, fp16_pool=True)
            test_bos_alignment(net)
            test_group(net)
            test_scripted_roundtrip(net)
            test_history_use(net, uses_history=cls is Big2NetSeqAZ)
    assert SEQ_CAP >= 66
    print("All seq-model tests passed.")


if __name__ == "__main__":
    main()
