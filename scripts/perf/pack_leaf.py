"""Re-export nets with a forward_leaf that does no feed-forward work on padding."""
import sys, torch
import torch.nn.functional as F
from typing import Tuple
from nn.model_az_seq import Big2NetSeqAZ, load_token_feats


class Packed(Big2NetSeqAZ):
    @torch.jit.export
    def forward_leaf(
        self,
        kv: torch.Tensor,
        plen: torch.Tensor,
        h_last: torch.Tensor,
        path: torch.Tensor,
        path_len: torch.Tensor,
        hand: torch.Tensor,
        oppmax: torch.Tensor,
        osz: torch.Tensor,
        usz: torch.Tensor,
        otm: torch.Tensor,
        mpts: torch.Tensor,
        opts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = path.shape
        P = kv.shape[4]
        ar = torch.arange(T, device=path.device)
        real = (ar.unsqueeze(0) < path_len.unsqueeze(1)).flatten().nonzero().squeeze(1)
        pos = (plen.unsqueeze(1) + ar.unsqueeze(0)).flatten()[real]
        x = self.tok_proj(
            F.embedding(path.flatten()[real], self.token_feats)
        ) + F.embedding(pos, self.pos_emb)
        keep_p = torch.arange(P, device=path.device).unsqueeze(0) < plen.unsqueeze(1)
        keep_t = ar.unsqueeze(1) >= ar.unsqueeze(0)
        keep = torch.cat(
            [
                keep_p.unsqueeze(1).unsqueeze(2).expand(B, 1, T, P),
                keep_t.unsqueeze(0).unsqueeze(0).expand(B, 1, T, T),
            ],
            dim=3,
        )
        for i, blk in enumerate(self.blocks):
            y = blk.qkv(blk.ln1(x))
            z = torch.zeros(B * T, 3 * self.d_model, dtype=y.dtype, device=y.device)
            z = (
                z.index_copy(0, real, y)
                .view(B, T, 3, self.n_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            pk = kv[:, i, 0].to(y.dtype)
            pv = kv[:, i, 1].to(y.dtype)
            a = F.scaled_dot_product_attention(
                z[0],
                torch.cat([pk, z[1]], dim=2),
                torch.cat([pv, z[2]], dim=2),
                attn_mask=keep,
            )
            x = x + blk.attn_out(a.transpose(1, 2).reshape(B * T, self.d_model)[real])
            x = x + blk.ff2(F.gelu(blk.ff1(blk.ln2(x))))
        x = self.ln_f(x).to(h_last.dtype)
        full = torch.zeros(
            B * T, self.d_model, dtype=x.dtype, device=x.device
        ).index_copy(0, real, x)
        last = (path_len - 1).clamp(min=0) + T * torch.arange(B, device=path.device)
        h = torch.where((path_len == 0).unsqueeze(1), h_last, full[last])
        return self.readout(h, hand, oppmax, osz, usz, otm, mpts, opts)


if __name__ == "__main__":
    for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
        sd = torch.jit.load(src, map_location="cpu").state_dict()
        n = Packed(load_token_feats()).eval()
        n.load_state_dict(sd)
        torch.jit.script(n).save(dst)
        print(dst)
