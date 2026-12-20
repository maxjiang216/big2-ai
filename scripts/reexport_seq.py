"""Save a seq net again with the current code, so older nets get new entry points
such as forward_group. The weights do not change.

    uv run python -m scripts.reexport_seq models/old.pt models/new.pt
"""
import sys

import torch

from nn.model_az_seq import Big2NetSeqAZ, load_token_feats

src, dst = sys.argv[1:3]
net = Big2NetSeqAZ(load_token_feats()).eval()
old = torch.jit.load(src, map_location="cpu").state_dict()
missing, unexpected = net.load_state_dict(old, strict=False)
# Older nets lack the auxiliary heads; only training uses those.
assert not unexpected and all(k.startswith(("margin_head.", "opp_hand_head.")) for k in missing), (
    f"missing {missing}, unexpected {unexpected}"
)
torch.jit.script(net).save(dst)
new = torch.jit.load(dst, map_location="cpu").state_dict()
assert all(torch.equal(old[k], new[k]) for k in old), "weights changed"
print(f"{dst}: {len(new)} tensors, unchanged")
