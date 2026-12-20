# Why generation 2 was nearly a copy of generation 1

Gen 2 won 0.510 [0.492, 0.528] against gen 1. Its best validation epoch was 1 of 30, and the best
epoch is what gets saved. Test: same games (gens 1-2), 10 epochs, validated on gen 3 games that no
net had trained on. Loss, lower is better (`log.txt`, `scripts/finetune_check.py`):

| Setting | Before training | Epoch 1 | Best |
|---|---|---|---|
| Usual validation, lr 3e-4 | 3.800 | 3.787 | 3.749 |
| Fresh games, lr 3e-4 | 3.755 | 3.705 | 3.655 |
| Fresh games, lr 1e-4 | 3.755 | 3.681 | 3.652 |
| Fresh games, lr 3e-5 | 3.755 | 3.682 | 3.661 |

- Training does help: the gain on fresh games is 0.10, twice what the usual validation shows (0.05).
  The usual validation includes games the champion had already trained on.
- 30 epochs at 3e-4 keeps the learning rate high for too long and overfits; 10 epochs does not.
- `run_climb.sh` now uses 10 epochs at 1e-4. Lower loss is not yet shown to mean more wins.
- Gens 2-4 of `clean-retries`, its `aux_heads`/`memory`/`az_ii` stages, `label-2x2`, and June's
  fine-tunes all use the 30-epoch recipe, so their gains are probably understated.
- Fixed on branch `no-history` (used by the climb): validation games now come only from the newest
  self-play file, which the starting net cannot have trained on (`nn/test_seq_split.py`). The matches
  use fresh deals, so win rates were never affected.
