# error_tree (gen 20 on gen-23 self-play, 2026-12-20)

Produced by `nn/interp/error_tree.py`; see `worklog/2026-12-19-clean-data-climb/2026-12-20-01-summary.md`.

```
624275 ['game_id', 'turn_idx', 'hist_idx', 'owner_seat', 'opp_size', 'our_size', 'value', 'margin', 'hand_0', 'hand_1', 'hand_2', 'hand_3', 'hand_4', 'hand_5', 'hand_6', 'hand_7', 'hand_8', 'hand_9', 'hand_10', 'hand_11', 'hand_12', 'opp_hand_0', 'opp_hand_1', 'opp_hand_2', 'opp_hand_3', 'opp_hand_4', 'opp_hand_5', 'opp_hand_6', 'opp_hand_7', 'opp_hand_8', 'opp_hand_9', 'opp_hand_10', 'opp_hand_11', 'opp_hand_12', 'legal', 'target_idx']
decisions: 108,591 from 10,000 games

=== dv: mean 0.0304 (train), test R^2 0.009
test mean train mean  n test  rule
   0.0080    -0.0011     640  my_longest_run <= 1.5 & trick_rank <= -0.5 & my_singles <= 1.5
   0.0428     0.0408    7432  my_longest_run > 1.5 & my_plays_to_empty <= 5.5 & my_singles > 2.5
   0.0185     0.0211    4420  my_longest_run > 1.5 & my_plays_to_empty > 5.5 & i_hold_top_single <= 0.5
   0.0194     0.0184     642  my_longest_run <= 1.5 & trick_rank > -0.5 & moves_so_far <= 12.5
   0.0219     0.0191     899  my_longest_run <= 1.5 & trick_rank <= -0.5 & my_singles > 1.5
   0.0347     0.0348    3004  my_longest_run > 1.5 & my_plays_to_empty > 5.5 & i_hold_top_single > 0.5
   0.0287     0.0286    4201  my_longest_run > 1.5 & my_plays_to_empty <= 5.5 & my_singles <= 2.5
   0.0309     0.0297     674  my_longest_run <= 1.5 & trick_rank > -0.5 & moves_so_far > 12.5
  splits on: my_longest_run 0.29, my_singles 0.26, my_plays_to_empty 0.21, i_hold_top_single 0.15, trick_rank 0.07, moves_so_far 0.02

=== adv: mean 0.0737 (train), test R^2 0.058
test mean train mean  n test  rule
   0.1162     0.1202    1912  moves_so_far > 8.5 & opp_passes <= 2.5 & moves_so_far > 12.5
   0.0941     0.0937    1378  moves_so_far <= 8.5 & trick_kind > 2.5
   0.0921     0.0928    3541  moves_so_far > 8.5 & opp_passes <= 2.5 & moves_so_far <= 12.5
   0.0871     0.0852    1551  moves_so_far > 8.5 & opp_passes > 2.5 & i_hold_top_single <= 0.5
   0.0698     0.0691    5234  moves_so_far <= 8.5 & trick_kind <= 2.5 & moves_so_far > 4.5
   0.0579     0.0516     758  moves_so_far > 8.5 & opp_passes > 2.5 & i_hold_top_single > 0.5
   0.0536     0.0523    7538  moves_so_far <= 8.5 & trick_kind <= 2.5 & moves_so_far <= 4.5
  splits on: moves_so_far 0.68, trick_kind 0.14, opp_passes 0.12, i_hold_top_single 0.05

=== kl: mean 0.2917 (train), test R^2 0.127
test mean train mean  n test  rule
   0.5975     0.5926    1473  legal_moves > 8.5 & my_longest_run > 6.5 & my_plays_to_empty <= 5.5
   0.5190     0.5134    1466  legal_moves > 8.5 & my_longest_run <= 6.5 & moves_so_far > 8.5
   0.4131     0.4156     696  legal_moves > 8.5 & my_longest_run > 6.5 & my_plays_to_empty > 5.5
   0.3407     0.3422    2011  legal_moves <= 8.5 & legal_moves > 3.5 & moves_so_far > 10.5
   0.3328     0.3285    4698  legal_moves > 8.5 & my_longest_run <= 6.5 & moves_so_far <= 8.5
   0.2388     0.2368    5149  legal_moves <= 8.5 & legal_moves > 3.5 & moves_so_far <= 10.5
   0.1916     0.1934    2309  legal_moves <= 8.5 & legal_moves <= 3.5 & trick_rank <= 6.5
   0.1426     0.1391    4110  legal_moves <= 8.5 & legal_moves <= 3.5 & trick_rank > 6.5
  splits on: legal_moves 0.68, moves_so_far 0.15, my_longest_run 0.12, my_plays_to_empty 0.04, trick_rank 0.01

```
