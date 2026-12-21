# behavior_tree (gen 20 on gen-23 self-play, 2026-12-20)

Produced by `nn/interp/behavior_tree.py`; see `worklog/2026-12-19-clean-data-climb/2026-12-20-01-summary.md`.

```
opponent turns: 155,522 (observer saw 2+ possible moves) from 10,000 games
check: played move's mean log-prob under the reconstructed truth -0.294 (near 0 = sharp; -inf would mean the reconstruction is wrong)
forced opponent moves: 30.0% of turns

[d_pass] overall mean -0.0061

=== dv: mean -0.0065 (train), test R^2 -0.000
test mean train mean  n test  rule
  -0.0200    -0.0320    1593  trick_rank > 4.5 & my_8 > 0.5 & trick_kind > 1.5
  -0.0162    -0.0214    1690  trick_rank > 4.5 & my_8 <= 0.5 & moves_so_far > 13.5
   0.0006    -0.0002   12244  trick_rank <= 4.5 & my_cards > 5.5 & trick_kind <= 3.5
   0.0000     0.0000    2578  trick_rank <= 4.5 & my_cards <= 5.5 & lead > 0.5
  -0.0033    -0.0169    1394  trick_rank <= 4.5 & my_cards <= 5.5 & lead <= 0.5
  -0.0094    -0.0156    4660  trick_rank > 4.5 & my_8 > 0.5 & trick_kind <= 1.5
  -0.0038     0.0171     932  trick_rank <= 4.5 & my_cards > 5.5 & trick_kind > 3.5
  -0.0056    -0.0059    5834  trick_rank > 4.5 & my_8 <= 0.5 & moves_so_far <= 13.5
  splits on: trick_rank 0.45, trick_kind 0.19, my_8 0.12, moves_so_far 0.11, lead 0.08, my_cards 0.05

[d_bomb] overall mean +0.0010

=== dv: mean 0.0009 (train), test R^2 0.002
test mean train mean  n test  rule
   0.0168     0.0085    1417  opp_cards > 7.5 & my_plays_to_empty <= 1.5
   0.0155     0.0167    1654  opp_cards <= 7.5 & opp_cards > 4.5 & trick_rank > 4.5
  -0.0085    -0.0110    1345  opp_cards > 7.5 & my_plays_to_empty > 1.5 & opp_cards <= 8.5
  -0.0054    -0.0055    1310  opp_cards <= 7.5 & opp_cards <= 4.5 & opp_cards > 3.5
   0.0046     0.0040    2518  opp_cards <= 7.5 & opp_cards > 4.5 & trick_rank <= 4.5
  -0.0000    -0.0000    3926  opp_cards <= 7.5 & opp_cards <= 4.5 & opp_cards <= 3.5
   0.0005    -0.0001   18755  opp_cards > 7.5 & my_plays_to_empty > 1.5 & opp_cards > 8.5
  splits on: opp_cards 0.65, trick_rank 0.21, my_plays_to_empty 0.14

[d_rank] overall mean -0.0315

=== dv: mean -0.0347 (train), test R^2 0.003
test mean train mean  n test  rule
  -0.3100    -0.3011    2053  opp_cards > 15.5 & trick_kind <= 1.5 & i_hold_top_single <= 0.5
   0.2183     0.1678    2480  opp_cards <= 15.5 & trick_rank <= -0.5 & opp_cards <= 3.5
  -0.2845    -0.4338    1130  opp_cards > 15.5 & trick_kind <= 1.5 & i_hold_top_single > 0.5
   0.0892     0.0702    7227  opp_cards <= 15.5 & trick_rank <= -0.5 & opp_cards > 3.5
  -0.1020     0.1106     728  opp_cards <= 15.5 & trick_rank > -0.5 & moves_so_far > 16.5
  -0.0575    -0.0704   10040  opp_cards <= 15.5 & trick_rank > -0.5 & moves_so_far <= 16.5
  -0.0413    -0.0384    1041  opp_cards > 15.5 & trick_kind > 1.5
  splits on: opp_cards 0.57, trick_rank 0.22, trick_kind 0.14, moves_so_far 0.04, i_hold_top_single 0.02

[kl] overall mean +1.6546

=== kl: mean 1.6541 (train), test R^2 0.457
test mean train mean  n test  rule
   3.1242     3.1315    5916  lead > 0.5 & opp_cards > 4.5 & opp_cards > 8.5
   2.8347     2.8070    2621  lead > 0.5 & opp_cards > 4.5 & opp_cards <= 8.5
   2.0239     2.0574    1351  lead > 0.5 & opp_cards <= 4.5 & opp_cards > 2.5
   1.6809     1.7145    1809  lead > 0.5 & opp_cards <= 4.5 & opp_cards <= 2.5
   1.5419     1.5345    5451  lead <= 0.5 & trick_rank <= 7.5 & trick_rank <= 4.5
   1.1387     1.1458    4356  lead <= 0.5 & trick_rank <= 7.5 & trick_rank > 4.5
   0.7616     0.7528    6585  lead <= 0.5 & trick_rank > 7.5 & trick_rank <= 10.5
   0.4070     0.4015    2836  lead <= 0.5 & trick_rank > 7.5 & trick_rank > 10.5
  splits on: lead 0.76, opp_cards 0.12, trick_rank 0.11
            p_pass  q_pass  played_pass  p_bomb  q_bomb  played_bomb      n
kind                                                                       
bomb         0.940   0.946        0.948   0.060   0.054        0.052    497
full house   0.655   0.643        0.639   0.042   0.042        0.043   4447
lead         0.000   0.000        0.000   0.006   0.006        0.006  58692
pair         0.421   0.410        0.411   0.027   0.032        0.033  14364
single       0.306   0.296        0.297   0.013   0.014        0.014  61966
straight     0.745   0.736        0.736   0.028   0.028        0.028  13936
triple       0.703   0.693        0.692   0.048   0.047        0.047   1620
           p_pass  q_pass  played_pass      n
kind   rk                                    
pair   10   0.364   0.346        0.343   1220
       3    0.147   0.157        0.156   1299
       4    0.171   0.182        0.181    858
       5    0.202   0.206        0.207    955
       6    0.189   0.188        0.199    934
       7    0.249   0.255        0.263    867
       8    0.253   0.246        0.248   1031
       9    0.321   0.271        0.264   1213
       A    0.925   0.900        0.901    609
       J    0.467   0.456        0.456   1508
       K    0.816   0.804        0.803   1960
       Q    0.608   0.584        0.588   1910
single 10   0.128   0.108        0.109   4369
       2    0.964   0.955        0.955   3506
       3    0.037   0.035        0.032   2666
       4    0.034   0.030        0.033   3270
       5    0.041   0.038        0.037   3273
       6    0.050   0.047        0.052   3259
       7    0.058   0.056        0.052   3260
       8    0.078   0.069        0.063   3274
       9    0.093   0.086        0.091   3811
       A    0.753   0.744        0.744  10059
       J    0.152   0.140        0.142   5258
       K    0.402   0.396        0.396   9480
       Q    0.231   0.206        0.210   6481

```
